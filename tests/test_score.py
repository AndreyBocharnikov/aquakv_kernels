import sys
import random
import torch
from fast_hadamard_transform import hadamard_transform
import higgs_quantization as hq

D = 4
HEAD_DIM = 128
NCODES = HEAD_DIM // D  # 32 codes per head
CONFIGS = [(2, 24), (2, 32), (4, 32), (4, 64), (8, 24), (8, 64)]  # (n_kv, n_q), n_q % n_kv == 0

GRID_PATH = "/home/aabocharnikov/src/ShadowKV/opencompass/opencompass/grids/EDEN4-256.pt"
HADAMARD_SCALE = 1.0 / HEAD_DIM  # HiggsQuantizer: hadamard_scale = 1 / hadamard_groupsize (== head_dim)

_GRID = {}
def grid_f(device):
    if device not in _GRID:
        _GRID[device] = torch.load(GRID_PATH, map_location="cpu", weights_only=True).float().to(device)  # [256, D]
    return _GRID[device]


def quantize_keys(keys, chunk=1 << 14):
    # Mirrors HiggsQuantizerCUDA.quantize: scale = ||key||, codes = nearest grid point of hadamard(key)/scale.
    # Chunked over the flattened rows so the argmax never materializes the whole [N, NCODES, 256] tensor.
    dev = keys.device
    g = grid_f(dev)
    gnorm = (g * g).sum(-1)                                     # [256]
    shape = keys.shape[:-1]                                     # [kv_cache_B, T, n_kv]
    flat = keys.reshape(-1, HEAD_DIM)
    N = flat.shape[0]
    scales = torch.empty(N, device=dev)
    idx = torch.empty(N, NCODES, dtype=torch.uint8, device=dev)
    for i in range(0, N, chunk):
        ck = flat[i:i + chunk]
        s = ck.norm(dim=-1)
        x = hadamard_transform(ck) / s.unsqueeze(-1)           # real WHT (unnormalized), then normalize
        xg = x.reshape(-1, NCODES, D)
        idx[i:i + chunk] = torch.argmax(2 * (xg @ g.T) - gnorm, dim=-1).to(torch.uint8)
        scales[i:i + chunk] = s
    return idx.reshape(*shape, NCODES), scales.reshape(*shape).float()


def spot_ref(idx, scales, grid, query, hadamard_scale, kv_b, q_b, t, n_kv, G):
    # Reference for one (query q_b, token t): dequant kv-cache entry kv_b -> real
    # hadamard_transform (with scale) -> GQA-max dot with query q_b.
    key = grid[idx[kv_b, t].long()].float().reshape(n_kv, HEAD_DIM)
    key = key * scales[kv_b, t].unsqueeze(-1).float()
    key = hadamard_transform(key, scale=hadamard_scale)
    q = query[q_b].float().reshape(n_kv, G, HEAD_DIM)
    return torch.einsum("kd,kgd->kg", key, q).max(dim=-1).values   # [n_kv]


def make_inputs(kv_cache_B, B, lengths, n_kv, n_q, gen, dev="cuda"):
    # kv_cache_B cache entries, B queries; `lengths` is per query
    T = max(lengths)
    keys = torch.randn(kv_cache_B, T, n_kv, HEAD_DIM, device=dev, generator=gen)
    idx, scales = quantize_keys(keys)
    del keys
    grid = grid_f(dev).to(torch.bfloat16)
    query = torch.randn(B, n_q, HEAD_DIM, dtype=torch.bfloat16, device=dev, generator=gen)
    lengths_t = torch.tensor(lengths, dtype=torch.int32, device=dev)
    out = torch.full((B, T, n_kv), float("nan"), dtype=torch.bfloat16, device=dev)
    return idx, scales, grid, query, lengths_t, out


def run_stress(n_iters, seed, max_len=131072 + 17, spot=16):
    dev = "cuda"
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    rng = random.Random(seed)
    fails = 0
    for it in range(n_iters):
        n_kv, n_q = rng.choice(CONFIGS)
        G = n_q // n_kv
        kv_cache_B = rng.randint(1, 8)
        if it % 4 == 0:
            # identity mapping through the wrapper default (block_indices=None)
            B = kv_cache_B
            block_indices = list(range(kv_cache_B))
            block_indices_t = None
        else:
            # fewer or more queries than kv-cache entries, repeats allowed
            B = rng.randint(1, 10)
            block_indices = [rng.randrange(kv_cache_B) for _ in range(B)]
            block_indices_t = torch.tensor(block_indices, dtype=torch.int32, device=dev)
        lengths = [rng.randint(1, max_len) for _ in range(B)]
        idx, scales, grid, query, lengths_t, out = make_inputs(kv_cache_B, B, lengths, n_kv, n_q, gen)
        hq.higgs_score(hq.QuantizedTensor(idx, scales), lengths_t, grid, query, HADAMARD_SCALE,
                       block_indices=block_indices_t, out=out)
        torch.cuda.synchronize()
        for _ in range(spot):                              # spot-check random real tokens
            b = rng.randrange(B); t = rng.randrange(lengths[b])
            got = out[b, t].float()
            ref = spot_ref(idx, scales, grid_f(dev), query, HADAMARD_SCALE, block_indices[b], b, t, n_kv, G)
            if torch.isnan(got).any() or not torch.allclose(got, ref, rtol=5e-2, atol=5e-2):
                fails += 1
                print(f"FAIL it={it} kv_cache_B={kv_cache_B} B={B} n_kv={n_kv} n_q={n_q} "
                      f"len={lengths[b]} (b={b},kv={block_indices[b]},t={t}) "
                      f"got={got.tolist()} ref={ref.tolist()}")
                break
        if (it + 1) % 100 == 0:
            print(f"  {it + 1}/{n_iters} done, fails={fails}")
            torch.cuda.empty_cache()
    print(f"stress: {n_iters - fails}/{n_iters} OK")
    return fails == 0


if __name__ == "__main__":
    n_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1234
    print(f"device: {torch.cuda.get_device_name()}  grid={GRID_PATH.split('/')[-1]}  "
          f"hadamard_scale={HADAMARD_SCALE}  n_iters={n_iters} seed={seed}\n")
    ok = run_stress(n_iters, seed)
    print("\n" + ("ALL OK" if ok else "FAILED"))
