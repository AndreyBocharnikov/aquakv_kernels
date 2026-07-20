import sys
import random
import torch
from fast_hadamard_transform import hadamard_transform
import higgs_quantization as hq

# End-to-end: quantize keys with higgs_quantize_heads (2-bit grid, tokens-major landmarks
# format), score them with higgs_score through a block_indices query -> kv-cache-entry mapping,
# compare against a dequantize -> hadamard -> GQA-max-dot float reference. Verifies the two
# kernels agree on the codes/scales/layout contract.

D = 4
HEAD_DIM = 128
HADAMARD_SCALE = 1.0 / HEAD_DIM
CONFIGS = [(2, 24), (2, 32), (4, 32), (4, 64), (8, 24), (8, 64),  # (n_kv, n_q), n_q % n_kv == 0
           (2, 8), (2, 16), (4, 8), (4, 16), (8, 8), (8, 16)]     # tp shards; GQA groups 1, 2, 4, 8

GRID_PATH = "/home/aabocharnikov/src/ShadowKV/opencompass/opencompass/grids/EDEN4-256.pt"


def run_stress(n_iters, seed, max_len=8192, spot=16):
    dev = "cuda"
    grid = torch.load(GRID_PATH, map_location="cpu", weights_only=True).to(torch.bfloat16).to(dev)
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    rng = random.Random(seed)
    fails = 0
    for it in range(n_iters):
        n_kv, n_q = rng.choice(CONFIGS)
        G = n_q // n_kv
        # the kv cache holds kv_cache_B entries with their own lengths; the query batch B maps
        # into it through block_indices (identity via the wrapper default every 4th iteration)
        kv_cache_B = rng.randint(1, 8)
        cache_lengths = [rng.randint(1, max_len) for _ in range(kv_cache_B)]
        T = max(cache_lengths)
        keys = torch.randn(kv_cache_B, T, n_kv, HEAD_DIM, dtype=torch.bfloat16, device=dev, generator=gen)
        cache_lengths_t = torch.tensor(cache_lengths, dtype=torch.int32, device=dev)

        landmarks = hq.higgs_quantize_heads(keys, cache_lengths_t, grid)

        if it % 4 == 0:
            B = kv_cache_B
            block_indices = list(range(kv_cache_B))
            block_indices_t = None
        else:
            # distinct slots: the scores are written at out[block_indices[b]]
            B = rng.randint(1, kv_cache_B)
            block_indices = rng.sample(range(kv_cache_B), B)
            block_indices_t = torch.tensor(block_indices, dtype=torch.int32, device=dev)
        # per-slot cache_lengths go to the score kernel directly; each query scores all valid
        # tokens of its cache entry (landmarks beyond are garbage)
        lengths = [cache_lengths[block_indices[b]] for b in range(B)]

        query = torch.randn(B, n_q, HEAD_DIM, dtype=torch.bfloat16, device=dev, generator=gen)
        out = torch.full((kv_cache_B, n_kv, T), float("nan"), dtype=torch.bfloat16, device=dev)
        hq.higgs_score(landmarks, cache_lengths_t, grid, query, HADAMARD_SCALE,
                       block_indices=block_indices_t, out=out)
        torch.cuda.synchronize()

        for _ in range(spot):                              # spot-check random real tokens
            b = rng.randrange(B); t = rng.randrange(lengths[b])
            kv = block_indices[b]
            key = grid.float()[landmarks.idx[kv, t].long()].reshape(n_kv, HEAD_DIM)
            key = key * landmarks.scales[kv, t].unsqueeze(-1)
            key = hadamard_transform(key, scale=HADAMARD_SCALE)
            q = query[b].float().reshape(n_kv, G, HEAD_DIM)
            ref = torch.einsum("kd,kgd->kg", key, q).max(dim=-1).values   # [n_kv]
            got = out[kv, :, t].float()
            # the absolute error scales with the key norm (bf16 lattice values summed over head_dim),
            # not with the score, so near-zero scores need a slightly looser atol
            if torch.isnan(got).any() or not torch.allclose(got, ref, rtol=5e-2, atol=7e-2):
                fails += 1
                print(f"FAIL it={it} kv_cache_B={kv_cache_B} B={B} n_kv={n_kv} n_q={n_q} "
                      f"len={lengths[b]} (b={b},kv={kv},t={t}) "
                      f"got={got.tolist()} ref={ref.tolist()}")
                break
        if (it + 1) % 20 == 0:
            print(f"  {it + 1}/{n_iters} done, fails={fails}")
            torch.cuda.empty_cache()
    print(f"quantize -> score e2e: {n_iters - fails}/{n_iters} OK")
    return fails == 0


if __name__ == "__main__":
    n_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1234
    print(f"device: {torch.cuda.get_device_name()}  grid={GRID_PATH.split('/')[-1]}  "
          f"n_iters={n_iters} seed={seed}\n")
    ok = run_stress(n_iters, seed)
    print("\n" + ("ALL OK" if ok else "FAILED"))
