import sys
import random
import torch
from fast_hadamard_transform import hadamard_transform
import higgs_quantization as hq

HEAD_DIM = 128
KV_HEADS = [2, 3, 4, 8]
DS = [4, 2]                      # 2-bit ([256, 4]) and 4-bit ([256, 2]) grids
LAYOUTS = [False, True]          # heads_first

GRID_DIR = "/home/aabocharnikov/src/ShadowKV/opencompass/opencompass/grids"

_GRID = {}
def grid_f(d, device):
    if (d, device) not in _GRID:
        _GRID[(d, device)] = torch.load(f"{GRID_DIR}/EDEN{d}-256.pt", map_location="cpu",
                                        weights_only=True).to(torch.bfloat16).to(device)  # [256, d]
    return _GRID[(d, device)]


def check_sample(keys, idx, scales, grid_bf16, eps=1e-3, chunk=1 << 13):
    # keys [n, HEAD_DIM] bf16 (real tokens * heads flattened), idx [n, HEAD_DIM // d] uint8,
    # scales [n] float. Reference mirrors HiggsQuantizerCUDA.quantize in float32, with the same
    # bf16 grid the kernel sees: scale = ||key||, codes = argmin_k ||hadamard(key)/scale [dg:dg+d] - grid[k]||^2.
    # The kernel may legitimately pick a different code on near-ties (float rounding), so instead of
    # exact idx equality we require the kernel's point to be within eps of the optimal distance.
    d = grid_bf16.shape[1]
    ncodes = HEAD_DIM // d
    g = grid_bf16.float()
    gnorm = (g * g).sum(-1)
    n_tie_mismatch = 0
    for i in range(0, keys.shape[0], chunk):
        ck = keys[i:i + chunk].float()
        s = ck.norm(dim=-1)
        got_s = scales[i:i + chunk]
        if torch.isnan(got_s).any() or not torch.allclose(got_s, s, rtol=1e-4, atol=1e-5):
            return False, 0, f"scales mismatch, max diff {(got_s - s).abs().max().item()}"
        x = hadamard_transform(ck) / s.unsqueeze(-1)
        xg = x.reshape(-1, ncodes, d)
        dists = -2 * (xg @ g.T) + gnorm                               # [chunk, ncodes, 256]
        opt_dist, opt_idx = dists.min(dim=-1)
        got_idx = idx[i:i + chunk].long()
        got_dist = dists.gather(-1, got_idx.unsqueeze(-1)).squeeze(-1)
        gap = got_dist - opt_dist
        if (gap > eps).any():
            n_bad = (gap > eps).sum().item()
            return False, 0, f"non-tie code mismatch: {n_bad} codes, worst gap {gap.max().item():.6f}"
        n_tie_mismatch += (got_idx != opt_idx).sum().item()
    return True, n_tie_mismatch, ""


def run_stress(n_iters, seed, max_len=8192):
    dev = "cuda"
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    rng = random.Random(seed)
    fails = 0
    tie_mismatches = 0
    total_codes = 0
    for it in range(n_iters):
        n_kv = rng.choice(KV_HEADS)
        d = rng.choice(DS)
        heads_first = rng.choice(LAYOUTS)
        grid = grid_f(d, dev)
        ncodes = HEAD_DIM // d
        min_len = 0 if it % 5 == 4 else 1                             # sometimes empty samples

        identity = it % 4 == 0
        if identity:
            # out=None path: the cache is allocated by the wrapper, identity mapping
            max_B = batch = rng.randint(1, 8)
            block_indices = list(range(batch))
            block_indices_t = None
        else:
            # scatter path: batch new requests are written into distinct slots of a bigger cache
            max_B = rng.randint(1, 10)
            batch = rng.randint(1, max_B)
            block_indices = rng.sample(range(max_B), batch)           # distinct: this is a scatter
            block_indices_t = torch.tensor(block_indices, dtype=torch.int32, device=dev)

        lengths_all = [rng.randint(min_len, max_len) for _ in range(max_B)]  # per cache slot
        active_lengths = [lengths_all[s] for s in block_indices]
        T_x = max(max(active_lengths), 1)                             # input padding
        T_out = T_x if identity else T_x + rng.choice([0, 0, 17, 128])  # cache max_seq_len >= T_x
        lengths_t = torch.tensor(lengths_all, dtype=torch.int32, device=dev)

        x_shape = (batch, n_kv, T_x) if heads_first else (batch, T_x, n_kv)
        keys = torch.randn(*x_shape, HEAD_DIM, dtype=torch.bfloat16, device=dev, generator=gen)

        if identity:
            out = hq.higgs_quantize_heads(keys, lengths_t, grid, heads_first=heads_first)
        else:
            cache_shape = (max_B, n_kv, T_out) if heads_first else (max_B, T_out, n_kv)
            out = hq.QuantizedTensor(                                 # canary values to catch stray writes
                idx=torch.full((*cache_shape, ncodes), 255, dtype=torch.uint8, device=dev),
                scales=torch.full(cache_shape, float("nan"), dtype=torch.float32, device=dev),
            )
            hq.higgs_quantize_heads(keys, lengths_t, grid, out, heads_first=heads_first,
                                    block_indices=block_indices_t)
        torch.cuda.synchronize()

        if heads_first:                                               # tokens are dim 2
            real = lambda t, i, L: t[i, :, :L]
            pad = lambda t, i, L: t[i, :, L:]
        else:                                                         # tokens are dim 1
            real = lambda t, i, L: t[i, :L]
            pad = lambda t, i, L: t[i, L:]

        ok, msg = True, ""
        if not identity:
            for slot in set(range(max_B)) - set(block_indices):       # untouched cache slots
                if not torch.isnan(out.scales[slot]).all() or not (out.idx[slot] == 255).all():
                    ok, msg = False, f"untouched slot {slot} written"
                    break
        for b in range(batch):
            if not ok:
                break
            slot = block_indices[b]
            L = lengths_all[slot]
            if not identity and (not torch.isnan(pad(out.scales, slot, L)).all()
                                 or not (pad(out.idx, slot, L) == 255).all()):
                ok, msg = False, f"padding written at slot {slot}"
                break
            if L == 0:
                continue
            ok, ties, msg = check_sample(
                real(keys, b, L).reshape(-1, HEAD_DIM),
                real(out.idx, slot, L).reshape(-1, ncodes),
                real(out.scales, slot, L).reshape(-1),
                grid,
            )
            if not ok:
                msg = f"b={b} slot={slot}: {msg}"
                break
            tie_mismatches += ties
            total_codes += L * n_kv * ncodes
        if not ok:
            fails += 1
            print(f"FAIL it={it} max_B={max_B} batch={batch} n_kv={n_kv} d={d} "
                  f"heads_first={heads_first} T_x={T_x} T_out={T_out} "
                  f"block_indices={block_indices} lengths={lengths_all}: {msg}")
        if (it + 1) % 20 == 0:
            print(f"  {it + 1}/{n_iters} done, fails={fails}, tie mismatches {tie_mismatches}/{total_codes}")
            torch.cuda.empty_cache()
    print(f"stress: {n_iters - fails}/{n_iters} OK, tie mismatches {tie_mismatches}/{total_codes}")
    return fails == 0


if __name__ == "__main__":
    n_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1234
    print(f"device: {torch.cuda.get_device_name()}  n_iters={n_iters} seed={seed}\n")
    ok = run_stress(n_iters, seed)
    print("\n" + ("ALL OK" if ok else "FAILED"))
