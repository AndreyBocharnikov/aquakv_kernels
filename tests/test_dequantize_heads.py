import sys
import random
import torch
from fast_hadamard_transform import hadamard_transform
import higgs_quantization as hq

# higgs_dequantize_heads is the decode-side inverse of higgs_quantize_heads(heads_first=True)
# with the 4-bit [256, 2] grid. The whole preallocated kv cache (codes [max_B, n_kv, T, 64] +
# scales [max_B, n_kv, T], filled by the real quantize kernel) is dequantized for a subset of
# active requests into the same slots of a cache-shaped out:
# out[block_indices[b]] = dequant(cache[block_indices[b]]) (distinct slots), with lengths given
# per cache slot. The output is compared against a float32 reference (grid lookup -> * scale ->
# hadamard with 1/head_dim); untouched slots and padding tokens must stay untouched.
# Reconstruction error vs the original keys is reported for context.

D = 2
HEAD_DIM = 128
NCODES = HEAD_DIM // D  # 64 codes per head
KV_HEADS = [2, 3, 4, 8]  # 3 exercises the odd-n_kv tail (half-warp idles on the last head)
HADAMARD_SCALE = 1.0 / HEAD_DIM

GRID_PATH = "/home/aabocharnikov/src/ShadowKV/opencompass/opencompass/grids/EDEN2-256.pt"


def check_sample(idx, scales, got, grid_bf16, chunk=1 << 13):
    # idx [n, NCODES] uint8, scales [n] float, got [n, HEAD_DIM] bf16 (real tokens * heads flattened)
    g = grid_bf16.float()
    for i in range(0, idx.shape[0], chunk):
        ref = g[idx[i:i + chunk].long()].flatten(start_dim=-2)        # [chunk, HEAD_DIM]
        ref = ref * scales[i:i + chunk].unsqueeze(-1)
        ref = hadamard_transform(ref, scale=HADAMARD_SCALE)
        got_chunk = got[i:i + chunk].float()
        if torch.isnan(got_chunk).any() or not torch.allclose(got_chunk, ref, rtol=2e-2, atol=2e-2):
            return False, f"dequantized mismatch, max diff {(got_chunk - ref).abs().max().item():.5f}"
    return True, ""


def run_stress(n_iters, seed, max_len=8192):
    dev = "cuda"
    grid = torch.load(GRID_PATH, map_location="cpu", weights_only=True).to(torch.bfloat16).to(dev)
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    rng = random.Random(seed)
    fails = 0
    rel_err_sum, rel_err_n = 0.0, 0
    for it in range(n_iters):
        n_kv = rng.choice(KV_HEADS)
        max_B = rng.randint(1, 8)
        min_len = 0 if it % 5 == 4 else 1                             # sometimes empty samples
        cache_lengths = [rng.randint(min_len, max_len) for _ in range(max_B)]  # per cache slot
        T = max(max(cache_lengths), 1)
        keys = torch.randn(max_B, n_kv, T, HEAD_DIM, dtype=torch.bfloat16, device=dev, generator=gen)
        lengths_t = torch.tensor(cache_lengths, dtype=torch.int32, device=dev)

        # fill the whole cache with the real quantize kernel (identity prefill)
        quantized = hq.higgs_quantize_heads(keys, lengths_t, grid, heads_first=True)

        identity = it % 4 == 0
        if identity:
            # block_indices=None + out=None path: all cache entries, identity mapping
            batch = max_B
            block_indices = list(range(max_B))
            out = hq.higgs_dequantize_heads(quantized, lengths_t, grid, HADAMARD_SCALE)
            has_canary = False
        else:
            # subset of active requests, distinct slots (out is written at the same slots)
            batch = rng.randint(1, max_B)
            block_indices = rng.sample(range(max_B), batch)
            block_indices_t = torch.tensor(block_indices, dtype=torch.int32, device=dev)
            out = torch.full((max_B, n_kv, T, HEAD_DIM), float("nan"),
                             dtype=torch.bfloat16, device=dev)       # canary to catch stray writes
            hq.higgs_dequantize_heads(quantized, lengths_t, grid, HADAMARD_SCALE,
                                      block_indices=block_indices_t, out=out)
            has_canary = True
        torch.cuda.synchronize()

        ok, msg = True, ""
        if has_canary:
            for slot in set(range(max_B)) - set(block_indices):      # untouched cache slots
                if not torch.isnan(out[slot]).all():
                    ok, msg = False, f"untouched slot {slot} written"
                    break
        for b in range(batch):
            if not ok:
                break
            slot = block_indices[b]
            L = cache_lengths[slot]
            if has_canary and L < T and not torch.isnan(out[slot, :, L:]).all():
                ok, msg = False, f"padding written at slot {slot}"
                break
            if L == 0:
                continue
            ok, msg = check_sample(
                quantized.idx[slot, :, :L].reshape(-1, NCODES),
                quantized.scales[slot, :, :L].reshape(-1),
                out[slot, :, :L].reshape(-1, HEAD_DIM),
                grid,
            )
            if not ok:
                msg = f"b={b} slot={slot}: {msg}"
                break
            diff = (out[slot, :, :L].float() - keys[slot, :, :L].float()).norm()
            rel_err_sum += (diff / keys[slot, :, :L].float().norm()).item()
            rel_err_n += 1
        if not ok:
            fails += 1
            print(f"FAIL it={it} max_B={max_B} batch={batch} n_kv={n_kv} "
                  f"block_indices={block_indices} lengths={cache_lengths}: {msg}")
        if (it + 1) % 20 == 0:
            print(f"  {it + 1}/{n_iters} done, fails={fails}, "
                  f"mean relative reconstruction error {rel_err_sum / max(rel_err_n, 1):.4f}")
            torch.cuda.empty_cache()
    print(f"stress: {n_iters - fails}/{n_iters} OK, "
          f"mean relative reconstruction error vs original keys {rel_err_sum / max(rel_err_n, 1):.4f}")
    return fails == 0


if __name__ == "__main__":
    n_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1234
    print(f"device: {torch.cuda.get_device_name()}  grid={GRID_PATH.split('/')[-1]}  "
          f"n_iters={n_iters} seed={seed}\n")
    ok = run_stress(n_iters, seed)
    print("\n" + ("ALL OK" if ok else "FAILED"))
