import torch
import higgs_quantization as hq

# CUDA-event timing of higgs_quantize_heads over prefill-like shapes, for both grids
# ([256, 4] 2-bit / [256, 2] 4-bit) and both layouts (tokens-major / heads-major).
# GB/s is the input read rate (B * T * n_kv * head_dim * 2 bytes); the kernel is compute-bound
# on the brute-force 256-point search, so this is well below HBM peak by design.

HEAD_DIM = 128
GRID_DIR = "/home/aabocharnikov/src/ShadowKV/opencompass/opencompass/grids"
SHAPES = [(1, 8192, 8), (4, 32768, 8), (8, 131072, 2), (2, 131072, 8)]  # (B, T, n_kv)
N_WARMUP, N_REP = 5, 20


def bench(B, T, n_kv, d, heads_first):
    grid = torch.load(f"{GRID_DIR}/EDEN{d}-256.pt", map_location="cpu",
                      weights_only=True).to(torch.bfloat16).cuda()
    shape = (B, n_kv, T) if heads_first else (B, T, n_kv)
    keys = torch.randn(*shape, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    lengths = torch.full((B,), T, dtype=torch.int32, device="cuda")
    out = hq.QuantizedTensor(
        idx=torch.empty(*shape, HEAD_DIM // d, dtype=torch.uint8, device="cuda"),
        scales=torch.empty(shape, dtype=torch.float32, device="cuda"),
    )
    for _ in range(N_WARMUP):
        hq.higgs_quantize_heads(keys, lengths, grid, out, heads_first=heads_first)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(N_REP):
        hq.higgs_quantize_heads(keys, lengths, grid, out, heads_first=heads_first)
    end.record(); torch.cuda.synchronize()
    ms = start.elapsed_time(end) / N_REP
    gb = B * T * n_kv * HEAD_DIM * 2 / 1e9
    print(f"  d={d} heads_first={int(heads_first)} B={B} T={T} n_kv={n_kv}: "
          f"{ms:8.3f} ms, input {gb * 1000 / ms:6.1f} GB/s, {B * T * n_kv / ms / 1e3:5.0f} heads/us")


if __name__ == "__main__":
    print(f"device: {torch.cuda.get_device_name()}\n")
    for d in [4, 2]:
        for heads_first in [False, True]:
            for B, T, n_kv in SHAPES:
                bench(B, T, n_kv, d, heads_first)
            print()
