import torch
import higgs_quantization as hq

# CUDA-event timing of higgs_dequantize_heads (4-bit [256, 2] grid, heads-major layout).
# The kernel is memory-bound: per head-vector it reads 64 B of codes + 4 B scale and writes
# 256 B of bf16, so GB/s here counts total traffic (read + write).

HEAD_DIM = 128
HADAMARD_SCALE = 1.0 / HEAD_DIM
GRID_PATH = "/home/aabocharnikov/src/ShadowKV/opencompass/opencompass/grids/EDEN2-256.pt"
SHAPES = [(1, 8192, 8), (4, 32768, 8), (8, 131072, 2), (2, 131072, 8)]  # (B, T, n_kv)
N_WARMUP, N_REP = 5, 20


def bench(B, T, n_kv, grid):
    rows = B * n_kv * T
    quantized = hq.QuantizedTensor(
        idx=torch.randint(0, 256, (B, n_kv, T, HEAD_DIM // 2), dtype=torch.uint8, device="cuda"),
        scales=torch.rand(B, n_kv, T, dtype=torch.float32, device="cuda") + 10,
    )
    lengths = torch.full((B,), T, dtype=torch.int32, device="cuda")
    out = torch.empty(B, n_kv, T, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    for _ in range(N_WARMUP):
        hq.higgs_dequantize_heads(quantized, lengths, grid, HADAMARD_SCALE, out=out)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(N_REP):
        hq.higgs_dequantize_heads(quantized, lengths, grid, HADAMARD_SCALE, out=out)
    end.record(); torch.cuda.synchronize()
    ms = start.elapsed_time(end) / N_REP
    gb = rows * (HEAD_DIM // 2 + 4 + HEAD_DIM * 2) / 1e9  # codes read + scale read + out write
    print(f"  B={B} T={T} n_kv={n_kv}: {ms:8.3f} ms, traffic {gb * 1000 / ms:7.1f} GB/s, "
          f"{rows / ms / 1e3:5.0f} heads/us")


if __name__ == "__main__":
    print(f"device: {torch.cuda.get_device_name()}\n")
    grid = torch.load(GRID_PATH, map_location="cpu", weights_only=True).to(torch.bfloat16).cuda()
    for B, T, n_kv in SHAPES:
        bench(B, T, n_kv, grid)
