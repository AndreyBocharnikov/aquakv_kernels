import torch
import time

from higgs_quantization import higgs_dequantize, QuantizedTensor
from utils import set_seed

device = "cuda:1"

def create_input(n, b, n_bytes):
    idx = torch.randint(0, n, (b, n_bytes)).to(dtype=torch.uint8)
    scales = torch.ones(b, dtype=torch.bfloat16)
    a = QuantizedTensor(idx.to(device), scales.to(device))

    return a, idx, scales

def benchmakr(grid, B, channel_size, n_warmup=10, n_iters=100):
    n, d = grid.shape
    assert channel_size % d == 0, (channel_size, d)
    n_bytes = channel_size // d

    for i in range(n_warmup):
        a, _, _ = create_input(n, B, n_bytes)
        torch.cuda.synchronize()
        _ = higgs_dequantize(a, grid)
        torch.cuda.synchronize()

    a, _, _ = create_input(n, B, n_bytes)    
    torch.cuda.synchronize()
    my_kernel_start_time = time.time()
    for _ in range(n_iters):
        _ = higgs_dequantize(a, grid)
        torch.cuda.synchronize()
    my_kernel_end_time = time.time()
    my_kernel_avg_time = (my_kernel_end_time - my_kernel_start_time) / n_iters


    for i in range(n_warmup):
        _, idx, _ = create_input(n, B, n_bytes)
        idx = idx.int()
        torch.cuda.synchronize()
        _ = grid[idx].flatten(start_dim=1)
        torch.cuda.synchronize()

    _, idx, scales = create_input(n, B, n_bytes)
    idx = idx.int()
    torch.cuda.synchronize()
    reference_start_time = time.time()
    for _ in range(n_iters):
        _ = grid[idx].flatten(start_dim=1)
        torch.cuda.synchronize()
    reference_end_time = time.time()
    reference_avg_time = (reference_end_time - reference_start_time) / n_iters

    return my_kernel_avg_time, reference_avg_time

set_seed(42)

grid = torch.load("/home/aabocharnikov/EDEN4-256.pt").to(dtype=torch.bfloat16).to(device)
batch_size = 64
while (batch_size <= 8 * 8192):
    my_time, ref_time = benchmakr(grid, batch_size, 1024)
    print("Batch size = ", batch_size, f'Reference operation average time: {ref_time * 1e6:.2f} µs', f'My custom kernel average time: {my_time * 1e6:.2f} µs')
    batch_size *= 2