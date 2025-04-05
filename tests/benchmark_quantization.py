import torch
import time
import matplotlib.pyplot as plt
import numpy as np

from higgs_quantization import higgs_quantize
from utils import set_seed, target_quantization

device = "cuda:6"

def create_input(batch_size, channel_size):
    x = 10_000 * torch.randn((batch_size, channel_size), dtype=torch.bfloat16, device=device)
    return x

def benchmakr(grid, grid_norm, B, channel_size, n_warmup=10, n_iters=100):
    n, d = grid.shape
    assert channel_size % d == 0, (channel_size, d)
    
    for i in range(n_warmup):
        x = create_input(B, channel_size)
        torch.cuda.synchronize()
        _ = higgs_quantize(x, grid)
        torch.cuda.synchronize()

    x = create_input(B, channel_size)    
    torch.cuda.synchronize()
    my_times = []
    for _ in range(n_iters):
        my_kernel_start_time = time.time()    
        _ = higgs_quantize(x, grid)
        torch.cuda.synchronize()
        my_kernel_end_time = time.time()
        my_times.append(my_kernel_end_time - my_kernel_start_time)

    for i in range(n_warmup):
        x = create_input(B, channel_size).to(float).reshape(B, -1, 4)

        grid_ = grid.to(float)
        torch.cuda.synchronize()
        _ = torch.argmin(-2 * x @ grid_.T + grid_norm, dim=-1)
        torch.cuda.synchronize()

    x = create_input(B, channel_size).to(float).reshape(B, -1, 4)
    grid_ = grid.to(float)
    torch.cuda.synchronize()
    reference_times = []
    for _ in range(n_iters):
        reference_start_time = time.time()
        _ = torch.argmin(-2 * x @ grid_.T + grid_norm, dim=-1)
        torch.cuda.synchronize()
        reference_end_time = time.time()
        reference_times.append(reference_end_time - reference_start_time)

    return sorted(my_times)[:n_iters // 2], sorted(reference_times)[:n_iters // 2]

set_seed(42)

grid = torch.load("/home/aabocharnikov/EDEN4-256.pt").to(dtype=torch.bfloat16).to(device)
grid_norm = torch.linalg.norm(grid, dim=1).square()
my_times, ref_times = benchmakr(grid, grid_norm, 24 * 1024, 1024)
n_iters = 100
my_mean_time = 1e6 * (sum(my_times) / len(my_times))
ref_mean_time = 1e6 * sum(ref_times) / len(ref_times)
print("My time -", my_mean_time, " ref time -", ref_mean_time)