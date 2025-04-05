import torch
import time
import matplotlib.pyplot as plt
import numpy as np

from higgs_quantization import higgs_dequantize, QuantizedTensor
from utils import set_seed

device = "cuda:6"

def create_input(n, b, n_bytes):
    idx = torch.randint(0, n, (b, n_bytes)).to(dtype=torch.uint8).to(device)
    scales = torch.ones(b, dtype=torch.bfloat16).to(device)
    a = QuantizedTensor(idx, scales)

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
    my_times = []
    for _ in range(n_iters):
        my_kernel_start_time = time.time()    
        _ = higgs_dequantize(a, grid)
        torch.cuda.synchronize()
        my_kernel_end_time = time.time()
        my_times.append(my_kernel_end_time - my_kernel_start_time)

    for i in range(n_warmup):
        _, idx, scales = create_input(n, B, n_bytes)
        scales = scales.unsqueeze(dim=1)
        idx = idx.int()
        torch.cuda.synchronize()
        _ = grid[idx].flatten(start_dim=1) * scales
        torch.cuda.synchronize()

    _, idx, scales = create_input(n, B, n_bytes)
    scales = scales.unsqueeze(dim=1)
    idx = idx.int()
    torch.cuda.synchronize()
    reference_times = []
    for _ in range(n_iters):
        reference_start_time = time.time()
        _ = grid[idx].flatten(start_dim=1) * scales
        torch.cuda.synchronize()
        reference_end_time = time.time()
        reference_times.append(reference_end_time - reference_start_time)

    return sorted(my_times)[:n_iters // 2], sorted(reference_times)[:n_iters // 2]

set_seed(42)

grid = torch.load("/home/aabocharnikov/EDEN4-256.pt").to(dtype=torch.bfloat16).to(device)
n_iters = 100
c = 128
for batch_sizes, name in zip(
        [list(range(16, 128, 16)), list(range(128, 512, 128)) + list(range(512, 2048, 512)) + list(range(2048, 4 * 2048, 1024)), list(range(8 * 2048, 128 * 1024 + 1, 8 * 2048))], 
        ["small batches", "mid batches", "big_batches"]):
    all_my_times = []
    all_ref_times = []
    for batch_size in batch_sizes:
        my_time, ref_time = benchmakr(grid, batch_size, c, n_iters=n_iters)
        my_kernel_avg_time = sum(my_time) / n_iters
        reference_avg_time = sum(ref_time) / n_iters
        print("Batch size = ", batch_size, f'Reference operation average time: {reference_avg_time * 1e6:.2f} µs', f'My custom kernel average time: {my_kernel_avg_time * 1e6:.2f} µs')
        all_my_times.append(my_time)
        all_ref_times.append(ref_time)

    all_my_times = np.array(all_my_times).T * 1e6
    all_ref_times = np.array(all_ref_times).T * 1e6

    fig, ax = plt.subplots()
    if batch_sizes[0] == 16:
        w = 2
    else:
        w = np.array(batch_sizes) / 16
    vp1 = ax.violinplot(all_my_times, batch_sizes, widths=w, showmeans=True, showmedians=True, showextrema=False)
    vp2 = ax.violinplot(all_ref_times, batch_sizes, widths=w, showmeans=True, showmedians=True, showextrema=False)

    for pc in vp1['bodies']:
        pc.set_facecolor('blue')
        pc.set_edgecolor('black')
        pc.set_alpha(0.6)

    for pc in vp2['bodies']:
        pc.set_facecolor('orange')
        pc.set_edgecolor('black')
        pc.set_alpha(0.6)

    ax.plot([], [], color='blue', label='My Implementation')
    ax.plot([], [], color='orange', label='Reference Implementation')

    # Plot settings
    ax.set_xlabel('Batch Size')
    ax.set_ylabel('Time (microseconds)')
    if batch_sizes[0] >= 128:
        ax.set_xscale('log')
    ax.set_xticks(batch_sizes)
    ax.set_xticklabels(batch_sizes) 
    ax.tick_params(axis='x', labelsize=4)
    ax.grid(True)
    ax.legend(loc='upper left')

    plt.savefig(f"dequantization_c={c}_{name}.png", dpi=1200, bbox_inches='tight')
