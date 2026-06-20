import random
import numpy as np
import torch
import tqdm
from fast_hadamard_transform import hadamard_transform

# import higgs_quantization_cuda
# import higgs_quantization_cuda_1024_1

# from higgs_quantization import higgs_dequantize_full, QuantizedTensor

import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--variant', choices=['1024_1', '1024_2', '128_10_4', '512_4_8', '256_8_4', '1024_1_32', '1024_2_16', '512_2_16', '768_2_16'], required=False, default=None)
parser.add_argument('--single_run',  action='store_true', default=False)
parser.add_argument('--python_baseline',  action='store_true', default=False)

args = parser.parse_args()

if args.python_baseline:
    assert args.variant is None
else:
    assert args.variant is not None

device = "cuda:0"

GRIDS = {
    4: {16: "", 
        64: "", 
        256: torch.load("/home/aabocharnikov/EDEN4-256.pt", map_location=device).to(dtype=torch.bfloat16)},
    2: {}
}

batch = 4
n_tokens = 64_000
channel_size = 1024
n, d = 256, 4
n_bytes = channel_size // d

grid = GRIDS[d][n]

out = torch.empty(batch, n_tokens, 2 * channel_size, device=device, dtype=torch.bfloat16)

def make_input(n_tokens):
    flatten_batch = batch * n_tokens

    idx = torch.randint(1, n, (flatten_batch, n_bytes)).to(dtype=torch.uint8).to(device)
        
    scales = torch.randn(flatten_batch, dtype=torch.bfloat16, device=device)
    hadamard_scale = random.uniform(-5, 5)
    add_predictions = torch.randn((flatten_batch, channel_size), dtype=torch.bfloat16, device=device)

    return idx, scales, hadamard_scale, add_predictions

def naive_python(idx, scales, hadamard_scale, add_predictions, out, n_tokens, channel_size):
    reference = grid[idx.int()].flatten(start_dim=1) * scales.unsqueeze(dim=1)
    reference = hadamard_transform(reference, scale=hadamard_scale).bfloat16() + add_predictions
    out[:, :n_tokens, :channel_size] = reference.view(-1, n_tokens, channel_size)


if args.python_baseline:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    times = []
    for i in tqdm.tqdm(range(1, n_tokens)):  
        idx, scales, hadamard_scale, add_predictions = make_input(i)
        start.record()
        naive_python(idx, scales, hadamard_scale, add_predictions, out, i, channel_size)
        end.record()

        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
        if i % 4_000 == 0:
            np.save(f"./benchmarking_dequantization_full_python_baseline", np.array(times))
else:
    import importlib

    module_name = f"higgs_quantization_{args.variant}"
    mod = importlib.import_module(module_name)

    # Now extract the required functions or classes
    higgs_dequantize_full = mod.higgs_dequantize_full
    QuantizedTensor = mod.QuantizedTensor

    if args.single_run:
        idx, scales, hadamard_scale, add_predictions = make_input(16_000)
        q = QuantizedTensor(idx, scales)
        higgs_dequantize_full(q, grid, add_predictions, out[:, :16_000, :channel_size], hadamard_scale)
    else:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        times = []
        for i in tqdm.tqdm(range(1, n_tokens)):  
            idx, scales, hadamard_scale, add_predictions = make_input(i)
            q = QuantizedTensor(idx, scales)
            start.record()
            higgs_dequantize_full(q, grid, add_predictions, out[:, :i, :channel_size], hadamard_scale)
            end.record()

            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
            if i % 4_000 == 0:
                np.save(f"./benchmarking_dequantization_full_{args.variant}", np.array(times))