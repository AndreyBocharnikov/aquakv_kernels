import random
import numpy as np
import torch
import tqdm

from higgs_quantization import higgs_dequantize, QuantizedTensor

device = "cuda:1"

def max_abs_value(a, b):
    return torch.max(torch.abs(a - b))

def n_diff(a, b):
    c = torch.zeros_like(a)
    c[torch.abs(a - b) != 0] = 1
    return torch.sum(c)

def test_lookup(grid, B, channel_size, rows_check=None):
    n, d = grid.shape
    assert channel_size % d == 0, (channel_size, d)
    n_bytes = channel_size // d
    idx = torch.randint(0, n, (B, n_bytes)).to(dtype=torch.uint8)
    scales = torch.ones(B, dtype=torch.bfloat16)
    a = QuantizedTensor(idx.to(device), scales.to(device))

    prediction = higgs_dequantize(a, grid)
    reference = grid[idx.int()].flatten(start_dim=1)

    # for i in range(B):
        # print(i, torch.max(torch.abs(reference[i] - prediction[i])).item())
    # print(max_abs_value(reference[4][:1024], prediction[4][:1024]))
    # print(reference[4][:64])
    # print(prediction[4][:64])

    # print(b, max_abs_value(prediction, reference).item())
    # if rows_check is None:
        # rows_check = prediction.shape[0]
    # prediction = prediction[:rows_check]
    # reference = reference[:rows_check]

    # inf_mask = torch.isinf(prediction)
    # inf_indices = torch.nonzero(inf_mask, as_tuple=False)
    # assert torch.all(torch.isfinite(prediction)), inf_indices
    assert torch.all(prediction == reference)
    # assert n_diff(prediction, reference) == 0, (n_diff(prediction, reference), torch.nonzero(prediction - reference, as_tuple=False), prediction.shape, B) 

# test_lookup_c_1024(64)
# test_lookup_c_1024(128)
# test_lookup_c_1024(163)

# for b in range(1, 64):
    # test_lookup_c_1024(b)

# for seed in range(100):
    # set_seed(1)
    # print(seed)
    # test_lookup_c_1024(10558)

def d_4_n_256_all_batches_test(max_batch_size=32768, n_tries=10):
    grid = torch.load("/home/aabocharnikov/EDEN4-256.pt").to(dtype=torch.bfloat16).to(device)
    for b in tqdm.tqdm(range(1, max_batch_size)):
        for _ in range(n_tries):
            test_lookup(grid, b, 1024)

# d_4_n_256_all_batches_test(128 * 1024, n_tries=1)

grid = torch.load("/home/aabocharnikov/EDEN4-256.pt").to(dtype=torch.bfloat16).to(device)
test_lookup(grid, 108 * 2 * 64, 1024)
# test_lookup(grid, 8192, 1024)
# test_lookup(grid, 64, 256)
# test_lookup(grid, 64, 512)

# def d_2_n_16():
    # grid = torch./load("/home/aabocharnikov/EDEN2-16.pt").to(dtype=torch.bfloat16).to(device)
