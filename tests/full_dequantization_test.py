import numpy as np
import torch
from fast_hadamard_transform import hadamard_transform
import tqdm
from higgs_quantization_512_4_8 import higgs_dequantize_full, QuantizedTensor
from utils import set_seed
import random

device = "cuda:0"

GRIDS = {
    4: {16: "", 
        64: "", 
        256: torch.load("/home/aabocharnikov/EDEN4-256.pt", map_location=device).to(dtype=torch.bfloat16)},
    2: {}
}

def compute_reference(idx, scales, grid, add_predictions, hadamard_scale):
    reference = grid[idx.int()].flatten(start_dim=1).float() * scales.unsqueeze(dim=1).float()
    reference = hadamard_transform(reference, scale=hadamard_scale).flatten(start_dim=1) + add_predictions.float()
    return reference.bfloat16()

def generate_inputs(batch, channel_size, n_bytes, n, use_scales, use_hadamard_scale, use_add_predictions):
    idx = torch.randint(1, n, (batch, n_bytes)).to(dtype=torch.uint8).to(device)
        
    if use_scales:
        scales = torch.randn(batch, dtype=torch.bfloat16, device=device)
    else:
        scales = torch.ones(batch, dtype=torch.bfloat16, device=device)
    
    if use_hadamard_scale:
        hadamard_scale = random.uniform(-5, 5)
    else:
        hadamard_scale = 1
    
    if use_add_predictions:
        add_predictions = torch.randn((batch, channel_size), dtype=torch.bfloat16, device=device) # torch.arange(1, c + 1, dtype=torch.bfloat16, device=device).unsqueeze(dim=0).repeat(b, 1)
    else:
        add_predictions = torch.zeros((batch, channel_size), dtype=torch.bfloat16, device=device)

    return idx, scales, hadamard_scale, add_predictions

def test_general(n, d, c, B, use_scales, use_hadamard_scale, use_add_predictions, A=None, tqdm_off=False):
    a = 1 if A is None else A
    for b in tqdm.tqdm(range(a, B + 1), disable=tqdm_off):
        n_bytes = c // d
        
        idx, scales, hadamard_scale, add_predictions = generate_inputs(b, c, n_bytes, n, use_scales, use_hadamard_scale, use_add_predictions)
        
        grid = GRIDS[d][n]
        q = QuantizedTensor(idx, scales)
        
        reference = compute_reference(q.idx, q.scales, grid, add_predictions, hadamard_scale)
        
        idx_save = q.idx.clone()
        scales_save = q.scales.clone()
        add_predictions_save = add_predictions.clone()
        
        prediction = higgs_dequantize_full(q, grid, add_predictions, hadamard_scale)

        torch.testing.assert_close(prediction, reference, rtol = 1 / 128, atol = 1e-5) # , msg=str((n, d, c, b, use_scales, use_hadamard_scale, use_add_predictions, torch.max(torch.abs(reference - prediction))))
        assert torch.all(idx_save == q.idx)
        assert torch.all(scales_save == q.scales)
        assert torch.all(add_predictions_save == add_predictions)

def test_with_out(b, n_tokens, channel_size, d, n, use_scales, use_hadamard_scale, use_add_predictions):
    out = torch.empty(b, n_tokens, 2 * channel_size, device=device, dtype=torch.bfloat16)
    grid = GRIDS[d][n]

    for i in tqdm.tqdm(range(1, n_tokens + 1), desc=f"Batch size = {b}, channel_size = {channel_size}"):
        n_bytes = channel_size // d

        flatten_batch_size = i * b
        idx, scales, hadamard_scale, add_predictions = generate_inputs(flatten_batch_size, channel_size, n_bytes, n, use_scales, use_hadamard_scale, use_add_predictions)
        q = QuantizedTensor(idx, scales)
                
        reference = compute_reference(q.idx, q.scales, grid, add_predictions, hadamard_scale).reshape(b, i, -1)

        idx_save = q.idx.clone()
        scales_save = q.scales.clone()
        add_predictions_save = add_predictions.clone()
        
        higgs_dequantize_full(q, grid, add_predictions, out[:, :i, :channel_size], hadamard_scale)
        
        # print(b, i, channel_size, 'first')
        # print(out[:, :i, :channel_size])
        # print(reference)
        torch.testing.assert_close(out[:, :i, :channel_size], reference, rtol = 1 / 128, atol = 1e-5)
        assert torch.all(idx_save == q.idx)
        assert torch.all(scales_save == q.scales)
        assert torch.all(add_predictions_save == add_predictions)

        '-------------------'

        idx, scales, hadamard_scale, add_predictions = generate_inputs(flatten_batch_size, channel_size, n_bytes, n, use_scales, use_hadamard_scale, use_add_predictions)
        q = QuantizedTensor(idx, scales)
                
        reference = compute_reference(q.idx, q.scales, grid, add_predictions, hadamard_scale).reshape(b, i, -1)

        idx_save = q.idx.clone()
        scales_save = q.scales.clone()
        add_predictions_save = add_predictions.clone()

        higgs_dequantize_full(q, grid, add_predictions, out[:, :i, channel_size:], hadamard_scale)
        
        # print(b, i, channel_size, 'second')
        torch.testing.assert_close(out[:, :i, channel_size:], reference, rtol = 1 / 128, atol = 1e-5)
        assert torch.all(idx_save == q.idx)
        assert torch.all(scales_save == q.scales)
        assert torch.all(add_predictions_save == add_predictions)

# test_with_out(5, 10, 128, 4, 256, False, False, False)
# test_with_out(5, 10, 128, 4, 256, True, False, False)
# test_with_out(5, 10, 128, 4, 256, True, True, False)
MAX_ITERS = 10
with tqdm.tqdm(total=0, position=0, bar_format='{desc} | {elapsed} | Iterations: {n}') as pbar:
    while True:
        b = random.randint(1, 1024)
        channels = np.random.choice([128, 256, 512, 1024])
        max_rows_per_block = 1024 / (channels / 64)
        flattened_batch_size = np.random.randint(216 * max_rows_per_block * 3)
        n_tokens = flattened_batch_size // b
        
        test_with_out(b, n_tokens, channels, 4, 256, True, True, True)
        pbar.update(1)

# for seed in tqdm.tqdm(range(100_000_000)):
    # test_general(256, 4, 128, 462, False, True)

# set_seed(43)
# test_general(256, 4, 128, 128, True, True, True)

# test_general(256, 4, 128, 216 * 2 * 5, False, False, False)
# test_general(256, 4, 128, 216 * 2 * 5, True, False, False)
# test_general(256, 4, 128, 216 * 2 * 5, True, True, False)
# 216 * 2 * 512 * 3

# 128 channels
# test_general(256, 4, 128, 216 * 512 * 3, False, False, False, A=216 * 512 + 43880) # 216 * 512 + 216
# test_general(256, 4, 128, 216 * 512 * 3, True, True, True) # 216 * 512 + 216

# test_general(256, 4, 128, 772351, True, True, True, 772351)

# 256 channels
# test_general(256, 4, 256, 216 * 256 * 3, True, True, True)

# 512 channels
# test_general(256, 4, 512, 216 * 128 * 3, False, False, False)
# test_general(256, 4, 512, 216 * 128 * 3, True, True, True)

# 1024
# test_general(256, 4, 1024, 216 * 64 * 3, False, False, False)
# test_general(256, 4, 1024, 216 * 64 * 3, True, True, True)

"""
MAX_ITERS = 10
with tqdm.tqdm(total=0, position=0, bar_format='{desc} | {elapsed} | Iterations: {n}') as pbar:
    while True:
        channels = np.random.choice([128, 256, 512, 1024])
        max_rows_per_block = 1024 / (channels / 64)
        B = np.random.randint(216 * max_rows_per_block * MAX_ITERS)
        test_general(256, 4, channels, B, True, True, True, A=B, tqdm_off=True)
        pbar.update(1)
"""
# /usr/local/cuda-12.4/bin/compute-sanitizer