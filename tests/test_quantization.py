import random
import numpy as np
import torch
import tqdm

from higgs_quantization import higgs_quantize
from utils import set_seed, target_quantization

set_seed(42)
device = "cuda:6"

grid = torch.load("/home/aabocharnikov/EDEN4-256.pt", map_location='cpu').to(dtype=torch.bfloat16).to(device)
grid_norm = torch.linalg.norm(grid, dim=1).square()

# batch_size = 2 * 108 + 1
# 8192 + 16300
min_pow = 7
max_pow = 13
channel_sizes = [2 ** p for p in range(min_pow, max_pow + 1)]
chunk_size = 4 * 1024
MAX_BATCH_SIZE = 128 * 1024
for _ in tqdm.tqdm(range(1_000_000_000)):
    batch_size = random.randint(1, MAX_BATCH_SIZE)
    channel_size = channel_sizes[random.randint(min_pow, max_pow) - min_pow]
    
    x = 10_000 * torch.randn((batch_size, channel_size), dtype=torch.bfloat16, device=device)
    prediction_index = higgs_quantize(x, grid)

    target_index = target_quantization(grid, grid_norm, x, batch_size, channel_size, chunk_size, device)

    diff = torch.sum(target_index != prediction_index, dim=1)
    if torch.any(diff > 5):
        b = torch.nonzero(diff > 5, as_tuple=False).squeeze()[0]
        print(batch_size, channel_size, b, torch.sum(prediction_index[b] != target_index[b]))
        break
