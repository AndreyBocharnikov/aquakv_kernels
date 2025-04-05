import random
import numpy as np
import torch
import tqdm

from higgs_quantization import higgs_quantize, QuantizedTensor
from utils import set_seed

set_seed(42)
device = "cuda:7"

grid = torch.load("/home/aabocharnikov/EDEN4-256.pt").to(dtype=torch.bfloat16).to(device)
grid_norm = torch.linalg.norm(grid, dim=1).square()

# batch_size = 2 * 108 + 1
MAX_BATCH_SIZE = 128 * 1024
for batch_size in tqdm.tqdm(range(8 * 1024, MAX_BATCH_SIZE)):
    x = 10_000 * torch.randn((batch_size, 1024), dtype=torch.bfloat16, device=device)
    prediction_index = higgs_quantize(x, grid)

    x = x.reshape(batch_size, -1, 4)
    target_index = torch.argmin(-2 * (x.to(float) @ grid.to(float).T) + grid_norm, dim=-1) # b, c / 4, 4 @ 4, n = b, c / 4, n => b, c / 4

    diff = torch.sum(target_index != prediction_index, dim=1)
    if torch.any(diff > 5):
        b = torch.nonzero(diff > 5, as_tuple=False).squeeze()[0]
        print(b, torch.sum(prediction_index[b] != target_index[b]))
        break
