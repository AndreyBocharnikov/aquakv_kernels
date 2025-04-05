import random
import numpy as np
import torch

def target_quantization(grid, grid_norm, x, batch_size, channel_size, chunk_size, device):
    x = x.reshape(batch_size, -1, 4)
    target_index = torch.empty((batch_size, channel_size // 4), dtype=torch.uint8, device=device)
    if batch_size > chunk_size:
        for i, chunk in enumerate(torch.split(x, chunk_size, dim=0)):
            chunk_idx = torch.argmin(-2 * (chunk.to(float) @ grid.to(float).T) + grid_norm, dim=-1)
            target_index[i * chunk_size: (i + 1) * chunk_size] = chunk_idx
    else:
        target_index = torch.argmin(-2 * (x.to(float) @ grid.to(float).T) + grid_norm, dim=-1) # b, c / 4, 4 @ 4, n = b, c / 4, n => b, c / 4
    return target_index

def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    
    # For GPU
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    
    # Ensure deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
