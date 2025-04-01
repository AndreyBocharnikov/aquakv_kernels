import torch
from higgs_quantization import higgs_dequantize, QuantizedTensor

device = "cuda:1"

grid = torch.load("/home/aabocharnikov/EDEN4-256.pt").to(dtype=torch.bfloat16).to(device)
n, d = grid.shape
B = 4 * 8192
channel_size = 1024
n_bytes = channel_size // d

idx = torch.randint(0, n, (B, n_bytes)).to(dtype=torch.uint8)
scales = torch.ones(B, dtype=torch.bfloat16)
a = QuantizedTensor(idx.to(device), scales.to(device))

prediction = higgs_dequantize(a, grid)
