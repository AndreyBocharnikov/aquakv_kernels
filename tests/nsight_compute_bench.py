import torch
from higgs_quantization import higgs_dequantize, QuantizedTensor
from higgs_quantization.higgs_quantization_inference import higgs_quantize

device = "cuda:6"

grid = torch.load("/home/aabocharnikov/EDEN4-256.pt").to(dtype=torch.bfloat16).to(device)
n, d = grid.shape
B = 4 * 8192
channel_size = 1024
n_bytes = channel_size // d

def dequantization():
    idx = torch.randint(0, n, (B, n_bytes)).to(dtype=torch.uint8)
    scales = torch.ones(B, dtype=torch.bfloat16)
    a = QuantizedTensor(idx.to(device), scales.to(device))

    prediction = higgs_dequantize(a, grid)

def quantization():
    x = 10_000 * torch.randn((B, channel_size), dtype=torch.bfloat16, device=device)
    prediction_index = higgs_quantize(x, grid)

quantization()