import torch
import higgs_quantization_cuda

from collections import namedtuple

QuantizedTensor = namedtuple("QuantizedTensor", ["idx", "scales"])

def higgs_quantize(x: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    return higgs_quantization_cuda.higgs_quantize(x, grid)


def higgs_dequantize(quantized: QuantizedTensor, grid: torch.Tensor) -> torch.Tensor:
    return higgs_quantization_cuda.higgs_dequantize(
        quantized.idx, 
        quantized.scales,
        grid
    )

def higgs_dequantize_full(quantized: QuantizedTensor, grid: torch.Tensor, add_prediction: torch.Tensor, out: torch.Tensor, hadamard_scale) -> torch.Tensor:
    higgs_quantization_cuda.higgs_dequantize_full(
        quantized.idx, 
        quantized.scales,
        grid,
        add_prediction,
        out,
        hadamard_scale
    )