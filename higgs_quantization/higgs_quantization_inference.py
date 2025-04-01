import torch
import higgs_quantization_cuda

from collections import namedtuple

QuantizedTensor = namedtuple("QuantizedTensor", ["idx", "scales"])

def higgs_quantize(x: torch.Tensor) -> QuantizedTensor:
    higgs_quantization_cuda.higgs_quantize(x)


def higgs_dequantize(quantized: QuantizedTensor, grid: torch.Tensor) -> torch.Tensor:
    return higgs_quantization_cuda.higgs_dequantize(
        quantized.idx, 
        quantized.scales,
        grid
    )
