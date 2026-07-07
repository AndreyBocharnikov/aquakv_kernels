import typing as tp 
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

def higgs_score(
        landmarks: QuantizedTensor,
        lengths: torch.Tensor,
        grid: torch.Tensor,
        query: torch.Tensor,
        hadamard_scale: float,
        out: tp.Optional[torch.Tensor] = None
) -> torch.Tensor:
    # `lengths`: [B] int, the true (unrounded) number of tokens per sample.
    # The kernel needs each sample's flattened range to be a multiple of tokens-per-warp
    # (so a warp never straddles a sample boundary), so we round up here and pass the cumsum.
    if query.ndim == 4:
        assert query.shape[1] == 1
        query = query.squeeze(1)

    n_kv_heads = landmarks.idx.shape[2]
    # tokens-per-warp = (32 lanes * 16 bytes) / (n_kv_heads * head_dim/d bytes);  head_dim=128, d=4 -> 16 // n_kv
    tokens_per_warp = 16 // n_kv_heads
    lengths = lengths.to(torch.int64)
    rounded = ((lengths + tokens_per_warp - 1) // tokens_per_warp) * tokens_per_warp
    cum_lengths = torch.zeros(lengths.shape[0] + 1, dtype=torch.int32, device=landmarks.idx.device)
    cum_lengths[1:] = torch.cumsum(rounded, 0).to(torch.int32)

    if out is None:
        out = torch.empty(landmarks.idx.shape[:3], dtype=query.dtype, device=query.device)  # [B, T, n_kv_head] scores

    higgs_quantization_cuda.higgs_score(
        landmarks.idx,
        landmarks.scales,
        cum_lengths,
        grid,
        query,
        out,
        hadamard_scale
    )

    return out

