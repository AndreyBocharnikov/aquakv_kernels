# higgs_quantization

CUDA kernels for HIGGS quantization of the KV cache: per-head key quantization, dequantization
and landmark scoring. Everything below assumes `head_dim = 128`, bfloat16 data and CUDA tensors.

## Installation

Requirements: a CUDA GPU (developed and tuned on A100 / sm_80), PyTorch with CUDA and a matching
`nvcc` in `PATH`. From the repo root:

```bash
pip install . --no-build-isolation
```

The tests additionally need `fast_hadamard_transform` (used only for the reference
implementations) and the EDEN grid files.

## Example

```python
import torch
from higgs_quantization import higgs_quantize_heads, higgs_dequantize_heads, higgs_score

B, T, n_kv, n_q, head_dim = 2, 4096, 8, 32, 128
lengths = torch.tensor([4096, 3000], dtype=torch.int32, device="cuda")
keys = torch.randn(B, T, n_kv, head_dim, dtype=torch.bfloat16, device="cuda")

# 2-bit landmarks + scoring (tokens-major)
grid_2bit = torch.load("EDEN4-256.pt").to(torch.bfloat16).cuda()          # [256, 4]
landmarks = higgs_quantize_heads(keys, lengths, grid_2bit)                # idx [B, T, n_kv, 32], scales [B, T, n_kv]
query = torch.randn(B, n_q, head_dim, dtype=torch.bfloat16, device="cuda")
scores = higgs_score(landmarks, lengths, grid_2bit, query, 1 / head_dim)  # [B, n_kv, T]

# 4-bit kv cache: quantize heads-major, dequantize back
grid_4bit = torch.load("EDEN2-256.pt").to(torch.bfloat16).cuda()          # [256, 2]
keys_hm = keys.transpose(1, 2).contiguous()                               # [B, n_kv, T, head_dim]
quantized = higgs_quantize_heads(keys_hm, lengths, grid_4bit, heads_first=True)
keys_restored = higgs_dequantize_heads(quantized, lengths, grid_4bit, 1 / head_dim)  # [B, n_kv, T, head_dim]
```

## Usage

Common conventions:

- **Grids.** A grid is a `[256, d]` bfloat16 CUDA tensor of lattice points. `d = 4` (e.g.
  `EDEN4-256.pt`) gives 2-bit quantization, `d = 2` (e.g. `EDEN2-256.pt`) gives 4-bit
  quantization: one uint8 code indexes 256 points and covers `d` values, so 8 / d bits per value.
- **Layouts.** Tensors are either *tokens-major* `[B, T, n_kv_heads, ...]` or *heads-major*
  `[B, n_kv_heads, T, ...]`, where `T` is the padded sequence length. `head_dim` is always the
  contiguous last dimension.
- **`QuantizedTensor`** is a namedtuple `(idx, scales)` exported by the package.
- **KV cache.** The quantized tensors are a cache preallocated for `max_batch_size` requests of
  up to `max_seq_len` (`T`) tokens; only `batch_size <= max_batch_size` requests are active at a
  time. `block_indices` (`[batch_size]` int, identity by default, values distinct) maps each
  active request to its cache slot; all kernel outputs are also `[max_batch_size, ...]`-shaped
  and written at slot `block_indices[b]`. `lengths` (`[max_batch_size]` int, the tokens
  currently in each cache slot) is always per slot, indexed through `block_indices`. Untouched
  slots and padding tokens (`t >= lengths[block_indices[b]]`) are never read or written.

### `higgs_quantize_heads(x, lengths, grid, out=None, heads_first=False, block_indices=None) -> QuantizedTensor`

Prefill kernel. Quantizes every head vector of `x` independently: `scale = ||x[b, t, h]||`, then
the 128-point (unnormalized) Walsh–Hadamard transform is applied to the head, divided by
`scale`, and each group of `d` consecutive values is snapped to the nearest grid point.
Sample `b` is written into cache slot `block_indices[b]` of `out` — a scatter, so
`block_indices` values must be distinct. The cache token dim `max_T` may exceed the input's
`padded_T`. When `out=None`, an identity-shaped cache is allocated (`block_indices` must then
be `None` too, since `max_batch_size` cannot be inferred).

Both grids (2-bit `[256, 4]` and 4-bit `[256, 2]`) and both layouts are supported; the layout is
chosen with `heads_first` and applies to `x` and to both outputs.

Inputs:

- `x`: torch.Tensor, dtype = torch.bfloat16, shape = `[batch_size, padded_T, n_kv_heads, 128]`
  (`[batch_size, n_kv_heads, padded_T, 128]` if `heads_first=True`), contiguous
- `lengths`: torch.Tensor, dtype = int, shape = `[max_batch_size]` — tokens per cache slot
- `grid`: torch.Tensor, dtype = torch.bfloat16, shape = `[256, 4]` (2 bit) or `[256, 2]` (4 bit)
- `block_indices` (optional): torch.Tensor, dtype = int, shape = `[batch_size]` — cache slot
  each sample is written to; identity by default
- `out` (optional): the preallocated kv cache (`QuantizedTensor`), shapes as below

Outputs (a `QuantizedTensor`, the whole cache):

- `idx` (codes): torch.Tensor, dtype = torch.uint8, shape = `[max_batch_size, max_T, n_kv_heads, 128 // d]`
  (`[max_batch_size, n_kv_heads, max_T, 128 // d]` if `heads_first=True`)
- `scales` (per-head norms): torch.Tensor, dtype = torch.float32, shape = `[max_batch_size, max_T, n_kv_heads]`
  (`[max_batch_size, n_kv_heads, max_T]` if `heads_first=True`)

Tokens-major output with the 2-bit grid is exactly what `higgs_score` consumes; heads-major
output with the 4-bit grid is exactly what `higgs_dequantize_heads` consumes.

### `higgs_dequantize_heads(quantized, lengths, grid, hadamard_scale, block_indices=None, out=None) -> Tensor`

Decode kernel, the inverse of `higgs_quantize_heads(..., heads_first=True)`: looks the codes up
in the grid, multiplies by the per-head scale and applies the inverse Hadamard transform.
`quantized` is the whole kv cache and `out` spans it too; the dequantized entries land in the
same slots: `out[block_indices[b]] = hadamard(grid[idx[block_indices[b]]]) * scale *
hadamard_scale` (so `block_indices` values must be distinct). Pass `hadamard_scale = 1 / 128`.

Supports only the 4-bit `[256, 2]` grid and only the heads-major layout.

Inputs:

- `quantized.idx`: torch.Tensor, dtype = torch.uint8, shape = `[max_batch_size, n_kv_heads, max_T, 64]`
- `quantized.scales`: torch.Tensor, dtype = torch.float32, shape = `[max_batch_size, n_kv_heads, max_T]`
- `lengths`: torch.Tensor, dtype = int, shape = `[max_batch_size]` — tokens per cache slot
- `grid`: torch.Tensor, dtype = torch.bfloat16, shape = `[256, 2]`
- `hadamard_scale`: float, `1 / 128`
- `block_indices` (optional): torch.Tensor, dtype = int, shape = `[batch_size]` — kv-cache
  slots to dequantize (also the `out` slots written); identity over the whole cache by default
- `out` (optional): preallocated torch.Tensor to write into, shape as below

Output:

- dequantized keys: torch.Tensor, dtype = torch.bfloat16, shape = `[max_batch_size, n_kv_heads, max_T, 128]`

### `higgs_score(landmarks, lengths, grid, query, hadamard_scale, block_indices=None, out=None) -> Tensor`

Fused dequantization + attention-style scoring: for every (token, kv head) it dequantizes the
key head (grid lookup, scale, inverse Hadamard with `hadamard_scale = 1 / 128`) and returns the
**maximum dot product over the GQA group** of query heads mapped to that kv head:
`out[block_indices[b], h, t] = max_g <key[block_indices[b], t, h], query[b, h * G + g]>` with
`G = n_q_heads // n_kv_heads` — the scores land in the cache slot's row of `out`, so
`block_indices` values must be distinct.

Decode kernel. The landmarks hold the whole kv cache (`max_batch_size` entries) while the query
batch `batch_size` can be smaller: query `b` scores the tokens of kv-cache entry
`block_indices[b]` (defaults to the identity mapping).

Supports only the 2-bit `[256, 4]` grid and only tokens-major landmarks (i.e. the default
output of `higgs_quantize_heads`). Supported head counts: `n_kv_heads` in {2, 4, 8},
`n_q_heads` in {8, 16, 24, 32, 64} (8 and 16 cover tp4/tp2 shards of 32-head models with
replicated kv heads), `n_q_heads % n_kv_heads == 0`.

Inputs:

- `landmarks.idx`: torch.Tensor, dtype = torch.uint8, shape = `[max_batch_size, max_T, n_kv_heads, 32]`
- `landmarks.scales`: torch.Tensor, dtype = torch.float32, shape = `[max_batch_size, max_T, n_kv_heads]`
- `lengths`: torch.Tensor, dtype = int, shape = `[max_batch_size]` — tokens per cache slot
- `grid`: torch.Tensor, dtype = torch.bfloat16, shape = `[256, 4]`
- `query`: torch.Tensor, dtype = torch.bfloat16, shape = `[batch_size, n_q_heads, 128]`
  (a `[batch_size, 1, n_q_heads, 128]` is squeezed)
- `hadamard_scale`: float, `1 / 128`
- `block_indices` (optional): torch.Tensor, dtype = int, shape = `[batch_size]` — kv-cache
  entry scored by each query (also the `out` slot written); defaults to the identity mapping
- `out` (optional): preallocated torch.Tensor to write into, shape as below

Output:

- scores: torch.Tensor, dtype = torch.bfloat16, shape = `[max_batch_size, n_kv_heads, max_T]`

## Tests and benchmarks

Correctness tests are stress tests over random batch sizes, head counts, sequence lengths
(including empty samples) and, where supported, both grids and both layouts; they check outputs
against float32 references and verify that padding is never written. Run as
`python tests/<name>.py [n_iters] [seed]`. Benchmarks use CUDA-event timing over a set of
prefill-like shapes. The grid file paths are hardcoded at the top of each script.

| kernel | test | benchmark |
|---|---|---|
| `higgs_quantize_heads` | `tests/test_quantize_heads.py` | `tests/benchmark_quantize_heads.py` |
| `higgs_dequantize_heads` | `tests/test_dequantize_heads.py` | `tests/benchmark_dequantize_heads.py` |
| `higgs_score` | `tests/test_score.py` | `tests/bench_score.py` |

`tests/test_quantize_then_score.py` additionally checks the quantize -> score pipeline end to
end: keys quantized by `higgs_quantize_heads` are scored by `higgs_score` and compared against a
dequantize-and-dot float reference.
