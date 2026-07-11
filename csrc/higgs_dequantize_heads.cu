#include <cstddef>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "higgs_quantizer.h"

// Inverse of HeadsQuantizeKernel for the [2, 256] (4 bit) grid and the heads-major layout:
//   out[b, h, t, :] = hadamard(lattice[codes[b, h, t, :]].flatten()) * scales[b, h, t] * hadamard_scale
// codes are [B, n_kv_heads, T, head_dim / 2] uint8, scales [B, n_kv_heads, T] float,
// out [B, n_kv_heads, T, head_dim] bf16. No predictor add, just plain dequantization.
//
// Same warp-per-token enumeration through cumulativeLengthes as the quantize kernel: lane l
// produces elements [4l, 4l + 4) of the head (code bytes 2l and 2l + 1), padding tokens are
// never touched, lengths need no rounding on the python side.
template <size_t kThreadsPerBlock>
__global__ void __launch_bounds__(kThreadsPerBlock) HeadsDequantizeKernel(
    const void *__restrict__ idxPtr,
    const void *__restrict__ scalesPtr,
    void *__restrict__ outPtr,
    const int *__restrict__ cumulativeLengthes,
    const void *__restrict__ latticePtr,
    size_t batchSize,
    size_t T,
    size_t nKvHeads,
    float hadamard_scale
) {
    constexpr int N = 256;
    constexpr int D = 2;
    constexpr int kHeadDim = 128;
    constexpr int kNCodesPerHead = kHeadDim / D;         // 64
    constexpr int kElemsPerLane = kHeadDim / kWarpSize;  // 4

    // Lattice lookups are data-dependent here (indexed by code bytes), so unlike the quantize
    // kernel bank conflicts are possible. One entry is a single 4-byte bank word, so with one
    // copy per lane, laid out as lattice[entry * 32 + lane], lane l always hits bank l --
    // conflict-free without any swizzling. 256 * 32 * 4 bytes = 32KB.
    constexpr int kLatticeCopies = kWarpSize;
    __shared__ __nv_bfloat162 lattice[N * kLatticeCopies];

    auto latticeLoad = reinterpret_cast<const float4*>(latticePtr);
    constexpr int kNLoadsForLattice = D * N * sizeof(nv_bfloat16) / sizeof(float4);
    constexpr int kNLoadedValues = sizeof(float4) / sizeof(__nv_bfloat162); // lattice points per float4 = 4
    #pragma unroll
    for (int i = threadIdx.x; i < kNLoadsForLattice; i += blockDim.x) {
        float4 latticeValues = latticeLoad[i];
        auto latticeElems = reinterpret_cast<__nv_bfloat162*>(&latticeValues);
        #pragma unroll
        for (int j = 0; j < kNLoadedValues; ++j) {
            #pragma unroll
            for (int c = 0; c < kLatticeCopies; ++c) {
                lattice[(i * kNLoadedValues + j) * kLatticeCopies + c] = latticeElems[j];
            }
        }
    }
    __syncthreads();

    const int laneId = threadIdx.x % kWarpSize;
    const int globalWarpIdx = (blockIdx.x * kThreadsPerBlock + threadIdx.x) / kWarpSize;
    const int nWarps = gridDim.x * (kThreadsPerBlock / kWarpSize);
    const int totalTokens = cumulativeLengthes[batchSize];

    auto idxLoad = reinterpret_cast<const uint16_t*>(idxPtr); // 2 code bytes per lane
    auto scalesLoad = reinterpret_cast<const float*>(scalesPtr);
    auto outStore = reinterpret_cast<bfloat4*>(outPtr);

    int batchHint = 0;
    for (int currentToken = globalWarpIdx; currentToken < totalTokens; currentToken += nWarps) {
        const int batchIdx = FindBatchIdxFromHint(cumulativeLengthes, batchSize, currentToken, batchHint);
        batchHint = batchIdx;
        const int tokenWithinSample = currentToken - cumulativeLengthes[batchIdx];
        for (int head = 0; head < nKvHeads; ++head) {
            const size_t row = (size_t(batchIdx) * nKvHeads + head) * T + tokenWithinSample;

            uint16_t codes = idxLoad[row * (kNCodesPerHead / 2) + laneId];
            const float mult = scalesLoad[row] * hadamard_scale;

            float x[kElemsPerLane];
            float2 group0 = __bfloat1622float2(lattice[(codes & 0xff) * kLatticeCopies + laneId]);
            float2 group1 = __bfloat1622float2(lattice[(codes >> 8) * kLatticeCopies + laneId]);
            x[0] = group0.x; x[1] = group0.y; x[2] = group1.x; x[3] = group1.y;

            hadamard_thread(x);
            hadamard_warp<cilog2(kWarpSize)>(x);

            bfloat4 result;
            result.lo = __float22bfloat162_rn({x[0] * mult, x[1] * mult});
            result.hi = __float22bfloat162_rn({x[2] * mult, x[3] * mult});
            outStore[row * (kHeadDim / kElemsPerLane) + laneId] = result;
        }
    }
}

template <size_t kThreadsPerBlock>
void HeadsDequantizeImpl(
    at::Tensor &idx,
    at::Tensor &scales,
    at::Tensor &cum_lengths,
    at::Tensor &lattice,
    at::Tensor &out,
    float hadamard_scale
) {
    at::cuda::CUDAGuard device_guard{(char)idx.get_device()};

    auto* kernelInstance = HeadsDequantizeKernel<kThreadsPerBlock>;
    int numBlocks = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, kernelInstance, kThreadsPerBlock, 0);

    // raw cudaGetDeviceProperties takes ~1ms per call and would stall every launch, torch caches it
    int smCount = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;

    const dim3 gridDim{unsigned(numBlocks * smCount), 1, 1};
    const dim3 blockDim{unsigned(kThreadsPerBlock), 1, 1};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    kernelInstance<<<gridDim, blockDim, 0, stream>>>(
        idx.data_ptr(),
        scales.data_ptr(),
        out.data_ptr(),
        reinterpret_cast<int*>(cum_lengths.data_ptr()),
        lattice.data_ptr(),
        static_cast<size_t>(idx.size(0)),   // batchSize
        static_cast<size_t>(idx.size(2)),   // T (padded seq len)
        static_cast<size_t>(idx.size(1)),   // nKvHeads
        hadamard_scale
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void HeadsDequantize(
    at::Tensor &idx,
    at::Tensor &scales,
    at::Tensor &cum_lengths,
    at::Tensor &lattice,
    at::Tensor &out,
    float hadamard_scale
) {
    HeadsDequantizeImpl<512>(idx, scales, cum_lengths, lattice, out, hadamard_scale);
}
