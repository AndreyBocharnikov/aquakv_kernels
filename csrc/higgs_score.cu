#include "ATen/core/TensorBody.h"
#include "ATen/core/interned_strings.h"
#include "c10/util/ArrayRef.h"
#include <cstddef>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "higgs_quantizer.h"
#include "c10/util/Exception.h"
#include <variant>

template <size_t kNumQHeads, size_t kNumKVHeads, size_t kThreadsPerBlock, size_t kLatticeSharedMemCopy>
__global__ void __launch_bounds__(kThreadsPerBlock) LandmarksScoreKernel(
    void *__restrict__ landmarksPtr,
    // std::array<long, 4> landmarksStrides,
    void *__restrict__ scalesPtr,
    void *__restrict__ queryPtr,
    // std::array<long, 3> queryStrides,
    void *__restrict__ scoresPtr,
    // std::array<long, 3> scoresStrides,
    size_t batchSize,
    size_t T,
    size_t queryBatchStride,
    size_t scoresBatchStride,
    int *__restrict__ cumulativeLengthes,
    void *__restrict__ lattice_ptr,
    float hadamard_scale
) {
    constexpr int N = 256;
    constexpr int D = 4;
    constexpr int kLatticeSize = D * N * sizeof(nv_bfloat16) * kLatticeSharedMemCopy / sizeof(bfloat4);
    __shared__ bfloat4 lattice[kLatticeSize];

    auto lattice_load = reinterpret_cast<float4*>(lattice_ptr);
    constexpr int kWarpSize = 32;
    int lane_id = threadIdx.x % kWarpSize;
    int latticeLane = threadIdx.x % kLatticeSharedMemCopy;                          // which lattice copy this thread uses
    constexpr int kNLoadsForLattice = D * N * sizeof(nv_bfloat16) / sizeof(float4); // float4s to cover one copy of the grid
    #pragma unroll
    for (int i = threadIdx.x; i < kNLoadsForLattice; i += blockDim.x) {
	float4 latticeValues = lattice_load[i];
        bfloat4* latticeElems = reinterpret_cast<bfloat4*>(&latticeValues); 
	constexpr int kNLoadedValues = sizeof(float4) / sizeof(bfloat4);   // bfloat4 (d=4 point) per float4 = 2
	#pragma unroll
	for (int j = 0; j < kNLoadedValues; ++j) {
            bfloat4 latticeElement = latticeElems[j];
            #pragma unroll
            for (int k = 0; k < kLatticeSharedMemCopy; k++) {
                int smem_location = i * kNLoadedValues * kLatticeSharedMemCopy + j * kLatticeSharedMemCopy + k ^ latticeLane;
                lattice[smem_location] = latticeElement;
	    }
	}
    }
    __syncthreads();

    __shared__ int4 quantizedBytes[kThreadsPerBlock];  // one int4 (16 code bytes) per thread
    constexpr int kHeadDim = 128;
    constexpr int kNBytesPerHead = kHeadDim / D;
    constexpr int kNBytesPerToken = kNumKVHeads * kNBytesPerHead; // 256 in case of k_kv_head = 8 and 128 in case of 4
    constexpr int kNThreadsPerToken = kNBytesPerToken / sizeof(float4);
    constexpr int kNBytesReadPerWarp = kWarpSize * sizeof(float4); // just 512
    constexpr int kNTokensPerWarp = kNBytesReadPerWarp / kNBytesPerToken; 
    static_assert(kNTokensPerWarp == 2 || kNTokensPerWarp == 4 || kNTokensPerWarp == 8, "Only n_kv_heads = 2, n_kv_heads = 4 and n_kv_heads = 8 are supported");
    constexpr int kNTokesPerBlock = kThreadsPerBlock / kWarpSize * kNTokensPerWarp;
    
    __shared__ __align__(16) float scales[kNTokesPerBlock * kNumKVHeads];
    using ScaleVec = std::conditional_t<kNumKVHeads == 2, float2, float4>;
    constexpr int kScaleVecFloats  = sizeof(ScaleVec) / sizeof(float);   // 2 or 4
    constexpr int kScaleVecsPerTok = kNumKVHeads / kScaleVecFloats;      // 1, 1, 2

    constexpr int kGQAGroupSize = kNumQHeads / kNumKVHeads;
    constexpr int kNWarpsPerBlock = kThreadsPerBlock / kWarpSize;
    constexpr int kScoresPerWarp = kNTokensPerWarp * kNumKVHeads;   // always 16
    __shared__ nv_bfloat16 scoresSmem[kNWarpsPerBlock * kScoresPerWarp]; 

    // all threads within a warp process tokens in the same sample (they have the same batch_idx)
    int warpIdx = threadIdx.x / kWarpSize;
    int firstTokenByWarp = blockIdx.x * kNTokesPerBlock + warpIdx * kNTokensPerWarp;
    int batchHint = 0;
    int cachedBatchIdx = -1;
    constexpr int landmarksTokenStride = kNumKVHeads * kNBytesPerHead / sizeof(int4); // codes are head_dim/d bytes per head
    int landmarksBatchStride = T * landmarksTokenStride;
    constexpr int scalesTokenStride = kNumKVHeads;
    int scalesBatchStride = T * scalesTokenStride; 
    auto landmarksLoad = reinterpret_cast<int4*>(landmarksPtr);
    auto scalesLoad = reinterpret_cast<float*>(scalesPtr);
    auto queryLoad = reinterpret_cast<nv_bfloat16*>(queryPtr);
    auto scoresStore = reinterpret_cast<nv_bfloat16*>(scoresPtr);
    for (int currentToken = firstTokenByWarp; currentToken < cumulativeLengthes[batchSize]; currentToken += gridDim.x * kNTokesPerBlock) {
	// алгоритм -- найти номер батча соотв токену с номером currentToken, сделать сдвиг на ссотв кол-во сэмплов, 
	// сдвинуть на нужное число варпов, начать грузить, но аккуратно с падингом который появился из-за округления вверх -- такого примера может не быть
	// проверить это можно видимо по макс длине последовательности
	const int batchIdx = FindBatchIdxFromHint(cumulativeLengthes, batchSize, currentToken, batchHint);
	batchHint = batchIdx;
	if (batchIdx != cachedBatchIdx) {
	    
	}
	int tokenNumberWithinSample = currentToken - cumulativeLengthes[batchIdx];
	int tokenNumberWithinWarp = threadIdx.x % warpSize / kNThreadsPerToken;
	int shiftWithinToken = threadIdx.x % warpSize % kNThreadsPerToken;
	// инвариант -- варп грузит те токеры которые обрабатывает. И все они принадлежать одному примеру батча.
	if (tokenNumberWithinSample + tokenNumberWithinWarp < T) {
	    // тут кажется баг -- Stride'ы считаются в кол-ве токенов а арифметика с указателями делается с int4
	    int shift = batchIdx * landmarksBatchStride + (tokenNumberWithinSample + tokenNumberWithinWarp) * landmarksTokenStride + shiftWithinToken;
	    quantizedBytes[threadIdx.x] = landmarksLoad[shift];
	}
	if (lane_id < kNTokensPerWarp) {
	    int scaleToLoad = tokenNumberWithinSample + lane_id;
	    if (scaleToLoad < T) {
		const float* src = scalesLoad + batchIdx * scalesBatchStride + scaleToLoad * scalesTokenStride;
		float* dst = &scales[(warpIdx * kNTokensPerWarp + lane_id) * kNumKVHeads];
		#pragma unroll
		for (int c = 0; c < kScaleVecsPerTok; ++c) {
		    reinterpret_cast<ScaleVec*>(dst)[c] = reinterpret_cast<const ScaleVec*>(src)[c];
		}
	    }
	}
        __syncthreads();

	float dequantized[4];
	#pragma unroll
	for (int currentWarpToken = 0; currentWarpToken < kNTokensPerWarp; ++currentWarpToken) {
	    #pragma unroll
	    for (int currentHead = 0; currentHead < kNumKVHeads; ++currentHead) {
		int shift = (warpIdx * kNTokensPerWarp + currentWarpToken) * kNBytesPerToken + currentHead * kNBytesPerHead + threadIdx.x % warpSize;
		bfloat4 dequantized_values = lattice[int(reinterpret_cast<uint8_t*>(quantizedBytes)[shift]) * kLatticeSharedMemCopy + latticeLane];
		// какие есть варианты со scale'ами -- грузить по 4 байта на каждый токен-голову;
		// загрузить 1 раз в регистры все 16 4-байтных скейла
		// загрузить 1 раз в smem все 16 4-байтных скейла (так не тратятся регистры, но мб из-за конфликтов будет дольше)
		float scale = scales[(warpIdx * kNTokensPerWarp + currentWarpToken) * kNumKVHeads + currentHead];
		dequantized[0] = float(dequantized_values.lo.x) * scale;
		dequantized[1] = float(dequantized_values.lo.y) * scale;
		dequantized[2] = float(dequantized_values.hi.x) * scale;
		dequantized[3] = float(dequantized_values.hi.y) * scale;

		hadamard_thread(dequantized);
		hadamard_warp<cilog2(kWarpSize)>(dequantized);

		float groupMax = -INFINITY;
		#pragma unroll
		for (int gqa_head = 0; gqa_head < kGQAGroupSize; ++gqa_head) {
		    const nv_bfloat16* querySrc = queryLoad + batchIdx * queryBatchStride
		                               + (currentHead * kGQAGroupSize + gqa_head) * kHeadDim + lane_id * D;
		    bfloat4 query = *reinterpret_cast<const bfloat4*>(querySrc);

		    // 4 muls within the thread
		    float partial = float(query.lo.x) * dequantized[0]
		                  + float(query.lo.y) * dequantized[1]
		                  + float(query.hi.x) * dequantized[2]
		                  + float(query.hi.y) * dequantized[3];

		    // reduce the 32 partials across the warp (every lane ends up with the full dot)
		    #pragma unroll
		    for (int mask = kWarpSize / 2; mask > 0; mask >>= 1)
		        partial += __shfl_xor_sync(0xffffffffu, partial, mask);

		    partial *= hadamard_scale;
		    groupMax = fmaxf(groupMax, partial);
		}

		// stash this (token, kv-head) max in smem; one lane writes it
		if (lane_id == 0) {
		    scoresSmem[warpIdx * kScoresPerWarp + currentWarpToken * kNumKVHeads + currentHead] = __float2bfloat16(groupMax);
		}
	    }
	}

	// every warp now has its 16 maxes in smem; 16 lanes each do one coalesced 2-byte write.
	// score index l = tokenInWarp * kNumKVHeads + head, and the output token stride is kNumKVHeads,
	// so global offset = base + l -> lanes 0..15 hit 16 consecutive bf16 (one coalesced store).
	__syncwarp();
	if (lane_id < kScoresPerWarp) {
	    int tokenInWarp = lane_id / kNumKVHeads;
	    int tokenWithinSample = tokenNumberWithinSample + tokenInWarp;
	    if (tokenWithinSample < T) {  // skip padding tokens
	        scoresStore[batchIdx * scoresBatchStride + tokenNumberWithinSample * kNumKVHeads + lane_id]
	            = scoresSmem[warpIdx * kScoresPerWarp + lane_id];
	    }
	}
    }
}

template <size_t kThreadsPerBlock, size_t kLatticeSharedMemCopy>
void LandmarksScoreImpl(
    at::Tensor &landmarks,
    at::Tensor &scales,
    at::Tensor &cum_lengths,
    at::Tensor &lattice,
    at::Tensor &query,
    at::Tensor &out,
    float hadamard_scale
) {
    int n_q_heads = query.size(1);
    int n_kv_heads = landmarks.size(2);

    // std::array<long, 4> landmarksStrides = {landmarks.strides().at(0), landmarks.strides().at(1), landmarks.strides().at(2), landmarks.strides().at(3)};
    // std::array<long, 4> queryStrides = {query.strides().at(0), query.strides().at(1), query.strides().at(2)};
    // std::array<long, 4> scoreStrides = {out.strides().at(0), out.strides().at(1), out.strides().at(2), out.strides().at(3)};

    try {
	std::visit([&](auto numQHeads, auto numKVHeads) {
	    constexpr int NumQHeads = std::decay_t<decltype(numQHeads)>::value;
	    constexpr int NumKVHeads = std::decay_t<decltype(numKVHeads)>::value;

	    int device = 0;
	    cudaGetDevice(&device);

	    auto* kernelInstance = LandmarksScoreKernel<NumQHeads, NumKVHeads, kThreadsPerBlock, kLatticeSharedMemCopy>;
	    int numBlocks = 0;
	    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, kernelInstance, kThreadsPerBlock, 0);
	    
	    cudaDeviceProp props{};
	    cudaGetDeviceProperties(&props, device);        
	    
	    const dim3 gridDim{numBlocks * props.multiProcessorCount, 1, 1};
	    const dim3 blockDim{kThreadsPerBlock, 1, 1};

	    at::cuda::CUDAGuard device_guard{(char)landmarks.get_device()};
	    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
 
	    kernelInstance<<<gridDim, blockDim, 0, stream>>>(
		landmarks.data_ptr(),
		scales.data_ptr(),
		query.data_ptr(),
		out.data_ptr(),
		static_cast<size_t>(landmarks.size(0)),   // batchSize
		static_cast<size_t>(landmarks.size(1)),   // T (padded seq len)
		static_cast<size_t>(query.stride(0)),     // queryBatchStride
		static_cast<size_t>(out.stride(0)),       // scoresBatchStride
		reinterpret_cast<int*>(cum_lengths.data_ptr()),  // cumulativeLengthes (int32)
		lattice.data_ptr(),
		hadamard_scale
	    );
	},
	make_int_variant<24, 32, 64>(n_q_heads),
	make_int_variant<2, 4, 8>(n_kv_heads));
    } catch (const std::bad_variant_access& _) {
	TORCH_CHECK(false, "Unsupported Landmarks configuration: n_kv_head = ", n_kv_heads, " , n_q_heads = ", n_q_heads)
    }
}


void LandmarksScore(
    at::Tensor &landmarks,
    at::Tensor &scales,
    at::Tensor &cum_lengths,
    at::Tensor &lattice,
    at::Tensor &query,
    at::Tensor &out,
    float hadamard_scale
) {
    LandmarksScoreImpl<512, 16>(landmarks, scales, cum_lengths, lattice, query, out, hadamard_scale);
}

