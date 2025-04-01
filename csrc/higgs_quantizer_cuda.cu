#include <iostream>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

#include "higgs_quantizer.h"

inline int __host__ __device__ ceildiv(int a, int b) {
  return (a + b - 1) / b;
}

struct __align__(8) bfloat4 {
    __nv_bfloat162 lo;
    __nv_bfloat162 hi;
};

struct __align__(64) float16 {
    float4 x, y, z, w;
};

struct dequantize_kernel_traits {
    static constexpr int KBankWordSize = 8;
    static constexpr int kThreadsPerWarp = 32;
    
    static constexpr int kDequantizedRowSize = 1024; // make template arg later
    static constexpr int kDequantizedByterPerElem = 2; // если делать template'ом, то save shared_mem должно быть такое же и соотв multiply_bfloat4_scalar создавать и возвращать float4
    static constexpr int kDequantizedBytesPerRow = kDequantizedRowSize * kDequantizedByterPerElem;
    static constexpr int kNLattice = 256, kDLattice = 4, kLatticeBytesPerElem = 2, KSharedMemCopy = 32;
    static constexpr int kQuantizedRowSize = kDequantizedRowSize / kDLattice;
    static constexpr int kRowBytes = kQuantizedRowSize * 1;
    
    static constexpr int kBytesPerLoad = 16;
    static constexpr int kThreadsPerRow = kRowBytes / kBytesPerLoad;

    static constexpr int kScaleBytesPerElem = 2;
    
    static constexpr int kNThreads = 1024;
    // kRowsPerThreadBlock - минимальное значение при котором треды в тредблоке не будут простаивать так как им нечего грузить
    // можно сделать больше тредблоков и в каждом будет грузится меньшее число строк но зачем
    static constexpr int kRowsPerThreadBlock = kNThreads / kThreadsPerRow;
    static constexpr int kLatticeElemsPerLoad = kBytesPerLoad / (kDLattice * kLatticeBytesPerElem);
    static constexpr int kNLoadsForLattice = kNLattice / kLatticeElemsPerLoad;
    static constexpr int kSharedMemSizeLattice = kNLattice * kDLattice * kLatticeBytesPerElem * KSharedMemCopy; // 256 * 4 * 2 * 32 = 65536
    // this allows us to make writing coalesed
    static constexpr int kSharedMemSizeSave = kNThreads * kBytesPerLoad; // 1024 * 16 = 16384
    static constexpr int kSharedMemSizeScales = 0; // kRowsPerThreadBlock * kScaleBytesPerElem;
    static constexpr int KNLoadsForScales = kSharedMemSizeScales / kBytesPerLoad;

    static constexpr int kSharedMemSize = kSharedMemSizeLattice + kSharedMemSizeSave + kSharedMemSizeScales;
};

__device__ __forceinline__ bfloat4 multiply_bfloat4_scalar(bfloat4 a, __nv_bfloat16 scalar) {
    __nv_bfloat162 scalar_vec = __nv_bfloat162(scalar, scalar);
    bfloat4 result;
    result.lo = __hmul2(a.lo, scalar_vec);
    result.hi = __hmul2(a.hi, scalar_vec);
    return result;
}

template<typename Ktraits>
__global__ __launch_bounds__(1024, 2)
void higgs_dequantize_d4_n256_kernel(DequantizeParams params) {
    extern __shared__ __align__(16) char smem_[];
    auto smem      = reinterpret_cast<bfloat4*>(smem_);
    auto smem_save = reinterpret_cast<bfloat4*>(smem_ + Ktraits::kSharedMemSizeLattice); // smem + Ktraits::kSharedMemSizeLattice / sizeof(bfloat4);
    auto smem_scale = reinterpret_cast<float4*>(smem_save) + Ktraits::KNLoadsForScales;
    
    // assert(reinterpret_cast<uintptr_t>(params.lattice_ptr) % alignof(float4) == 0);
    // printf("threadIdx.x %d, mem adrress %d\n", threadIdx.x, reinterpret_cast<uintptr_t>(params.lattice_ptr));
    auto lattice_load = reinterpret_cast<float4*>(params.lattice_ptr); //// 
    auto scales_load = reinterpret_cast<float4*>(params.scales_ptr);
    auto idx_load = reinterpret_cast<int4*>(params.idx_ptr);
    assert(reinterpret_cast<uintptr_t>(params.dequantized_ptr) % alignof(float4) == 0);
    auto dequantized_store = reinterpret_cast<float4*>(params.dequantized_ptr);
    const int lane_id = threadIdx.x % Ktraits::KSharedMemCopy;
    
    #pragma unroll
    for (int i = threadIdx.x; i < Ktraits::kNLoadsForLattice; i += blockDim.x) {
        float4 latticeValues = lattice_load[i];
        bfloat4* latticeElems = reinterpret_cast<bfloat4*>(&latticeValues); 
        #pragma unroll
        for (int j = 0; j < Ktraits::kLatticeElemsPerLoad; j++) {
            bfloat4 latticeElement = latticeElems[j];
            #pragma unroll
            for (int k = 0; k < Ktraits::KSharedMemCopy; k++) {
                int smem_location = threadIdx.x * Ktraits::kLatticeElemsPerLoad * Ktraits::KSharedMemCopy + j * Ktraits::KSharedMemCopy + k ^ lane_id;
                assert(smem_location < Ktraits::kSharedMemSizeLattice / 8);
                smem[smem_location] = latticeElement;
            }
        }
    }

    int nIters = ceildiv(params.batch, (gridDim.x * Ktraits::kRowsPerThreadBlock));
    int last_part_bytes_loaded = Ktraits::kNThreads * Ktraits::kBytesPerLoad; // case when all threads loaded usefull stuff
    const int padded_batches = ceildiv(params.batch, Ktraits::kRowsPerThreadBlock) * Ktraits::kRowsPerThreadBlock;
    auto smem_save_idxes = reinterpret_cast<int4*>(smem_save); // change correct adrress latter
    #pragma unroll
    for (int i = 0; i < nIters; ++i) {
        int rowIndex = i * gridDim.x * Ktraits::kRowsPerThreadBlock + blockIdx.x * Ktraits::kRowsPerThreadBlock + threadIdx.x / Ktraits::kThreadsPerRow;
        // assert(rowIndex < params.batch);
        if (rowIndex < params.batch) {
            // Ktraits::kThreadsPerRow неудачное название тут, но это то что нужно - кол-во байт в строке делённое на кол-во байт в int4 чтении (а у нас теперь idx_load - int4)
            assert(16 * (rowIndex * Ktraits::kThreadsPerRow + threadIdx.x % Ktraits::kThreadsPerRow) < Ktraits::kRowBytes * params.batch);
            smem_save_idxes[threadIdx.x] = idx_load[rowIndex * Ktraits::kThreadsPerRow + threadIdx.x % Ktraits::kThreadsPerRow];
        }
        __syncthreads();
        
        // first threadBlock that dont have all active threads - last active threadBlock 
        // case when some threads dont need to load anything, so we dont need to process it
        // if (params.batch % Ktraits::kRowsPerThreadBlock != 0 && padded_batches - rowIndex <= Ktraits::kRowsPerThreadBlock) {
            // last_part_bytes_loaded = params.batch % Ktraits::kRowsPerThreadBlock * Ktraits::kThreadsPerRow * Ktraits::kBytesPerLoad;
        // }

        if (i == nIters - 1) {
            if (rowIndex >= padded_batches) {
                last_part_bytes_loaded = 0;
            } else { 
                if (params.batch % Ktraits::kRowsPerThreadBlock != 0 && rowIndex >= padded_batches - Ktraits::kRowsPerThreadBlock) {
                    last_part_bytes_loaded = params.batch % Ktraits::kRowsPerThreadBlock * Ktraits::kThreadsPerRow * Ktraits::kBytesPerLoad;
                }
            }
        }
        if (i < nIters - 1) {
            assert(last_part_bytes_loaded == Ktraits::kNThreads * Ktraits::kBytesPerLoad);
        }

        // one warp is enough to load scales for threadBlock, unless kRowSize < 512
        /*
        if (threadIdx.x >= Ktraits::kNLoadsForLattice && threadIdx.x <= Ktraits::kNLoadsForLattice + Ktraits::KNLoadsForScales) {
            int i = threadIdx.x - Ktraits::kNLoadsForLattice;
            smem_scale[i] = scales_load[blockIdx.x * Ktraits::KNLoadsForScales + i];
        }
        __syncthreads();
        
        __nv_bfloat16 scale = reinterpret_cast<__nv_bfloat16*>(smem_scale)[threadIdx.x / Ktraits::kThreadsPerRow];
        */
        bfloat4 dequantized[Ktraits::KBankWordSize / 4];
        constexpr int kSharedMemoryReads = Ktraits::kBytesPerLoad / Ktraits::KBankWordSize;
        auto smem_read = reinterpret_cast<int2*>(smem_save_idxes); // тут кастится к int2 потому что sizeof(int2) = KBankWordSize. И кажется KBankWordSize = 4 всегда хуже поэтому мб и не нужен параметр KBankWordSize
        // тут есть 2 пути. Первый - делать выгрузки по 64 байта на тред, но у меня почему то упало reinterpret_cast<float16>(dequantized)
        // с error: cast to type "float16" is not allowed на reinterpret_cast<float16>(dequantized); который bfloat4 dequantized[Ktraits::KBankWordSize]; и я забил
        // Второй - пусть 4 треда читают один и тот же банк на 8 байт и из-за бродкаста это будет быстро. Тогда каждый из 4 тредов смотрит свои 2 байт
        // превращает их в 2 * d=4 * sizeof=2 = 16 и 32 треда делают выгрузку на 512 байт
        int thread_shift = threadIdx.x % 4;
        int thread_group = threadIdx.x / 4;        
        #pragma unroll
        for (int j = 0; j < kSharedMemoryReads; ++j) {
            // 2 - такое число байт чтобы 2 * d=4 * sizeof=2 = 16 что выгрузка - 512 байт
            // 4 потому что размер банка - 8 (чтобы конфликтов было 2 а не 4), а каждому треду нужно по 2 байта так как 2 * d=4 * sizeof=2 = 16 и 16 * 32 получается выгрузка на 512 байт
            for (int k = 0; k < 4; ++k) {
                // assert(8 * (j * Ktraits::kNThreads + k * Ktraits::kNThreads / 4 + thread_group) < last_part_bytes_loaded); // 16 * 1024 (1024 = Ktraits::kRowsPerThreadBlock * Ktraits::kThreadsPerRow)
                if (8 * (j * Ktraits::kNThreads + k * Ktraits::kNThreads / 4 + thread_group) < last_part_bytes_loaded) {
                    int2 codes = smem_read[j * Ktraits::kNThreads + k * Ktraits::kNThreads / 4 + thread_group];
                    const uint8_t* codes_adrress = reinterpret_cast<const uint8_t*>(&codes);
                    #pragma unroll
                    for (int l = 0; l < Ktraits::KBankWordSize / 4; ++l) {
                        dequantized[l] = smem[Ktraits::KSharedMemCopy * codes_adrress[2 * thread_shift + l] + lane_id];
                    }
                    int shift = ((i * gridDim.x + blockIdx.x) * Ktraits::kRowsPerThreadBlock * Ktraits::kDequantizedRowSize * Ktraits::kDequantizedByterPerElem) / sizeof(float4) + j * 4 * Ktraits::kNThreads + k * Ktraits::kNThreads + threadIdx.x;  // threadIdx.x = 4 * thread_group + thread_shift
                    assert(i * gridDim.x * Ktraits::kRowsPerThreadBlock + blockIdx.x * Ktraits::kRowsPerThreadBlock < params.batch);
                    assert(16 * shift < Ktraits::kRowBytes * params.batch * Ktraits::kDLattice * Ktraits::kLatticeBytesPerElem);
                    dequantized_store[shift] = *reinterpret_cast<float4*>(dequantized);
                }
            }
        }
        __syncthreads();
        // #pragma unroll
        // for (int j = 0; j < Ktraits::KBankWordSize; ++j) { // тут захардкожено 8 тоже потому что KBankWordSize = sizeof(int2) = 8
            // dequantized[j] = smem[Ktraits::KSharedMemCopy * codes_adrress[j] + lane_id];
        // }
    }
}

void higgs_dequantize_d4_n256_cuda(DequantizeParams &params, cudaStream_t stream) {
    using Ktraits = dequantize_kernel_traits;

    int device = -1;
    cudaDeviceProp prop;
    cudaGetDevice(&device);
    cudaGetDeviceProperties(&prop, device);
    int sms = prop.multiProcessorCount;
    // никогда не запускатеся больше чем 2 sms блоков потому что загружать очередной раз lattice в пямять это лишнее
    // после того как lattice уже загружен тред блок может загружать сколько угодно интексов, для этого не нужен другой тредблок
    // если батч маленький, то запуститься меньше чем sms * 2 тредблоков, если большой, то каждый тредблок сделает несколько итерацй
    // итерация внутри одного тредблока это лучше чем перезапуск тредблока
    int nThreadBlocks = min(sms * 2, ceildiv(params.batch, Ktraits::kRowsPerThreadBlock));
    // printf("sms = %d, nThreadBlocks = %d, smem = %d\n", sms, nThreadBlocks, Ktraits::kSharedMemSize);
    // int maxSharedMem;
    // cudaDeviceGetAttribute(&maxSharedMem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    // printf("Max opt-in shared memory per block: %d bytes\n", maxSharedMem);
    
    cudaDeviceSetSharedMemConfig(cudaSharedMemBankSizeEightByte);
    auto kernel = &higgs_dequantize_d4_n256_kernel<dequantize_kernel_traits>;
    cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Ktraits::kSharedMemSize
    );
    // cudaFuncSetCacheConfig(kernel, cudaFuncCachePreferShared);

    // int sharedMemPerSM = 0;
    // cudaDeviceGetAttribute(&sharedMemPerSM, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device);
    // printf("Max Shared Memory Per SM: %d bytes\n", sharedMemPerSM);

    // int maxSharedMemPerBlock = 0;
    // cudaDeviceGetAttribute(&maxSharedMemPerBlock, cudaDevAttrMaxSharedMemoryPerBlock, device);
    // printf("Max Shared Memory Per Block: %d bytes\n", maxSharedMemPerBlock);

    // std::cout << "Dynamic shared mem" << Ktraits::kSharedMemSize << '\n';

    // size_t dynamicSharedMem;
    // cudaOccupancyAvailableDynamicSMemPerBlock(&dynamicSharedMem, kernel, nThreadBlocks, Ktraits::kNThreads);
    // printf("Available Dynamic Shared Memory: %zu bytes\n", dynamicSharedMem);

    // cudaDevAttrMaxSharedMemoryPerMultiprocessor

    /*
    
    int numBlocksPerSM;
    cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &numBlocksPerSM,
        kernel,
        Ktraits::kNThreads,
        Ktraits::kSharedMemSize
    );

    if (err != cudaSuccess) {
        std::cerr << "Occupancy API error: " << cudaGetErrorString(err) << std::endl;
        return;
    }
    

    std::cout << "Max active blocks per SM: " << numBlocksPerSM << std::endl;

    int value;
    cudaDeviceGetAttribute(&value, cudaDevAttrMaxThreadsPerBlock, device);
    printf("Max Threads per Block: %d\n", value);

    cudaDeviceGetAttribute(&value, cudaDevAttrMaxThreadsPerMultiProcessor, device);
    printf("Max Threads per MultiProcessor: %d\n", value);

    cudaDeviceGetAttribute(&value, cudaDevAttrMaxBlocksPerMultiprocessor, device);
    printf("Max Blocks per Multiprocessor: %d\n", value);

    int minGridSize, blockSize;
    cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, kernel, 0, 0);
    printf("Suggested Block Size: %d\n", blockSize);

    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, kernel);
    printf("Registers per thread: %d\n", attr.numRegs);
    printf("Shared memory per block: %lu\n", attr.sharedSizeBytes);

    size_t dynamicSharedMem;
    cudaOccupancyAvailableDynamicSMemPerBlock(&dynamicSharedMem, kernel, nThreadBlocks, Ktraits::kNThreads);
    printf("Available Dynamic Shared Memory: %zu bytes\n", dynamicSharedMem);
    */

    kernel<<<nThreadBlocks, Ktraits::kNThreads, Ktraits::kSharedMemSize, stream>>>(params);
    
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // cudaDeviceSynchronize();
}