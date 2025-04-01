#pragma once 

struct DequantizeParams {
    int batch;
    
    int64_t idx_batch_stride;
    int64_t lattice_n_stride;
    int64_t dequantized_stride;

    void *__restrict__ idx_ptr;
    void *__restrict__ scales_ptr;
    void *__restrict__ lattice_ptr;
    void *__restrict__ dequantized_ptr;
};