#pragma once

#include <cuda_runtime.h>

// Fused forward kernels (float32, row-major). Optimized variants require:
//   hidden % 4 == 0 and hidden <= 8192 (shared-memory row cache + float4 access).
void launch_layernorm_naive(const float* x, const float* gamma, const float* beta, float* y,
                            int rows, int hidden, cudaStream_t stream = nullptr);
void launch_layernorm_optimized(const float* x, const float* gamma, const float* beta, float* y,
                                int rows, int hidden, cudaStream_t stream = nullptr);
void launch_softmax_naive(const float* x, float* y, int rows, int hidden,
                          cudaStream_t stream = nullptr);
void launch_softmax_optimized(const float* x, float* y, int rows, int hidden,
                              cudaStream_t stream = nullptr);
