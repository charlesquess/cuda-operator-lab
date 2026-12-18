#include "kernels.cuh"

#include <cfloat>
#include <cmath>
#include <stdexcept>

namespace {

constexpr int kBlock = 256;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
  }
  return v;
}

template <int BLOCK>
__device__ __forceinline__ float block_reduce_sum(float v, float* red) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) red[wid] = v;
  __syncthreads();
  v = (threadIdx.x < (BLOCK >> 5)) ? red[threadIdx.x] : 0.0f;
  if (wid == 0) v = warp_reduce_sum(v);
  if (threadIdx.x == 0) red[0] = v;
  __syncthreads();
  return red[0];
}

template <int BLOCK>
__device__ __forceinline__ float block_reduce_max(float v, float* red) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_reduce_max(v);
  if (lane == 0) red[wid] = v;
  __syncthreads();
  v = (threadIdx.x < (BLOCK >> 5)) ? red[threadIdx.x] : -FLT_MAX;
  if (wid == 0) v = warp_reduce_max(v);
  if (threadIdx.x == 0) red[0] = v;
  __syncthreads();
  return red[0];
}

template <int BLOCK>
__global__ void layernorm_naive_kernel(const float* __restrict__ x,
                                       const float* __restrict__ gamma,
                                       const float* __restrict__ beta,
                                       float* __restrict__ y, int rows, int hidden) {
  __shared__ float red[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const float* row_x = x + static_cast<size_t>(row) * hidden;
  float* row_y = y + static_cast<size_t>(row) * hidden;
  const int tid = threadIdx.x;
  float local_sum = 0.0f;
  float local_sq = 0.0f;
  for (int i = tid; i < hidden; i += BLOCK) {
    const float v = row_x[i];
    local_sum += v;
    local_sq += v * v;
  }
  const float sum = block_reduce_sum<BLOCK>(local_sum, red);
  // A warp may still be reading red[0] as another starts the second reduction.
  const float sq = block_reduce_sum<BLOCK>(local_sq, red + BLOCK / 32);
  const float mean = sum / hidden;
  const float var = fmaxf(sq / hidden - mean * mean, 0.0f);
  const float inv = rsqrtf(var + 1e-5f);
  for (int i = tid; i < hidden; i += BLOCK) {
    row_y[i] = (row_x[i] - mean) * inv * gamma[i] + beta[i];
  }
}

template <int BLOCK>
__global__ void layernorm_optimized_kernel(const float* __restrict__ x,
                                           const float* __restrict__ gamma,
                                           const float* __restrict__ beta,
                                           float* __restrict__ y, int rows, int hidden) {
  extern __shared__ float4 s4[];
  __shared__ float red[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int vec_n = hidden >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * hidden);
  // Shift before squaring: a large common offset can erase a small variance.
  const float origin = x4[0].x;
  float local_sum = 0.0f;
  float local_sq = 0.0f;
  for (int i = tid; i < vec_n; i += BLOCK) {
    float4 v = x4[i];
    v.x -= origin;
    v.y -= origin;
    v.z -= origin;
    v.w -= origin;
    s4[i] = v;
    local_sum += v.x + v.y + v.z + v.w;
    local_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  const float sum = block_reduce_sum<BLOCK>(local_sum, red);
  const float sq = block_reduce_sum<BLOCK>(local_sq, red + BLOCK / 32);
  const float mean = sum / hidden;
  const float var = fmaxf(sq / hidden - mean * mean, 0.0f);
  const float inv = rsqrtf(var + 1e-5f);

  const float4* g4 = reinterpret_cast<const float4*>(gamma);
  const float4* b4 = reinterpret_cast<const float4*>(beta);
  float4* y4 = reinterpret_cast<float4*>(y + static_cast<size_t>(row) * hidden);
  for (int i = tid; i < vec_n; i += BLOCK) {
    const float4 v = s4[i];
    const float4 g = g4[i];
    const float4 b = b4[i];
    float4 out;
    out.x = (v.x - mean) * inv * g.x + b.x;
    out.y = (v.y - mean) * inv * g.y + b.y;
    out.z = (v.z - mean) * inv * g.z + b.z;
    out.w = (v.w - mean) * inv * g.w + b.w;
    y4[i] = out;
  }
}

template <int BLOCK>
__global__ void softmax_naive_kernel(const float* __restrict__ x, float* __restrict__ y,
                                     int rows, int hidden) {
  __shared__ float red[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const float* row_x = x + static_cast<size_t>(row) * hidden;
  float* row_y = y + static_cast<size_t>(row) * hidden;
  const int tid = threadIdx.x;
  float local_max = -FLT_MAX;
  for (int i = tid; i < hidden; i += BLOCK) {
    local_max = fmaxf(local_max, row_x[i]);
  }
  const float row_max = block_reduce_max<BLOCK>(local_max, red);
  float local_sum = 0.0f;
  for (int i = tid; i < hidden; i += BLOCK) {
    local_sum += expf(row_x[i] - row_max);
  }
  const float sum = block_reduce_sum<BLOCK>(local_sum, red + BLOCK / 32);
  const float inv = 1.0f / sum;
  for (int i = tid; i < hidden; i += BLOCK) {
    row_y[i] = expf(row_x[i] - row_max) * inv;
  }
}

template <int BLOCK>
__global__ void softmax_optimized_kernel(const float* __restrict__ x, float* __restrict__ y,
                                         int rows, int hidden) {
  extern __shared__ float4 s4[];
  __shared__ float red[32];
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int vec_n = hidden >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * hidden);
  float local_max = -FLT_MAX;
  for (int i = tid; i < vec_n; i += BLOCK) {
    const float4 v = x4[i];
    s4[i] = v;
    local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
  }
  const float row_max = block_reduce_max<BLOCK>(local_max, red);
  float local_sum = 0.0f;
  for (int i = tid; i < vec_n; i += BLOCK) {
    float4 v = s4[i];
    v.x = __expf(v.x - row_max);
    v.y = __expf(v.y - row_max);
    v.z = __expf(v.z - row_max);
    v.w = __expf(v.w - row_max);
    s4[i] = v;
    local_sum += v.x + v.y + v.z + v.w;
  }
  const float sum = block_reduce_sum<BLOCK>(local_sum, red + BLOCK / 32);
  const float inv = 1.0f / sum;
  float4* y4 = reinterpret_cast<float4*>(y + static_cast<size_t>(row) * hidden);
  for (int i = tid; i < vec_n; i += BLOCK) {
    const float4 v = s4[i];
    float4 out;
    out.x = v.x * inv;
    out.y = v.y * inv;
    out.z = v.z * inv;
    out.w = v.w * inv;
    y4[i] = out;
  }
}

void check_optimized_shape(int hidden) {
  if (hidden <= 0 || hidden % 4 != 0 || hidden > 8192) {
    throw std::runtime_error("optimized kernels require hidden % 4 == 0 and hidden <= 8192");
  }
}

}  // namespace

void launch_layernorm_naive(const float* x, const float* gamma, const float* beta, float* y,
                            int rows, int hidden, cudaStream_t stream) {
  layernorm_naive_kernel<kBlock><<<rows, kBlock, 0, stream>>>(x, gamma, beta, y, rows, hidden);
}

void launch_layernorm_optimized(const float* x, const float* gamma, const float* beta, float* y,
                                int rows, int hidden, cudaStream_t stream) {
  check_optimized_shape(hidden);
  const size_t smem = static_cast<size_t>(hidden) * sizeof(float);
  layernorm_optimized_kernel<kBlock><<<rows, kBlock, smem, stream>>>(x, gamma, beta, y, rows, hidden);
}

void launch_softmax_naive(const float* x, float* y, int rows, int hidden, cudaStream_t stream) {
  softmax_naive_kernel<kBlock><<<rows, kBlock, 0, stream>>>(x, y, rows, hidden);
}

void launch_softmax_optimized(const float* x, float* y, int rows, int hidden, cudaStream_t stream) {
  check_optimized_shape(hidden);
  const size_t smem = static_cast<size_t>(hidden) * sizeof(float);
  softmax_optimized_kernel<kBlock><<<rows, kBlock, smem, stream>>>(x, y, rows, hidden);
}
