# CUDA Operator Lab: Fused LayerNorm & Softmax

CUDA C++ benchmarks for forward kernels for **fused LayerNorm** and **Softmax**, with a naive baseline, correctness check against CPU, and CUDA-event benchmarks on an RTX 3090.

> Personal demo / learning project. It is not a production operator library; no Tensor Cores/FP16/quantization/cutlass integration yet.

## Kernels

- `layernorm_naive_kernel`: one block per row; scalar strided loops; block reduction for sum and sum-of-squares; normalizes in a second global pass.
- `layernorm_optimized_kernel`:
  - one block (256 threads) per row;
  - vectorized `float4` global loads/stores (hidden divisible by 4);
  - caches the row in dynamic shared memory (up to 8192 floats / 32 KB) to avoid re-reading global memory;
  - fused mean/var + normalize + affine (`gamma`/`beta`);
  - warp shuffle + shared-memory block reduction (`__shfl_down_sync`).
- `softmax_naive_kernel`: scalar strided max/sum/exp passes.
- `softmax_optimized_kernel`: shared-memory row cache, `float4` loads/stores, fused max reduction + exp/sum reduction, `__expf`.

## Build & run

Tested in WSL2 Ubuntu 22.04, GCC 11.4, CUDA Toolkit 12.8 (`nvcc`), NVIDIA GeForce RTX 3090 (SM 8.6).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
cmake --build build -j
./build/cuda_operator_lab --rows 4096 --hidden 4096 --iters 50 --warmup 10
```

Correctness is checked against a CPU reference on 8 rows (`max_abs_diff` must be < 1e-4).

## Measured results (RTX 3090, 4096 × 4096 float32)

```text
GPU: NVIDIA GeForce RTX 3090 SM 8.6 rows=4096 hidden=4096 warmup=10 iters=50
verify layernorm max_abs_diff=2.3852e-07 (tolerance 1e-4)
verify softmax max_abs_diff=2.64153e-10 (tolerance 1e-4)
layernorm: naive_ms=0.2224 opt_ms=0.1599 speedup=1.39x opt_effective_gbps=839.3
softmax:   naive_ms=0.2827 opt_ms=0.1798 speedup=1.57x opt_effective_gbps=746.7
```

PyTorch baseline measured with `scripts/bench_torch.py` (CUDA events, same shape/warmup/iters):

```text
torch layernorm_ms=0.2585 effective_gbps=519.3
torch softmax_ms=0.1706 effective_gbps=786.7
```

So optimized LayerNorm is faster than PyTorch for this shape (~1.62×); optimized Softmax is ~1.57× faster than the naive CUDA kernel but slightly slower than PyTorch's built-in softmax (~0.18 vs ~0.17 ms), which is a useful honest comparison.

## Design trade-offs

- Global memory vs shared memory: why cache the row for LayerNorm/Softmax, and shared-memory size limits (8192 floats = 32 KB).
- Vectorized `float4` loads/stores require alignment and hidden % 4 == 0; fallback/generic path would be needed for odd hidden sizes.
- Block reduction: warp shuffle for intra-warp, shared memory for inter-warp; `__syncthreads()` placement; why all threads must participate.
- Softmax numerical stability: subtract row max before `expf`.
- LayerNorm variance via `E[x²] - E[x]²` for speed; production would consider two-pass/Welford for extreme values and use FP16/BF16/Tensor Cores.
- Limitations: no streams/overlap, no half precision, no dynamic shape dispatch, no custom backward, no CUTLASS/TensorRT/ONNX integration; Softmax is slower than PyTorch for this shape, left as an optimization target.
