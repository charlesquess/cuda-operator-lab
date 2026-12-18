# CUDA row-wise operators

Two FP32 forward kernels: LayerNorm and Softmax. Each block handles one row
with 256 threads. The reference variants use scalar strided loads. The vectorized
variants cache the row in shared memory and use `float4` loads/stores plus warp
shuffle reductions.

LayerNorm computes variance after subtracting the first element in the row.
This reduces cancellation in `E[x²] - E[x]²` when values share a large offset.
If the first element is an outlier, this shift may still leave a large mean.
The deliberately simple reference still uses that expression; a large-offset
check shows why the distinction matters.

## Build and run

Tested with WSL2 Ubuntu 22.04, GCC 11.4, CUDA 12.8 and an RTX 3090 (SM 8.6).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
cmake --build build -j
./build/cuda_operator_lab --rows 4096 --hidden 4096 --warmup 100 --iters 1000
```

The optimized path requires `hidden` divisible by 4 and no greater than 8192.
The upper bound keeps its dynamic shared memory allocation at or below 32 KiB.

## RTX 3090 measurements

One 1000-iteration run, 100 warmups, 4096 rows × 4096 columns, FP32. Times
below include kernel launches; effective bandwidth counts one input and one
output tensor and excludes LayerNorm's `gamma` and `beta` reads.

```text
layernorm: naive_ms=0.2568 opt_ms=0.1750 speedup=1.47x opt_effective_gbps=766.8
softmax:   naive_ms=0.2764 opt_ms=0.1708 speedup=1.62x opt_effective_gbps=785.7
```

In five shorter runs (`--warmup 20 --iters 100`), LayerNorm speedups were
1.38, 1.47, 1.33, 1.44 and **0.81**. A single run can reverse the conclusion.
The baseline runs first and clocks were not pinned. `scripts/bench_torch.py`
uses separate inputs and a different iteration count; the ratios above are
against the scalar CUDA kernels only.

The CPU reference checks both ordinary random rows and rows offset by 10,000.
For the offset case, the naive LayerNorm had max absolute error 347.9, while
the shifted implementation had error below 3e-7. Softmax tests include a row
with logits at 1000 to check max-subtraction stability.

## Scope

These are single-row forward kernels, not a production operator library. There
is no half precision, backward pass, odd-width fallback, dynamic dispatch or
framework registration. The shared-memory implementation trades another
global read for a row-sized shared-memory allocation; the best path depends on
shape and device.
