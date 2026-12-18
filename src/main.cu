#include "kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void cuda_check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

struct Options {
  int rows = 4096;
  int hidden = 4096;
  int iters = 50;
  int warmup = 10;
};

Options parse_args(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
      return argv[++i];
    };
    if (arg == "--rows") o.rows = std::stoi(next());
    else if (arg == "--hidden") o.hidden = std::stoi(next());
    else if (arg == "--iters") o.iters = std::stoi(next());
    else if (arg == "--warmup") o.warmup = std::stoi(next());
    else throw std::runtime_error("unknown argument: " + arg);
  }
  if (o.rows <= 0 || o.hidden <= 0 || o.iters <= 0 || o.warmup < 0) {
    throw std::runtime_error("rows/hidden/iters must be > 0, warmup >= 0");
  }
  if (o.hidden % 4 != 0 || o.hidden > 8192) {
    throw std::runtime_error("hidden must be divisible by 4 and <= 8192");
  }
  return o;
}

std::vector<float> random_host(size_t n, unsigned seed, float scale = 1.0f, float offset = 0.0f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng) + offset;
  return v;
}

template <typename Launch>
float benchmark(Launch launch, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) launch();
  cuda_check(cudaDeviceSynchronize(), "warmup sync");
  cudaEvent_t start, stop;
  cuda_check(cudaEventCreate(&start), "event create");
  cuda_check(cudaEventCreate(&stop), "event create");
  cuda_check(cudaEventRecord(start), "event record");
  for (int i = 0; i < iters; ++i) launch();
  cuda_check(cudaEventRecord(stop), "event record");
  cuda_check(cudaEventSynchronize(stop), "event sync");
  float ms = 0.0f;
  cuda_check(cudaEventElapsedTime(&ms, start, stop), "event elapsed");
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return ms / static_cast<float>(iters);
}

void verify_layernorm(int hidden, bool shifted) {
  const int rows = 8;
  const size_t n = static_cast<size_t>(rows) * hidden;
  auto x = random_host(n, 11, 1.0f, 0.2f);
  if (shifted) {
    for (auto& v : x) v += 10000.0f;
    std::fill_n(x.begin(), hidden, 10000.0f);
  }
  auto gamma = random_host(hidden, 12, 0.1f, 1.0f);
  auto beta = random_host(hidden, 13, 0.1f, 0.0f);
  float *dx = nullptr, *dg = nullptr, *db = nullptr, *dy = nullptr;
  cuda_check(cudaMalloc(&dx, n * sizeof(float)), "malloc x");
  cuda_check(cudaMalloc(&dg, hidden * sizeof(float)), "malloc g");
  cuda_check(cudaMalloc(&db, hidden * sizeof(float)), "malloc b");
  cuda_check(cudaMalloc(&dy, n * sizeof(float)), "malloc y");
  cuda_check(cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy x");
  cuda_check(cudaMemcpy(dg, gamma.data(), hidden * sizeof(float), cudaMemcpyHostToDevice), "copy g");
  cuda_check(cudaMemcpy(db, beta.data(), hidden * sizeof(float), cudaMemcpyHostToDevice), "copy b");
  launch_layernorm_naive(dx, dg, db, dy, rows, hidden);
  std::vector<float> baseline(n);
  cuda_check(cudaMemcpy(baseline.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost), "copy baseline");
  launch_layernorm_optimized(dx, dg, db, dy, rows, hidden);
  cuda_check(cudaDeviceSynchronize(), "verify layernorm");
  std::vector<float> out(n);
  cuda_check(cudaMemcpy(out.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost), "copy out");
  double max_abs = 0.0, baseline_abs = 0.0;
  for (int r = 0; r < rows; ++r) {
    const float* rx = x.data() + static_cast<size_t>(r) * hidden;
    double mean = 0.0;
    for (int i = 0; i < hidden; ++i) mean += rx[i];
    mean /= hidden;
    double var = 0.0;
    for (int i = 0; i < hidden; ++i) {
      const double d = rx[i] - mean;
      var += d * d;
    }
    var /= hidden;
    const double inv = 1.0 / std::sqrt(var + 1e-5);
    for (int i = 0; i < hidden; ++i) {
      const double ref = (rx[i] - mean) * inv * gamma[i] + beta[i];
      const auto idx = static_cast<size_t>(r) * hidden + i;
      if (!std::isfinite(out[idx]) || !std::isfinite(baseline[idx]))
        throw std::runtime_error("non-finite LayerNorm result");
      max_abs = std::max(max_abs, std::abs(ref - out[idx]));
      baseline_abs = std::max(baseline_abs, std::abs(ref - baseline[idx]));
    }
  }
  cudaFree(dx); cudaFree(dg); cudaFree(db); cudaFree(dy);
  std::cout << "verify layernorm shifted=" << shifted << " baseline_abs=" << baseline_abs
            << " opt_abs=" << max_abs << '\n';
  if (max_abs > 1e-4 || (!shifted && baseline_abs > 1e-4))
    throw std::runtime_error("layernorm verification failed");
}

void verify_softmax(int hidden) {
  const int rows = 8;
  const size_t n = static_cast<size_t>(rows) * hidden;
  auto x = random_host(n, 21, 4.0f, 0.0f);
  std::fill_n(x.begin(), hidden, 1000.f);
  x[hidden] = 1000.f;
  float *dx = nullptr, *dy = nullptr;
  cuda_check(cudaMalloc(&dx, n * sizeof(float)), "malloc x");
  cuda_check(cudaMalloc(&dy, n * sizeof(float)), "malloc y");
  cuda_check(cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy x");
  launch_softmax_optimized(dx, dy, rows, hidden);
  cuda_check(cudaDeviceSynchronize(), "verify softmax");
  std::vector<float> out(n);
  cuda_check(cudaMemcpy(out.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost), "copy out");
  double max_abs = 0.0;
  for (int r = 0; r < rows; ++r) {
    const float* rx = x.data() + static_cast<size_t>(r) * hidden;
    double mx = *std::max_element(rx, rx + hidden);
    double sum = 0.0;
    for (int i = 0; i < hidden; ++i) sum += std::exp(rx[i] - mx);
    for (int i = 0; i < hidden; ++i) {
      const double ref = std::exp(rx[i] - mx) / sum;
      if (!std::isfinite(out[static_cast<size_t>(r)*hidden+i]))
        throw std::runtime_error("non-finite Softmax result");
      max_abs = std::max(max_abs, std::abs(ref - out[static_cast<size_t>(r) * hidden + i]));
    }
  }
  cudaFree(dx); cudaFree(dy);
  std::cout << "verify softmax max_abs_diff=" << max_abs << " (tolerance 1e-4)\n";
  if (max_abs > 1e-4) throw std::runtime_error("softmax verification failed");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options o = parse_args(argc, argv);
    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, 0), "device props");
    std::cout << "GPU: " << prop.name << " SM " << prop.major << "." << prop.minor
              << " rows=" << o.rows << " hidden=" << o.hidden
              << " warmup=" << o.warmup << " iters=" << o.iters << "\n";

    verify_layernorm(o.hidden, false);
    verify_layernorm(o.hidden, true);
    verify_softmax(o.hidden);

    const size_t n = static_cast<size_t>(o.rows) * o.hidden;
    auto x = random_host(n, 31, 1.0f, 0.0f);
    auto gamma = random_host(o.hidden, 32, 0.1f, 1.0f);
    auto beta = random_host(o.hidden, 33, 0.1f, 0.0f);
    float *dx = nullptr, *dg = nullptr, *db = nullptr, *dy = nullptr;
    cuda_check(cudaMalloc(&dx, n * sizeof(float)), "malloc x");
    cuda_check(cudaMalloc(&dg, o.hidden * sizeof(float)), "malloc g");
    cuda_check(cudaMalloc(&db, o.hidden * sizeof(float)), "malloc b");
    cuda_check(cudaMalloc(&dy, n * sizeof(float)), "malloc y");
    cuda_check(cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy x");
    cuda_check(cudaMemcpy(dg, gamma.data(), o.hidden * sizeof(float), cudaMemcpyHostToDevice), "copy g");
    cuda_check(cudaMemcpy(db, beta.data(), o.hidden * sizeof(float), cudaMemcpyHostToDevice), "copy b");

    const double bytes_rw = 2.0 * static_cast<double>(n) * sizeof(float);  // in + out
    const double naive_ln = benchmark([&] { launch_layernorm_naive(dx, dg, db, dy, o.rows, o.hidden); }, o.warmup, o.iters);
    const double opt_ln = benchmark([&] { launch_layernorm_optimized(dx, dg, db, dy, o.rows, o.hidden); }, o.warmup, o.iters);
    std::printf("layernorm: naive_ms=%.4f opt_ms=%.4f speedup=%.2fx opt_effective_gbps=%.1f\n",
                naive_ln, opt_ln, naive_ln / opt_ln, bytes_rw / (opt_ln * 1e6));

    const double naive_sm = benchmark([&] { launch_softmax_naive(dx, dy, o.rows, o.hidden); }, o.warmup, o.iters);
    const double opt_sm = benchmark([&] { launch_softmax_optimized(dx, dy, o.rows, o.hidden); }, o.warmup, o.iters);
    std::printf("softmax:   naive_ms=%.4f opt_ms=%.4f speedup=%.2fx opt_effective_gbps=%.1f\n",
                naive_sm, opt_sm, naive_sm / opt_sm, bytes_rw / (opt_sm * 1e6));

    cudaFree(dx); cudaFree(dg); cudaFree(db); cudaFree(dy);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "fatal: " << e.what() << "\n";
    return 1;
  }
}
