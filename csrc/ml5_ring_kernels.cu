// SPDX-License-Identifier: Apache-2.0
// Adapted from MiaAI-Lab/NemoChonk-Engine gdp_kernels.cu and rdma_collectives.cu.
// ML5 8-slot GDP conv ring and 8*T-byte inline RDMA argmax on Sparknet ABI.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#if !defined(__launch_bounds__) && !defined(__NVCC__)
#define __launch_bounds__(...)
#endif

namespace {

using BF16 = __nv_bfloat16;

constexpr int kSlots = 8;
constexpr int kMaxDrafts = 6;
static_assert(kSlots >= kMaxDrafts + 1);

#ifdef ML5_CPU_SHIM
constexpr int kThreads = 64;
#else
constexpr int kThreads = 256;
#endif

// The anchor is always committed. Keep the prior slot intact until verification.
__global__ void __launch_bounds__(kThreads) ring_step(BF16* states, const int* heads, const BF16* x, int lanes, int rows, int channels) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= lanes * channels) return;
  const int lane = i / channels, c = i % channels;
  const int head = heads[lane];
  BF16* base = states + (int64_t(lane) * kSlots * channels + c) * 3;
  BF16 s1 = base[head * channels * 3 + 1], s2 = base[head * channels * 3 + 2];
  for (int t = 0; t < rows; ++t) {
    const BF16 v = x[(lane * rows + t) * channels + c];
    BF16* dst = base + ((head + t + 1) & (kSlots - 1)) * channels * 3;
    dst[0] = s1; dst[1] = s2; dst[2] = v;
    s1 = s2;
    s2 = v;
  }
}

__global__ void __launch_bounds__(kThreads) ring_rollback(int* heads, const int* accepted, int lanes) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  if (i < lanes) heads[i] = (heads[i] + 1 + accepted[i]) & (kSlots - 1);
}

struct Pair { float value; int index; };
static_assert(sizeof(Pair) == 8);

__device__ __forceinline__ Pair better(Pair a, Pair b) {
  // torch.argmax selects the first NaN if present, including across shards.
  const bool an = a.value != a.value, bn = b.value != b.value;
  if (an != bn) return an ? a : b;
  return b.value > a.value || ((an || b.value == a.value) && b.index < a.index) ? b : a;
}

__device__ __forceinline__ Pair warp_max(Pair best) {
#pragma unroll
  for (int i = 16; i; i >>= 1) {
    const float v = __shfl_xor_sync(0xffffffffu, best.value, i);
    const int id = static_cast<int>(__float_as_uint(__shfl_xor_sync(0xffffffffu, __uint_as_float(best.index), i)));
    best = better(best, {v, id});
  }
  return best;
}

__device__ __forceinline__ uint4 stream_load_v4(const uint4* ptr) {
#ifdef ML5_CPU_SHIM
  return *ptr;
#else
  uint4 v;
  asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
  return v;
#endif
}

template <typename T>
__global__ void __launch_bounds__(kThreads) local_max(const T* logits, uint64_t* packets, int rows, int cols, int start) {
  __shared__ Pair partial[kThreads / 32];
  const int t = threadIdx.x, row = blockIdx.x;
  const Pair empty = {-__uint_as_float(0x7f800000), 0x7fffffff};
  Pair best = empty;
  const T* row_ptr = logits + int64_t(row) * cols;
  constexpr int kVec = 16 / static_cast<int>(sizeof(T));
  int tail_start = 0;
  if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u && cols >= kVec) {
    const int vec_cols = cols / kVec;
    const uint4* vptr = reinterpret_cast<const uint4*>(row_ptr);
    for (int vi = t; vi < vec_cols; vi += kThreads) {
      const uint4 pack = stream_load_v4(vptr + vi);
      const uint32_t w[4] = {pack.x, pack.y, pack.z, pack.w};
      const int base = start + vi * kVec;
      if constexpr (sizeof(T) == 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          best = better(best, {__uint_as_float(w[j] << 16), base + 2 * j});
          best = better(best, {__uint_as_float(w[j] & 0xffff0000u), base + 2 * j + 1});
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          best = better(best, {__uint_as_float(w[j]), base + j});
      }
    }
    tail_start = vec_cols * kVec;
  }
  for (int i = tail_start + t; i < cols; i += kThreads) {
    const T x = row_ptr[i];
    float v;
    if constexpr (sizeof(T) == 2) v = __bfloat162float(x);
    else v = x;
    best = better(best, {v, start + i});
  }
  best = warp_max(best);
  if (!(t % 32)) partial[t / 32] = best;
  __syncthreads();
#ifndef ML5_CPU_SHIM
  if (t >= 32) return;
#endif
  best = warp_max(t < kThreads / 32 ? partial[t] : empty);
  if (!t) {
    packets[row] = (uint64_t(best.index) << 32) | __float_as_uint(best.value);
    if ((rows & 1) && row + 1 == rows) packets[rows] = 0;
  }
}

__global__ void __launch_bounds__(32) reduce_max(const uint64_t* packets, int64_t* tokens, int rows, int world) {
  const int t = threadIdx.x;
  if (t >= rows) return;
  Pair best = {-__uint_as_float(0x7f800000), 0x7fffffff};
  for (int rank = 0; rank < world; ++rank) {
    const uint64_t word = packets[rank * (rows + (rows & 1)) + t];
    best = better(best, {__uint_as_float(uint32_t(word)), int(word >> 32)});
  }
  tokens[t] = best.index;
}

cudaLaunchConfig_t launch(void* stream, int blocks, int threads) {
  cudaLaunchConfig_t cfg = {};
  cfg.stream = static_cast<cudaStream_t>(stream);
  cfg.gridDim = dim3(blocks);
  cfg.blockDim = dim3(threads);
  return cfg;
}
}  // namespace

extern "C" {
int ml5_ring_abi() { return (20 << 16) | sizeof(Pair); }
int ml5_ring_cpu_shim() {
#ifdef ML5_CPU_SHIM
  return 1;
#else
  return 0;
#endif
}

int ml5_gdp_conv_ring_step(void* stream, BF16* states, const int* heads, const BF16* x,
                           int lanes, int rows, int channels) {
  if (lanes < 1 || rows < 1 || rows > 1 + kMaxDrafts || channels < 1) return cudaErrorInvalidValue;
  auto cfg = launch(stream, (lanes * channels + kThreads - 1) / kThreads, kThreads);
  return cudaLaunchKernelEx(&cfg, ring_step, states, heads, x, lanes, rows, channels);
}

int ml5_gdp_conv_ring_rollback(void* stream, int* heads, const int* accepted, int lanes) {
  if (lanes < 1) return cudaErrorInvalidValue;
  auto cfg = launch(stream, (lanes + kThreads - 1) / kThreads, kThreads);
  return cudaLaunchKernelEx(&cfg, ring_rollback, heads, accepted, lanes);
}

int ml5_local_argmax_pack(void* stream, const void* logits, uint64_t* packets,
                          int rows, int cols, int start, int bytes) {
  if (rows < 1 || rows > 32 || cols < 1 || start < 0 || start > 0x7fffffff - cols)
    return cudaErrorInvalidValue;
  auto cfg = launch(stream, rows, kThreads);
  if (bytes == 2) return cudaLaunchKernelEx(&cfg, local_max<BF16>, static_cast<const BF16*>(logits), packets, rows, cols, start);
  if (bytes == 4) return cudaLaunchKernelEx(&cfg, local_max<float>, static_cast<const float*>(logits), packets, rows, cols, start);
  return cudaErrorInvalidValue;
}

int ml5_reduce_argmax_packets(void* stream, const uint64_t* packets, int64_t* tokens, int rows, int world) {
  if (rows < 1 || rows > 32 || world < 1 || world > 4) return cudaErrorInvalidValue;
  auto cfg = launch(stream, 1, 32);
  return cudaLaunchKernelEx(&cfg, reduce_max, packets, tokens, rows, world);
}
}
