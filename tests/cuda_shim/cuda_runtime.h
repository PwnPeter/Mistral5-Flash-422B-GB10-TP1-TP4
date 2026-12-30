// The slice of CUDA that csrc/*.cu use, on a CPU: every CUDA thread of a block is an OS thread,
// blocks run one after the other, and a launch returns when the kernel is done. Launches from
// several threads wait for each other.
#pragma once
#include <atomic>
#include <barrier>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#define __global__ static
#define __host__
#define __device__ static
#define __forceinline__ inline
#define __shared__ static

struct uint2 { unsigned x, y; };
struct uint4 { uint32_t x, y, z, w; };
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };

namespace shim {
struct Index { unsigned x = 0; };
inline thread_local Index block, thread;
inline unsigned width = 1;
inline std::mutex launches;
inline std::barrier<>* gate = nullptr;
inline float lanes[1024];
inline std::vector<std::unique_ptr<std::barrier<>>> warps;
inline bool votes[1024];
inline uint32_t operands[1024][6];
}  // namespace shim
#define blockIdx shim::block
#define threadIdx shim::thread
inline dim3 gridDim;

inline void __syncthreads() { shim::gate->arrive_and_wait(); }
inline float __shfl_xor_sync(uint32_t, float v, int distance) {
  shim::lanes[threadIdx.x] = v;
  __syncthreads();
  const float other = shim::lanes[threadIdx.x ^ distance];
  __syncthreads();
  return other;
}
// These two are within a warp, and other warps may be anywhere else.
inline void warp_sync() { shim::warps[threadIdx.x / 32]->arrive_and_wait(); }
inline uint32_t __ballot_sync(uint32_t, bool vote) {
  shim::votes[threadIdx.x] = vote;
  warp_sync();
  uint32_t mask = 0;
  for (unsigned i = 0; i < 32; ++i) mask |= static_cast<uint32_t>(shim::votes[threadIdx.x / 32 * 32 + i]) << i;
  warp_sync();
  return mask;
}
inline int __popc(uint32_t x) { return std::popcount(x); }
inline uint32_t atomicAdd(uint32_t* p, uint32_t v) { return std::atomic_ref(*p).fetch_add(v); }
inline uint32_t atomicOr(uint32_t* p, uint32_t v) { return std::atomic_ref(*p).fetch_or(v); }
inline uint32_t atomicMax(uint32_t* p, uint32_t v) {
  uint32_t old = std::atomic_ref(*p).load();
  while (old < v && !std::atomic_ref(*p).compare_exchange_weak(old, v)) {
  }
  return old;
}
inline int __clz(uint32_t x) { return std::countl_zero(x); }
inline void __threadfence() { std::atomic_thread_fence(std::memory_order_seq_cst); }
inline void __threadfence_system() { __threadfence(); }
inline void cudaGridDependencySynchronize() {}
inline void cudaTriggerProgrammaticLaunchCompletion() {}
inline float __uint_as_float(uint32_t u) { return std::bit_cast<float>(u); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
// mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32: which element of the operands each lane holds is as in the PTX manual.
inline void tensor_core(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
  const unsigned warp = threadIdx.x / 32 * 32, lane = threadIdx.x % 32;
  const uint32_t mine[6] = {a[0], a[1], a[2], a[3], b0, b1};
  for (int i = 0; i < 6; ++i) shim::operands[threadIdx.x][i] = mine[i];
  warp_sync();
  auto bf16 = [](uint32_t pair, unsigned high) { return double(__uint_as_float(high ? pair & 0xffff0000u : pair << 16)); };
  for (unsigned i = 0; i < 4; ++i) {
    const unsigned m = lane / 4 + 8 * (i / 2), n = lane % 4 * 2 + i % 2;
    double sum = c[i];
    for (unsigned k = 0; k < 16; ++k) {
      const uint32_t* row = shim::operands[warp + m % 8 * 4 + k % 8 / 2];
      const uint32_t* column = shim::operands[warp + n * 4 + k % 8 / 2];
      sum += bf16(row[m / 8 + k / 8 * 2], k % 2) * bf16(column[4 + k / 8], k % 2);
    }
    c[i] = float(sum);
  }
  warp_sync();
}

typedef int cudaError_t;
constexpr int cudaSuccess = 0, cudaErrorInvalidValue = 1;
inline const char* cudaGetErrorString(cudaError_t e) { return e ? "invalid argument" : "no error"; }
typedef struct CUstream_st* cudaStream_t;
constexpr int cudaLaunchAttributeProgrammaticStreamSerialization = 6;
struct cudaLaunchAttribute { int id; struct { int programmaticStreamSerializationAllowed; } val; };
struct cudaLaunchConfig_t {
  dim3 gridDim, blockDim;
  size_t dynamicSmemBytes;
  cudaStream_t stream;
  cudaLaunchAttribute* attrs;
  unsigned numAttrs;
};
template <typename... Params, typename... Args>
cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* config, void (*kernel)(Params...), Args&&... args) {
  const std::lock_guard<std::mutex> alone(shim::launches);
  const unsigned width = config->blockDim.x;
  std::barrier<> gate(width);
  shim::gate = &gate;
  shim::warps.clear();
  for (unsigned t = 0; t < width; t += 32) shim::warps.push_back(std::make_unique<std::barrier<>>(width - t < 32 ? width - t : 32));
  gridDim = config->gridDim;
  std::vector<std::thread> threads;
  for (unsigned t = 0; t < width; ++t) {
    threads.emplace_back([&, t] {
      threadIdx.x = t;
      for (unsigned b = 0; b < config->gridDim.x; ++b) {
        blockIdx.x = b;
        kernel(args...);
        gate.arrive_and_wait();
      }
    });
  }
  for (auto& thread : threads) thread.join();
  return cudaSuccess;
}

// Stand-ins for the kernels' PTX helpers. The host thread is a real one, so waiting is too.
inline uint32_t load_pinned(const uint32_t* p) { return std::atomic_ref(*const_cast<uint32_t*>(p)).load(); }
inline uint4 load_pinned_16(const char* p) { return *reinterpret_cast<const uint4*>(p); }
inline void store_pinned(uint32_t* p, uint32_t v) { std::atomic_ref(*p).store(v); }
inline void wait_for(const uint32_t* p, uint32_t expected) {
  while (load_pinned(p) != expected) std::this_thread::yield();
}

// Prefetch requests are recorded, and the clock only
// advances when it is read, so a test sees the requests and the pacing between them.
struct PrefetchRequest { const char* ptr; int bytes; unsigned long long time_ns; };
extern "C" { inline PrefetchRequest shim_requests[4096]; inline int shim_num_requests = 0; }
inline unsigned long long shim_clock_ns = 0;
inline unsigned long long evict_last_policy() { return 1; }
inline unsigned long long globaltimer_ns() { return shim_clock_ns += 10; }
inline void bulk_prefetch_l2(const char* p, int bytes, unsigned long long) {
  shim_requests[shim_num_requests++] = {p, bytes, shim_clock_ns};
}
extern "C" int shim_take_requests(PrefetchRequest* out) {
  const int n = shim_num_requests;
  for (int i = 0; i < n; ++i) out[i] = shim_requests[i];
  shim_num_requests = 0;
  return n;
}

inline unsigned __float_as_uint(float x) { return std::bit_cast<unsigned>(x); }
