// SPDX-License-Identifier: Apache-2.0
//
// CUDA kernels for Mistral 5 Flash decode steps on the DGX Spark GPU (SM121):
//
//   ml5_l2_prefetch               paced bulk L2 prefetch of the weights read next, launched on
//                                 a side stream while an all-reduce leaves the memory bus idle.
//   ml5_wide_write_read_rms_norm  the ML5 wide-residual write + one or two reads + RMSNorm.
//
// Plain C entry points, called through ctypes (ml5_spark/sm121.py). They return a cudaError_t.
// tests/cuda_shim/ runs this same file on a CPU.
//
// The prefetch instruction, cache policy and pacing are those measured on GB10 by
// christopherowen/spark-ds41f (l2_prefetch_kernel.py, Apache-2.0). One 256-thread block per
// row with 128-bit accesses is the shape ericlewis/spark-nemochonk (Apache-2.0) measured at
// 4.9x the Triton kernel; the kernel body is new (see the note on the dependency wait).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include "wide_roce.cuh"

namespace {

constexpr int kStreams = 3;     // ML5 residual streams
constexpr int kThreads = 256;   // one block of 8 warps per token row
constexpr int kLanes = 8;       // BF16 values per 128-bit pack
constexpr int kMaxChunks = 3;   // packs per thread: hidden_size <= 256 * 8 * 3
constexpr int kSpans = 4;       // weight ranges per prefetch window
constexpr int kChunkBytes = 65536;
constexpr int kBurstChunks = 2;

}  // namespace

// Mirrored by ctypes.Structure in ml5_spark/sm121.py; ml5_abi() catches a mismatch.
struct Ml5PrefetchArgs {
  const char* ptr[kSpans];
  long long bytes[kSpans];
  int pace_ns;
};

struct Ml5WideArgs {
  const uint4* streams;         // [rows, 3 H]
  const uint4* update;          // [rows, H], null for a read without a write
  const uint4* extra_update;    // [rows, H] or null
  uint4* new_streams;           // [rows, 3 H], contiguous; written when update is set
  const float* write_logit;     // [3]
  const float* retention_logit; // [3]
  const float* read_logit[2];   // [3] each; the second read is optional
  const uint4* weight[2];       // [H]
  uint4* out[2];                // [rows, H]; out[1] is null for a single read
  long long streams_stride, update_stride, extra_stride, out_stride[2];  // packs per row
  float eps[2];
  float max_forget;
  int packs;                    // H / 8
  unsigned long long* q[2];
  unsigned char* scales[2];
  Ml5Roce roce;
};

namespace {

__device__ __forceinline__ void unpack(const uint4 p, float (&x)[kLanes]) {
  const uint32_t w[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[2 * i] = __uint_as_float(w[i] << 16);
    x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}

// Both round to nearest even, like torch and Triton.
__device__ __forceinline__ float round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ uint4 pack(const float (&x)[kLanes]) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(x[2 * i], x[2 * i + 1]);
    w[i] = *reinterpret_cast<const uint32_t*>(&pair);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

// Native SM121a BF16x2 RNE addition: bit-identical to widen-add-round (zero double rounding
// because BF16 has 8 significand bits vs FP32's 24) in 4 instructions instead of 20.
__device__ __forceinline__ uint32_t bf16x2_add(uint32_t a, uint32_t b) {
#ifdef ML5_CPU_SHIM
  const float lo = __uint_as_float(a << 16) + __uint_as_float(b << 16);
  const float hi = __uint_as_float(a & 0xffff0000u) + __uint_as_float(b & 0xffff0000u);
  const __nv_bfloat162 pair = __floats2bfloat162_rn(lo, hi);
  uint32_t out;
  __builtin_memcpy(&out, &pair, sizeof(out));
  return out;
#else
  uint32_t out;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
  return out;
#endif
}

__device__ __forceinline__ uint4 local_sum(uint4 a, uint4 b) {
  return make_uint4(bf16x2_add(a.x, b.x), bf16x2_add(a.y, b.y),
                    bf16x2_add(a.z, b.z), bf16x2_add(a.w, b.w));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int step = 16; step > 0; step >>= 1) v += __shfl_xor_sync(0xffffffffu, v, step);
  return v;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ void prefetch_l1(const void* addr) {
#ifndef ML5_CPU_SHIM
  asm volatile("prefetch.global.L1 [%0];" :: "l"(addr));
#else
  (void)addr;
#endif
}

__device__ __forceinline__ void prefetch_l2(const void* addr) {
#ifndef ML5_CPU_SHIM
  asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
#else
  (void)addr;
#endif
}

// READS and WRITE are compile-time so that every loop unrolls and the arrays stay in registers.
template <int READS, bool WRITE, int WORLD = 0>
__global__ void wide_write_read_rms_norm(const Ml5WideArgs a) {
  constexpr bool FUSED = WORLD != 0;
  const long long row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  __shared__ float s_write[kStreams], s_keep[kStreams], s_read[READS][kStreams];
  __shared__ float s_sum[READS][kThreads / 32], s_scale[READS];

  // Post before computing the invariant coefficients so the proxy can progress in parallel.
  unsigned seq = 0;
  if (FUSED) {
    cudaGridDependencySynchronize();
    seq = stage_update(a.roce, a.update, a.packs);
  }
  // Rounded-up CTAs participate in the epoch and clear padding, but
  // never consume logits or norm weights.
  const bool live = !FUSED || row < a.roce.rows;
  if (live && tid < kStreams) {
#pragma unroll
    for (int r = 0; r < READS; ++r) s_read[r][tid] = round_bf16(sigmoid(a.read_logit[r][tid]));
    if (WRITE) {
      s_write[tid] = 2.0f * sigmoid(a.write_logit[tid]);
      s_keep[tid] = fmaf(sigmoid(-a.retention_logit[tid]), -a.max_forget, 1.0f);
    }
  }
  uint4 weight[READS][kMaxChunks];
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    const int p = tid + c * kThreads;
#pragma unroll
    for (int r = 0; r < READS; ++r) weight[r][c] = live && p < a.packs ? a.weight[r][p] : make_uint4(0, 0, 0, 0);
  }
  if (FUSED) {
    // Each aligned word covers four scales of one swizzled row. Skip live rows across all CTAs.
    for (int r = 0; r < READS; ++r)
      if (a.scales[r])
        for (int i = row * kThreads + tid; i < a.packs * 8; i += gridDim.x * kThreads) {
          const int token = ((i >> 2) & 31) + (i & 3) * 32;
          if (token >= a.roce.rows) reinterpret_cast<unsigned*>(a.scales[r])[i] = 0;
        }
    // Hide LPDDR5X latency of residual streams and optional extra_update behind RoCE flight.
    // M <= 4 prefetches into L1; M = 5..16 (C4) prefetches into L2 so side-stream projections
    // keep L1 free while streams still land hot in L2 before peer flags flip.
    if (live) {
      if (a.roce.rows <= 4) {
#pragma unroll
        for (int c = 0; c < kMaxChunks; ++c) {
          const int p = tid + c * kThreads;
          if (p < a.packs) {
#pragma unroll
            for (int s = 0; s < kStreams; ++s)
              prefetch_l1(&a.streams[row * a.streams_stride + s * a.packs + p]);
            if (a.extra_update) prefetch_l1(&a.extra_update[row * a.extra_stride + p]);
          }
        }
      } else {
#pragma unroll
        for (int c = 0; c < kMaxChunks; ++c) {
          const int p = tid + c * kThreads;
          if (p < a.packs) {
#pragma unroll
            for (int s = 0; s < kStreams; ++s)
              prefetch_l2(&a.streams[row * a.streams_stride + s * a.packs + p]);
            if (a.extra_update) prefetch_l2(&a.extra_update[row * a.extra_stride + p]);
          }
        }
      }
    }
    await_update(a.roce, seq, a.packs);
    if (!live) {
      advance(a.roce, seq);
      return;
    }
  } else {
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    __syncthreads();  // await_update already joined the fused CTA
  }

  float mix[READS][kMaxChunks][kLanes];
  float sum[READS] = {};
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    const int p = tid + c * kThreads;
    if (p >= a.packs) continue;
    float update[kLanes];
    if (WRITE) {
      if (FUSED) {
        const int offset = row * a.packs + p;
        // Consume the same rounded local sum sent to every peer.
        const uint4* local = a.roce.addend ? send_slot(a.roce, seq) : a.update;
#pragma unroll
        for (int rank = 0; rank < WORLD; ++rank) {
          float part[kLanes];
          unpack(rank == a.roce.rank ? local[offset] : peer_pack(a.roce, rank, seq, offset), part);
#pragma unroll
          for (int i = 0; i < kLanes; ++i) update[i] = rank ? update[i] + part[i] : part[i];
        }
        // Preserve the BF16 boundary of the original Sparknet reduction.
#pragma unroll
        for (int i = 0; i < kLanes; ++i) update[i] = round_bf16(update[i]);
      } else {
        unpack(a.update[row * a.update_stride + p], update);
      }
      if (a.extra_update) {
        float extra[kLanes];
        unpack(a.extra_update[row * a.extra_stride + p], extra);
#pragma unroll
        for (int i = 0; i < kLanes; ++i) update[i] += extra[i];
      }
    }
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      float x[kLanes];
      unpack(a.streams[row * a.streams_stride + s * a.packs + p], x);
      if (WRITE) {
#pragma unroll
        for (int i = 0; i < kLanes; ++i) x[i] = fmaf(update[i], s_write[s], x[i] * s_keep[s]);
        const uint4 stored = pack(x);
        a.new_streams[row * kStreams * a.packs + s * a.packs + p] = stored;
        unpack(stored, x);  // the reads see the stored BF16 stream
      }
#pragma unroll
      for (int r = 0; r < READS; ++r) {
#pragma unroll
        for (int i = 0; i < kLanes; ++i) mix[r][c][i] = fmaf(s_read[r][s], x[i], s == 0 ? 0.0f : mix[r][c][i]);
      }
    }
#pragma unroll
    for (int r = 0; r < READS; ++r) {
#pragma unroll
      for (int i = 0; i < kLanes; ++i) {
        mix[r][c][i] = round_bf16(mix[r][c][i]);
        sum[r] += mix[r][c][i] * mix[r][c][i];
      }
    }
  }

#pragma unroll
  for (int r = 0; r < READS; ++r) {
    const float v = warp_sum(sum[r]);
    if (lane == 0) s_sum[r][warp] = v;
  }
  // advance fences every peer read, then joins the CTA before the tail
  // vote. That same barrier publishes the warp sums to the scale lanes.
  if (FUSED) advance(a.roce, seq);
  else __syncthreads();
  if (tid < READS) {
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) v += s_sum[tid][w];
    s_scale[tid] = rsqrtf(v / static_cast<float>(a.packs * kLanes) + a.eps[tid]);
  }
  __syncthreads();

#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    const int p = tid + c * kThreads;
#pragma unroll
    for (int r = 0; r < READS; ++r) {
      float w[kLanes] = {};
      if (p < a.packs) {
        unpack(weight[r][c], w);
#pragma unroll
        for (int i = 0; i < kLanes; ++i) w[i] = mix[r][c][i] * s_scale[r] * w[i];
        const uint4 stored = pack(w);
        if (a.out[r]) a.out[r][row * a.out_stride[r] + p] = stored;
        if (FUSED && a.q[r]) unpack(stored, w);
      }
      if (FUSED && a.q[r]) quantize8(w, a.q[r], a.scales[r], row, p, a.packs);
    }
  }
}

#ifndef ML5_CPU_SHIM
__device__ __forceinline__ unsigned long long evict_last_policy() {
  unsigned long long policy;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}

__device__ __forceinline__ unsigned long long globaltimer_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ void bulk_prefetch_l2(const char* p, int bytes, unsigned long long policy) {
  asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" ::"l"(p), "r"(bytes), "l"(policy));
}

#endif  // ML5_CPU_SHIM

// One thread issues 64 KiB requests. Past a short burst it paces them, so the requests do not
// fill the copy engine's queue and stall the kernels that run beside it.
__global__ void l2_prefetch(const Ml5PrefetchArgs a) {
  const unsigned long long policy = evict_last_policy();
  unsigned long long last = 0;
  int issued = 0;
  for (int s = 0; s < kSpans; ++s) {
    for (long long off = 0; off < a.bytes[s]; off += kChunkBytes) {
      const long long left = a.bytes[s] - off;
      const int size = static_cast<int>(left < kChunkBytes ? left : kChunkBytes) & ~15;
      if (size == 0) continue;
      if (issued++ >= kBurstChunks) {
        while (globaltimer_ns() - last < static_cast<unsigned long long>(a.pace_ns)) {
        }
      }
      last = globaltimer_ns();
      bulk_prefetch_l2(a.ptr[s] + off, size, policy);
    }
  }
}

}  // namespace

extern "C" {

// Packs both struct sizes, so Python can check that its mirror has the same layout.
int ml5_abi(void) { return static_cast<int>(sizeof(Ml5WideArgs) << 16 | sizeof(Ml5PrefetchArgs)); }

const char* ml5_error_string(int error) { return cudaGetErrorString(static_cast<cudaError_t>(error)); }

int ml5_l2_prefetch(void* stream, const Ml5PrefetchArgs* args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(1);
  config.blockDim = dim3(1);
  config.stream = static_cast<cudaStream_t>(stream);
  return cudaLaunchKernelEx(&config, l2_prefetch, *args);
}

int ml5_wide_write_read_rms_norm(void* stream, const Ml5WideArgs* args, int rows) {
  if (rows <= 0 || args->packs <= 0 || args->packs > kThreads * kMaxChunks) return cudaErrorInvalidValue;
  cudaLaunchAttribute pdl = {};
  pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(rows);
  config.blockDim = dim3(kThreads);
  config.stream = static_cast<cudaStream_t>(stream);
  config.attrs = &pdl;
  config.numAttrs = 1;
  if (args->roce.counters) {
    const auto& r = args->roce;
    if (!args->update || rows > 16 || r.rows != rows || (args->packs % 16)
        || r.world < 3 || r.world > 4 || r.rank < 0 || r.rank >= r.world
        || r.slot_bytes < rows * args->packs * 16 || args->update_stride != args->packs)
      return cudaErrorInvalidValue;
    int blocks = 1;
    while (blocks < rows) blocks *= 2;
    config.gridDim = dim3(blocks);
    void (*const fused[2][2])(const Ml5WideArgs) = {
        {wide_write_read_rms_norm<1, true, 3>, wide_write_read_rms_norm<2, true, 3>},
        {wide_write_read_rms_norm<1, true, 4>, wide_write_read_rms_norm<2, true, 4>}};
    return cudaLaunchKernelEx(&config, fused[r.world - 3][args->read_logit[1] != nullptr], *args);
  }
  void (*const kernels[2][2])(const Ml5WideArgs) = {
      {wide_write_read_rms_norm<1, false>, wide_write_read_rms_norm<1, true>},
      {wide_write_read_rms_norm<2, false>, wide_write_read_rms_norm<2, true>}};
  return cudaLaunchKernelEx(&config, kernels[args->out[1] != nullptr][args->update != nullptr], *args);
}

}  // extern "C"
