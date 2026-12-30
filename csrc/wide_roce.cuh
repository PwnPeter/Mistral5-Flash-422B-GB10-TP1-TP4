// SPDX-License-Identifier: Apache-2.0
#include "dependent_load.cuh"

// Sparknet owns the proxy, epochs, registered slots and stream ordering.
struct Ml5Roce {
  unsigned char *send, *recv, *flags, *ctrl;
  unsigned* counters;
  int world, rank, slot_bytes, stage, tail, rung, arrival, rows;
  const uint4* addend;
};

#ifndef ML5_CPU_SHIM
#include "sparknet_device.cuh"
#endif

namespace {

__device__ __forceinline__ uint4 local_sum(uint4 a, uint4 b);

__device__ __forceinline__ uint4* send_slot(const Ml5Roce& r, unsigned seq) {
  return reinterpret_cast<uint4*>(r.send + (seq & 1u) * r.slot_bytes);
}

__device__ __forceinline__ unsigned stage_update(const Ml5Roce& r, const uint4* src, int packs) {
  const int row = blockIdx.x, tid = threadIdx.x;
#ifndef ML5_CPU_SHIM
  const unsigned seq = roce30::roce_ld_relaxed_gpu_u32(r.counters) + 1;
#else
  const unsigned seq = r.counters[0] + 1;
#endif
  auto* dst = send_slot(r, seq);
  if (row < r.rows) {
    const int base = row * packs;
    if (r.addend) {
#pragma unroll 3
      for (int p = tid; p < packs; p += 256) {
        const int i = base + p;
        dst[i] = local_sum(dependent_load(src + i), dependent_load(r.addend + i));
      }
    } else {
#pragma unroll 3
      for (int p = tid; p < packs; p += 256) {
        const int i = base + p;
        dst[i] = dependent_load(src + i);
      }
    }
  }
  __syncthreads();
#ifndef ML5_CPU_SHIM
  const unsigned bytes = r.rows * packs * 16;
  if (!tid && roce30::roce_doorbell(r.counters + r.stage, gridDim.x, r.ctrl, bytes, seq))
    roce30::roce_st_release_gpu_u32(r.counters + r.rung, seq);
  cudaTriggerProgrammaticLaunchCompletion();
#else
  // CPU replay supplies already-arrived peer slots for a single CTA.
  if (!tid) r.counters[r.rung] = r.counters[r.arrival] = seq;
#endif
  return seq;
}

__device__ __forceinline__ void await_update(const Ml5Roce& r, unsigned seq, int packs) {
#ifndef ML5_CPU_SHIM
  wait_peers(r, seq, r.rows * packs * 16);
#endif
  __syncthreads();
#ifndef ML5_CPU_SHIM
  if (!blockIdx.x && !threadIdx.x) roce30::roce_st_release_gpu_u32(r.counters + r.arrival, seq);
#endif
}

__device__ __forceinline__ uint4 peer_pack(const Ml5Roce& r, int peer, unsigned seq, int offset) {
  const auto* src = r.recv + (2LL * peer + (seq & 1u)) * r.slot_bytes + offset * 16;
#ifdef ML5_CPU_SHIM
  return *reinterpret_cast<const uint4*>(src);
#else
  auto p = roce30::roce_ld_relaxed_sys_pack(src);
  return make_uint4(p.w[0], p.w[1], p.w[2], p.w[3]);
#endif
}

__device__ __forceinline__ void advance(const Ml5Roce& r, unsigned seq) {
#ifndef ML5_CPU_SHIM
  roce30::roce_fence_sc_gpu();
  __syncthreads();
  if (!threadIdx.x) roce30::roce_tail(r.counters + r.tail, gridDim.x, r.counters, seq);
#else
  __syncthreads();
  if (!threadIdx.x) r.counters[0] = seq;
#endif
}

__device__ __forceinline__ unsigned short fp8_pair(float lo, float hi) {
#ifdef ML5_CPU_SHIM
  auto encode = [](float x) {
    float a = fminf(448.0f, fabsf(x));
    int e = a < 0.015625f ? 0 : std::ilogb(a) + 6;
    return (std::signbit(x) ? 128 : 0) | (e * 8 + int(std::nearbyint(std::ldexp(a, 9 - e))));
  };
  return encode(lo) | (encode(hi) << 8);
#else
  unsigned short q;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q) : "f"(hi), "f"(lo));
  return q;
#endif
}

// Four consecutive lanes own one UE8M0 scale. b12x consumes 128-by-4 swizzled tiles.
__device__ __forceinline__ int scale_offset(int row, int group) {
  return (group & 3) + (group >> 2) * 512 + (row & 31) * 16 + (row >> 5) * 4;
}

__device__ __forceinline__ void quantize8(float (&x)[8], unsigned long long* out,
                                         unsigned char* scales, int row, int p, int packs) {
  float amax = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(x[i]));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  if (p >= packs) return;
  unsigned bits = __float_as_uint(amax * (1.0f / 448.0f));
  unsigned e = bits >> 23, mantissa = bits & 0x7fffff;
  e += mantissa && (e || mantissa > 0x400000);
  e = e > 254 ? 254 : e;
  if (!(p & 3)) scales[scale_offset(row, p >> 2)] = e;
  // UE8M0 has no zero. Its smallest scale needs a 2^127 multiplier.
  float inv = __uint_as_float(e == 254 ? 0x00400000u : (254u - e) << 23);
  unsigned long long q = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    q |= static_cast<unsigned long long>(fp8_pair(x[2*i] * inv, x[2*i+1] * inv)) << (16*i);
  out[row * packs + p] = q;
}

}  // namespace
