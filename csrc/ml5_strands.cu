// SPDX-License-Identifier: Apache-2.0
// SM121 Strands. One warp record holds 16 x 64 values in b12x MMA order.
// Seven literal words per lane, with a sparse eighth plane for exponent bit 6.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include "dependent_load.cuh"

#if !defined(__launch_bounds__) && !defined(__NVCC__)
#define __launch_bounds__(...)
#endif

namespace strands {
struct Args {
  unsigned* data;
  uint2* headers;             // lane mask, exclusive end in planes
  unsigned* planes;
  const unsigned short* scales;  // [N/16,K/64,8,2], each entry holds two UE8M0 bytes
  uint4* values;              // [N,K] for pack/unpack only
  const uint4* x;
  __nv_bfloat16* y;
  float* partials;
  int rows, n, k, splits, warps, deep;
};

constexpr unsigned high = 0x40404040u;
constexpr int pack_warps = 4;

// b12x pairs K64 groups within each warp. Its last odd group uses quad*16.
__device__ __forceinline__ int column(int chunk, int step, int steps, int quad) {
  if ((steps & 1) && step == steps - 1) return chunk * 64 + quad * 16;
  return (chunk - (step & 1)) * 64 + quad * 32 + (step & 1) * 16;
}

__device__ __forceinline__ int index(const Args& a, int tile, int lane) {
  int chunks = a.k / 64, steps = chunks / (a.splits * a.warps);
  int col = column(tile % chunks, tile % steps, steps, lane % 4);
  return ((tile / chunks * 16 + lane / 4) * a.k + col) / 16;
}

__device__ __forceinline__ int offset(uint2 header, int lane) {
  return header.y - __popc(header.x & (~0u << lane));
}

__global__ void encode(Args a) {
  int tile = blockIdx.x * pack_warps + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (tile >= a.n * a.k / 1024) return;
  int at = index(a, tile, lane);
  uint4 lo = a.values[at], hi = a.values[at + a.k / 2];
  unsigned w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  unsigned plane = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) plane |= ((w[i] >> 6) & 0x01010101u) << i;
  unsigned mask = __ballot_sync(0xffffffffu, plane != ~0u);
  if (!lane) a.headers[tile] = {mask, static_cast<unsigned>(__popc(mask))};
  a.planes[tile * 32 + lane] = plane;
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    unsigned spare = i == 6 ? hi.w >> 1 : hi.w << (6 - i);
    w[i] = (w[i] & ~high) | (spare & high);
  }
  // Pair within a logical warp. Its last odd K64 record is independent.
  const int steps = a.k / (64 * a.splits * a.warps), step = tile % steps;
  const bool pair = step < (steps & ~1);
  const int odd = pair ? (step & 1) : 0;
  unsigned* p = a.data + (tile - odd) * 224;
  reinterpret_cast<uint4*>(p)[lane + odd * 32] = make_uint4(w[0], w[1], w[2], w[3]);
  const int at_lane = pair ? 2 * lane + odd : lane;
  reinterpret_cast<uint2*>(p + (pair ? 256 : 128))[at_lane] = {w[4], w[5]};
  p[(pair ? 384 : 192) + at_lane] = w[6];
}

__global__ void compact(Args a, const unsigned* raw) {
  int tile = blockIdx.x * pack_warps + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (tile >= a.n * a.k / 1024) return;
  uint2 h = a.headers[tile];
  if (h.x & (1u << lane)) a.planes[offset(h, lane)] = raw[tile * 32 + lane];
}

struct Record {
  uint4 a;
  uint2 b;
  unsigned c, plane;
};

struct Trailer {
  uint2 b;
  unsigned c;
};

__device__ __forceinline__ uint4 stream_load(const uint4* ptr) {
#ifdef ML5_CPU_SHIM
  return *ptr;
#else
  uint4 v;
  asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
  return v;
#endif
}

__device__ __forceinline__ uint2 stream_load(const uint2* ptr) {
#ifdef ML5_CPU_SHIM
  return *ptr;
#else
  uint2 v;
  asm("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
  return v;
#endif
}

__device__ __forceinline__ unsigned stream_load(const unsigned* ptr) {
#ifdef ML5_CPU_SHIM
  return *ptr;
#else
  unsigned v;
  asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
#endif
}

__device__ __forceinline__ unsigned short stream_load(const unsigned short* ptr) {
#ifdef ML5_CPU_SHIM
  return *ptr;
#else
  unsigned short v;
  asm("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
  return v;
#endif
}

template <bool Stream, typename T>
__device__ __forceinline__ T fetch_load(const T* ptr) {
  if constexpr (Stream) return stream_load(ptr);
  else return *ptr;
}

// Stream=true uses ld.global.cs (L1/L2 evict-first, 0 extra registers) on single-pass
// immutable weight tiles so GB10's 24 MiB L2 stays hot for KV cache and activations.
// Pre-ACQBULK tiles keep Stream=false so PDL SASS ordering checks stay exact.
template <bool Stream = false>
__device__ __forceinline__ Record fetch(const Args& a, int tile, int lane, uint2 h,
                                        int step, int steps, Trailer* carry = nullptr) {
  const bool pair = step < (steps & ~1);
  const int odd = pair ? (step & 1) : 0;
  const unsigned* p = a.data + (tile - odd) * 224;
  Record r;
  r.a = fetch_load<Stream>(reinterpret_cast<const uint4*>(p) + lane + odd * 32);
  if (pair && carry) {
    if (!odd) {
      uint4 b = fetch_load<Stream>(reinterpret_cast<const uint4*>(p + 256) + lane);
      uint2 c = fetch_load<Stream>(reinterpret_cast<const uint2*>(p + 384) + lane);
      r.b = {b.x, b.y};
      r.c = c.x;
      *carry = {{b.z, b.w}, c.y};
    } else {
      r.b = carry->b;
      r.c = carry->c;
    }
  } else {
    const int at_lane = pair ? 2 * lane + odd : lane;
    r.b = fetch_load<Stream>(reinterpret_cast<const uint2*>(p + (pair ? 256 : 128)) + at_lane);
    r.c = fetch_load<Stream>(p + (pair ? 384 : 192) + at_lane);
  }
  r.plane = ~0u;
  if (h.x & (1u << lane)) r.plane = fetch_load<Stream>(a.planes + offset(h, lane));
  return r;
}

__device__ __forceinline__ void expand(const Record& r, unsigned (&w)[8]) {
  const unsigned data[7] = {r.a.x, r.a.y, r.a.z, r.a.w, r.b.x, r.b.y, r.c};
  unsigned last = (r.plane >> 1) & high;
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    unsigned v = data[i];
    last |= i == 6 ? (v & high) << 1 : (v & high) >> (6 - i);
    w[i] = (v & ~high) | ((r.plane << (6 - i)) & high);
  }
  w[7] = last;
}

__device__ __forceinline__ void restore_tile(const Args& a, const Record& r, int at) {
  unsigned w[8];
  expand(r, w);
  a.values[at] = make_uint4(w[0], w[1], w[2], w[3]);
  a.values[at + a.k / 2] = make_uint4(w[4], w[5], w[6], w[7]);
}

// Prefill restores the native matrix. A warp reads the interleaved trailer
// once for both K64 tiles, just as in GEMV. Never pair across a split or
// warp boundary: the last tile of an odd run has a different column map.
__global__ void unpack(Args a) {
  const int pair = blockIdx.x * pack_warps + threadIdx.x / 32, lane = threadIdx.x % 32;
  const int runs = a.splits * a.warps, steps = a.k / (64 * runs), pairs = (steps + 1) / 2;
  if (pair >= a.n / 16 * runs * pairs) return;
  const int run = pair / pairs, step = 2 * (pair - run * pairs);
  const int tile = run * steps + step;
  // The run and its even step are already known. Avoid recomputing
  // tile % steps in index(), including for the last, unpaired tile.
  const int block = run / runs, chunk = (run - block * runs) * steps + step;
  const int at = ((block * 16 + lane / 4) * a.k + column(chunk, step, steps, lane % 4)) / 16;
  Trailer carry{};
  restore_tile(a, fetch<true>(a, tile, lane, a.headers[tile], step, steps, &carry), at);
  if (step + 1 < steps)
    restore_tile(a, fetch<true>(a, tile + 1, lane, a.headers[tile + 1], step + 1, steps, &carry), at + 1);
}

__device__ __forceinline__ unsigned scale_pair(unsigned char scale) {
  unsigned b = (scale == 0) ? 0x0040u : (scale == 255 ? 0x7fc0u : (static_cast<unsigned>(scale) << 7));
  return b | (b << 16);
}

#ifndef ML5_CPU_SHIM
__device__ __forceinline__ unsigned scaled(unsigned short q, unsigned factor) {
  unsigned x;
#ifdef ML5_DIRECT_BF16
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(x) : "h"(q));
#else
  // CUDA 13.0 ptxas rejects the direct E4M3-to-BF16 instruction.
  // Every finite E4M3 value is exactly representable in both FP16 and
  // BF16. Widen before applying the original BF16 exponent pair.
  unsigned h;
  float lo, hi;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(q));
  asm("cvt.f32.f16 %0, %1;" : "=f"(lo) : "h"(static_cast<unsigned short>(h & 0xffffu)));
  asm("cvt.f32.f16 %0, %1;" : "=f"(hi) : "h"(static_cast<unsigned short>(h >> 16)));
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(x) : "f"(hi), "f"(lo));
#endif
  asm("mul.bf16x2 %0, %1, %2;" : "=r"(x) : "r"(x), "r"(factor));
  return x;
}

__device__ __forceinline__ void tensor_core(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
__device__ unsigned scaled(unsigned short q, unsigned factor) {
  unsigned pair = 0;
  for (int i = 0; i < 2; ++i) {
    unsigned v = (q >> (8 * i)) & 255, e = (v >> 3) & 15;
    float f = e ? (1.f + (v & 7) * 0.125f) * __uint_as_float((e + 120) << 23) : (v & 7) / 512.f;
    float value = (v & 128 ? -f : f) * __uint_as_float(factor << 16);
    pair |= static_cast<unsigned>(__float2bfloat16_rn(value).bits) << (16 * i);
  }
  return pair;
}
#endif

__device__ __forceinline__ void prefetch(const void* ptr, int bytes) {
#ifndef ML5_CPU_SHIM
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(ptr), "r"(bytes));
#else
  if ((reinterpret_cast<uintptr_t>(ptr) | bytes) & 15) __builtin_trap();
#endif
}

template <bool InBounds = false>
__device__ __forceinline__ uint4 load_x(const Args& a, int k, int row, int col, int half) {
  const int r = InBounds ? row : (row < a.rows ? row : a.rows - 1);
  return dependent_load(a.x + (r * k + col) / 8 + half);
}

// The thread index for the main loop. Were it the threadIdx.x that the epilogue uses, that value would
// sit in a register all through the loop: it took the K=2816 and 5632 splits from 64 registers to 66.
__device__ __forceinline__ unsigned thread_of_loop() {
#ifdef ML5_CPU_SHIM
  return threadIdx.x;
#else
  unsigned thread;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(thread));
  return thread;
#endif
}

// Logical splits follow the native FP32 reduction tree. Small N can spread
// splits over SMs, while larger N can finish in shared memory in a single CTA.
template <int M, bool Across, int K = 0, int S = 0, int W = 0, bool Deep = false>
__global__ void
__launch_bounds__(
    (W ? (Across ? W : S * W) : 8) * 32,
    (M == 1 && Across && (K == 5632 || K == 2816)) ? (1024 / ((W ? W : 1) * 32)) : 1
)
gemv(Args a) {
  const unsigned thread = W == 3 ? threadIdx.x : thread_of_loop();  // three warps take fewer with one read
  const int lane = thread % 32, warp = thread / 32, row = lane / 4, quad = lane % 4;
  const int k = K ? K : a.k;
  const int splits = S ? S : a.splits, warps = W ? W : a.warps;
  const int block = Across ? blockIdx.x / splits : blockIdx.x;
  const int logical = Across ? (blockIdx.x % splits) * warps + warp : warp;
  const int chunks = k / 64, steps = chunks / (splits * warps);
  const int start = logical * steps, base = block * chunks + start;
  float acc[M][4] = {};
  // Vector loads for the next record run beside unpack and MMA on this one.
  Trailer carry{};
  Record next = fetch(a, base, lane, a.headers[base], 0, steps, &carry);
  constexpr int ahead = Deep ? 2 : 1;
  Record second_tile;
  if constexpr (Deep) {
    static_assert(K / (64 * S * W) >= 5);
    second_tile = fetch(a, base + 1, lane, a.headers[base + 1], 1, steps, &carry);
  }
  // Wave 16 silicon audit: pre-PDL weight prefetch wins on Deep (all 16) and
  // multi-warp long-run single-CTA schedules (K in {1792, 2816, 3840, 5632}),
  // while prefetching short 2-tile runs (K=384/512), W=1 (K=2432/7552), or
  // split-K (Across) regresses 10-35 us and pushes K=5632 split over 64 regs.
  constexpr bool prefetch_cta = !Deep && !Across && K > 0 && (S * W >= 4) && (K / (64 * S * W) >= 5);
  if constexpr (Deep || prefetch_cta) {
    if (!lane) {
      // Only immutable weights may move ahead of the PDL wait.
      prefetch(a.data + (base + ahead) * 224, (steps - ahead < 4 ? steps - ahead : 4) * 896);
      prefetch(a.scales + base * 16, steps * 32);
      const int from = offset(a.headers[base], 0) & ~3;
      const int end = (a.headers[base + steps - 1].y + 3) & ~3u;
      if (end > from) prefetch(a.planes + from, (end - from) * 4);
    }
  }
  uint2 lookahead = steps > ahead ? a.headers[base + ahead] : uint2{};
  int col_next = column(start, 0, steps, quad);
  unsigned scale_next = a.scales[(block * chunks + col_next / 64) * 16 + row * 2 + (col_next / 32 & 1)];
  unsigned second_scale = scale_next;
  cudaGridDependencySynchronize();
  cudaTriggerProgrammaticLaunchCompletion();
  // Wave 17: double-buffer activations in registers only for M == 1 (1..8 rows).
  // For M == 2 (9..16 rows, C4 verify), keep the 2-deep weight pipeline while
  // loading L1/L2-hot activations per half to cut 16 live registers and boost SM121a occupancy.
  constexpr bool BufferX = Deep && M == 1;
  [[maybe_unused]] uint4 next_x[BufferX ? M : 1][2];
  if constexpr (BufferX) {
#pragma unroll
    for (int i = 0; i < 2 * M; ++i)
      next_x[i / 2][i % 2] = load_x(a, k, i / 2 * 8 + row, col_next, i % 2);
  }
#pragma unroll 2
  for (int step = 0; step < steps; ++step) {
    const Record now = next;
    const int col = col_next, later = step + ahead;
    const unsigned both = scale_next;
    [[maybe_unused]] uint4 current_x[BufferX ? M : 1][2];
    if (step + 1 < steps) col_next = column(start + step + 1, step + 1, steps, quad);
    if constexpr (Deep) {
      next = second_tile;
      scale_next = second_scale;
    }
    if constexpr (BufferX) {
#pragma unroll
      for (int i = 0; i < 2 * M; ++i) {
        current_x[i / 2][i % 2] = next_x[i / 2][i % 2];
        if (step + 1 < steps) next_x[i / 2][i % 2] = load_x(a, k, i / 2 * 8 + row, col_next, i % 2);
      }
    }
    if (later < steps) {
      const uint2 h = lookahead;
      if (later + 1 < steps) lookahead = a.headers[base + later + 1];
      // The next K128 pair shares its two scale bytes and trailer loads.
      if (!(later & 1)) {
        const int c = Deep ? column(start + later, later, steps, quad) : col_next;
        const unsigned scale = stream_load(&a.scales[(block * chunks + c / 64) * 16 + row * 2 + (c / 32 & 1)]);
        if constexpr (Deep) second_scale = scale;
        else scale_next = scale;
      }
      const Record item = fetch<true>(a, base + later, lane, h, later, steps, &carry);
      if constexpr (Deep) {
        second_tile = item;
        // A paired trailer crosses the 896-byte boundary. Fetch both tiles together.
        if (!lane && !(later & 1) && later + 4 < steps)
          prefetch(a.data + (base + later + 4) * 224, later + 5 < steps ? 1792 : 896);
      } else next = item;
    }
    unsigned sa = scale_pair(both & 255), sb = scale_pair(both >> 8);
    unsigned w[8];
    expand(now, w);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      uint4 activation[M];
      if constexpr (BufferX) {
#pragma unroll
        for (int m = 0; m < M; ++m) activation[m] = current_x[m][half];
      } else if constexpr (M == 2) {
        // M == 2 is only dispatched for a.rows > 8, so row (0..7) is always in bounds.
        activation[0] = load_x<true>(a, k, row, col, half);
        activation[1] = load_x<false>(a, k, 8 + row, col, half);
      } else {
        activation[0] = load_x<false>(a, k, row, col, half);
      }
      // Split first/second MMA live ranges so first[4] and second[4] never coexist in registers.
      const unsigned v0 = w[half * 2], v2 = w[half * 2 + 4];
      const unsigned first[4] = {scaled(v0, sa), scaled(v2, sb), scaled(v0 >> 16, sa), scaled(v2 >> 16, sb)};
#pragma unroll
      for (int m = 0; m < M; ++m)
        tensor_core(acc[m], first, activation[m].x, activation[m].y);
      const unsigned v1 = w[half * 2 + 1], v3 = w[half * 2 + 5];
      const unsigned second[4] = {scaled(v1, sa), scaled(v3, sb), scaled(v1 >> 16, sa), scaled(v3 >> 16, sb)};
#pragma unroll
      for (int m = 0; m < M; ++m)
        tensor_core(acc[m], second, activation[m].z, activation[m].w);
    }
  }

  if constexpr (Across && W == 1) {
    // K=2432 and 7552. No other warp contributes to this partial.
    // The FP32 add preserves the original reduction's signed-zero rule.
#pragma unroll
    for (int i = 0; i < M * 4; ++i) {
      const int m = i / 4 * 8 + 2 * quad + i % 2, n = block * 16 + row + ((i >> 1) & 1) * 8;
      if (m < a.rows) a.partials[((blockIdx.x % splits) * a.rows + m) * a.n + n] = 0.0f + acc[i / 4][i % 4];
    }
  } else {
    // Stride-33 padding gives 0-way bank conflicts on both warp store and coalesced
    // row-major load (idx = m * 16 + col), while skipping masked rows m >= a.rows.
    __shared__ float part[W ? (Across ? W : S * W) : 8][M * 4][33];
#pragma unroll
    for (int i = 0; i < M * 4; ++i) part[warp][i][lane] = acc[i / 4][i % 4];
    __syncthreads();
    const int workers = Across ? warps : warps * splits;
    const int total_out = a.rows * 16;
    const int stride_t = workers * 32;
    for (int idx = threadIdx.x; idx < total_out; idx += stride_t) {
      const int m = idx >> 4, col = idx & 15;
      const int i_src = ((m >> 3) << 2) | ((col >> 3) << 1) | (m & 1);
      const int lane_src = ((col & 7) << 2) | ((m >> 1) & 3);
      float sum = 0;
      for (int s = 0; s < (Across ? 1 : splits); ++s) {
        const int pos = s * warps;
        float v = 0;
        if (M == 1 && (warps & 1) == 0) {
          for (int j = 0; j < warps / 2; ++j)
            v += part[pos + j][i_src][lane_src] + part[pos + j + warps / 2][i_src][lane_src];
        } else {
          for (int j = 0; j < warps; ++j) v += part[pos + j][i_src][lane_src];
        }
        sum += v;
      }
      const int n = block * 16 + col;
      if (Across) a.partials[((blockIdx.x % splits) * a.rows + m) * a.n + n] = sum;
      else a.y[m * a.n + n] = __float2bfloat16_rn(sum);
    }
  }
}

// Bind the pinned reduction geometry on all three calibrated schedules.
// In particular the narrow 384/512 and 2048 paths have no deep variant.
template <int K, int S, int W>
auto scheduled(const Args& a) {
  using Kernel = void (*)(Args);
  if (a.splits != S || a.warps != W) return Kernel{};
  if (a.deep) {
    if constexpr (K / (64 * S * W) >= 5 && S * W <= 8)
      return a.rows <= 8 ? gemv<1, false, K, S, W, true> : gemv<2, false, K, S, W, true>;
    return Kernel{};
  }
  if constexpr (S > 1)
    if (a.partials) return a.rows <= 8 ? gemv<1, true, K, S, W> : gemv<2, true, K, S, W>;
  if constexpr (S * W <= 8)
    if (!a.partials) return a.rows <= 8 ? gemv<1, false, K, S, W> : gemv<2, false, K, S, W>;
  return Kernel{};
}

__device__ __forceinline__ unsigned bf16_pair(float x, float y) {
  const __nv_bfloat162 pair = __floats2bfloat162_rn(x, y);
  unsigned bits;
  static_assert(sizeof(bits) == sizeof(pair));
  __builtin_memcpy(&bits, &pair, sizeof(bits));
  return bits;
}

template <bool Dependent>
__device__ __forceinline__ void reduce_quad(const Args& a) {
  const int vec = blockIdx.x * 128 + threadIdx.x;
  const int quads = (a.n * a.rows) >> 2;
  if (vec >= quads) return;
  const uint4* src = reinterpret_cast<const uint4*>(a.partials);
  uint4 raw = Dependent ? dependent_load(src + vec) : src[vec];
  float s0 = __uint_as_float(raw.x), s1 = __uint_as_float(raw.y);
  float s2 = __uint_as_float(raw.z), s3 = __uint_as_float(raw.w);
  // The host rejects more than four splits. Expose that bound here so
  // nvcc emits only the reachable loads, in the original FP32 order.
#pragma unroll
  for (int s = 1; s < 4; ++s) {
    if (s >= a.splits) break;
    const uint4 p = Dependent ? dependent_load(src + s * quads + vec) : src[s * quads + vec];
    s0 += __uint_as_float(p.x);
    s1 += __uint_as_float(p.y);
    s2 += __uint_as_float(p.z);
    s3 += __uint_as_float(p.w);
  }
  // The result is aligned and n is a multiple of 16. Use a built-in
  // vector so the two BF16 pairs retire in a single global store.
  reinterpret_cast<uint2*>(a.y)[vec] = {bf16_pair(s0, s1), bf16_pair(s2, s3)};
}

__global__ void finish_quad(Args a) {
  cudaGridDependencySynchronize();
  reduce_quad<true>(a);
}

__global__ void finish(Args a) {
  reduce_quad<false>(a);
}

// Runtime-selectable Wave 13 scalar epilogue for live A/B verification on M > 4.
__global__ void finish_scalar(Args a) {
  const int i = blockIdx.x * 128 + threadIdx.x;
  if (i >= a.n * a.rows) return;
  float sum = a.partials[i];
  for (int s = 1; s < a.splits; ++s) sum += a.partials[i + s * a.n * a.rows];
  a.y[i] = __float2bfloat16_rn(sum);
}
}  // namespace strands

extern "C" int ml5_strands_abi_v2() { return sizeof(strands::Args); }

extern "C" int ml5_strands(void* stream, const strands::Args* args, const unsigned* raw) {
  using namespace strands;
  const Args& a = *args;
  if (a.rows < -2 || a.rows > 16 || a.n <= 0 || a.n % 16 || a.k <= 0 || a.k % 128 ||
      a.n > 0x7fffffff / a.k || a.warps < 1 || a.warps > 8 || a.splits < 1 || a.splits > 4 ||
      (a.k / 64) % (a.splits * a.warps) ||
      (a.k == 5632 && (a.splits != 2 || a.warps != 4))) return cudaErrorInvalidValue;
  cudaLaunchConfig_t cfg = {};
  cfg.stream = static_cast<cudaStream_t>(stream);
  cfg.gridDim = dim3((a.n * a.k / 1024 + pack_warps - 1) / pack_warps);
  cfg.blockDim = dim3(32 * pack_warps);
  if (a.rows == -2) return cudaLaunchKernelEx(&cfg, encode, a);
  if (a.rows == -1) return cudaLaunchKernelEx(&cfg, compact, a, raw);
  if (a.rows == 0) {
    const int runs = a.splits * a.warps, steps = a.k / (64 * runs);
    cfg.gridDim = dim3((a.n / 16 * runs * ((steps + 1) / 2) + pack_warps - 1) / pack_warps);
    return cudaLaunchKernelEx(&cfg, unpack, a);
  }
  bool across = a.partials != nullptr;
  if ((!across && a.warps * a.splits > 8) || (a.deep && across))
    return cudaErrorInvalidValue;
  cfg.gridDim = dim3(a.n / 16 * (across ? a.splits : 1));
  cfg.blockDim = dim3(32 * a.warps * (across ? 1 : a.splits));
  cudaLaunchAttribute pdl = {};
  pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &pdl;
  cfg.numAttrs = 1;
  void (*kernel)(Args) = nullptr;
  switch (a.k) {
    case 384: kernel = scheduled<384, 1, 3>(a); break;
    case 512: kernel = scheduled<512, 1, 4>(a); break;
    case 640: kernel = scheduled<640, 1, 2>(a); break;
    case 896: kernel = scheduled<896, 1, 2>(a); break;
    case 1792: kernel = scheduled<1792, 1, 4>(a); break;
    case 2048: kernel = scheduled<2048, 4, 8>(a); break;
    case 2432: kernel = scheduled<2432, 2, 1>(a); break;
    case 2816: kernel = scheduled<2816, 2, 2>(a); break;
    case 3840: kernel = scheduled<3840, 2, 3>(a); break;
    case 5632: kernel = scheduled<5632, 2, 4>(a); break;
    case 7552: kernel = scheduled<7552, 2, 1>(a); break;
  }
  if (!kernel) {
    if (a.deep) return cudaErrorInvalidValue;
    kernel = across ? (a.rows <= 8 ? gemv<1, true> : gemv<2, true>)
                    : (a.rows <= 8 ? gemv<1, false> : gemv<2, false>);
  }
  int result = cudaLaunchKernelEx(&cfg, kernel, a);
  if (result || !across) return result;
  // Both paths own four consecutive outputs. C1 uses the PDL handoff.
  // Wider verification waits in the stream without tying up SMs.
  // ML5_STRANDS_WIDE_FINISH=scalar selects the Wave 13 1-elem/thread epilogue
  // at capture time (0 ns replay overhead) for fixed-prompt C4 A/B verification.
  cfg.blockDim = dim3(128);
  cfg.gridDim = dim3((a.n * a.rows / 4 + 127) / 128);
  if (a.rows <= 4) return cudaLaunchKernelEx(&cfg, finish_quad, a);
  cfg.attrs = nullptr;
  cfg.numAttrs = 0;
  const char* wide_mode = getenv("ML5_STRANDS_WIDE_FINISH");
  if (wide_mode && wide_mode[0] == 's') {
    cfg.gridDim = dim3((a.n * a.rows + 127) / 128);
    return cudaLaunchKernelEx(&cfg, finish_scalar, a);
  }
  return cudaLaunchKernelEx(&cfg, finish, a);
}
