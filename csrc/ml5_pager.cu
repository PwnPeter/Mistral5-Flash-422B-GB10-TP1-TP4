// SPDX-License-Identifier: Apache-2.0
//
// The GPU side of the expert pager (see ml5_pager.c for the host side):
//
//   ml5_post   asks for the experts of a decode step, and says where the resident ones are. It also
//              passes on which ones the next MoE layer will probably need (prestage.h).
//   ml5_fill   copies the missing ones into their slots as they arrive, then says where they are.
//   ml5_copy   copies whole records from staging buffers into slots: a prefill's, and the first ones.
//
// Between the first two, the layer computes with its resident experts. Both can be in a CUDA graph.
// The drive writes the staging buffers behind the GPU's back, so its caches must not serve them:
// every load from pinned memory has system scope. tests/cuda_shim/ runs this same file on a CPU.
#include <cuda_runtime.h>
#include <stdint.h>

#include "ml5_pager.h"

namespace {

#ifndef ML5_PAGER_THREADS  // the CPU tests have less of each
#define ML5_PAGER_THREADS 256
#define ML5_PAGER_FILL_BLOCKS 96  // two for each SM
#define ML5_PAGER_PART_BYTES (256u << 10)
#endif
constexpr int kThreads = ML5_PAGER_THREADS;
constexpr int kSections = 4;               // of a record: codes and scales of w1, codes and scales of w2
constexpr uint32_t kPartBytes = ML5_PAGER_PART_BYTES;  // of a record, what one block copies at a time
constexpr int kCopies = 128;

}  // namespace

// The arrays that hold one section of all slots each. Mirrored in ml5_spark/pager.py, like the rest.
struct Ml5Slots {
  char* base[kSections];
  uint32_t bytes[kSections];  // of one expert
};

struct Ml5State {  // in GPU memory
  uint32_t asked;     // the number of the last request
  uint32_t claimed;   // parts of its records that a block has taken on
  uint32_t finished;  // blocks that found no more
  uint32_t missed;    // low byte is the device predicate for the graph IF node
  uint32_t landed[ML5_FILLS];  // parts of each record that are in place
};

struct Ml5StepArgs {
  Ml5State* state;
  ml5_mailbox* mailbox;
  const char* staging;
  uint64_t stride;     // from one buffer to the next
  int32_t* table;      // the layer's slot of each expert, or -1
  const int32_t* ids;  // of the experts that each token needs, -1 for none
  int32_t* resident;   // for each of the ids, the slot if it is resident, or -1
  int32_t* arrived;    // and the slot if it had to be read, or -1
  Ml5Slots slots;
  int count;  // of ids
  int layer;
  const int32_t* guesses;  // ids that the next MoE layer will probably need, -1 for none
  int guess_count;
  uint32_t guess_layer;    // or ML5_NO_GUESS
};

struct Ml5CopyArgs {
  const char* staging;
  uint64_t stride;
  Ml5Slots slots;
  int count;
  uint16_t buffer[kCopies], slot[kCopies];
  Ml5Slots home;
  uint16_t promote[kCopies];  // destination plus one, zero for wave-only copies
};

namespace {

#ifndef ML5_CPU_SHIM
constexpr unsigned long long kPatienceNs = 60'000'000'000;  // a drive that takes longer is broken

__device__ __forceinline__ uint32_t load_pinned(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint4 load_pinned_16(const char* p) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void store_pinned(uint32_t* p, uint32_t v) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void wait_for(const uint32_t* p, uint32_t expected) {
  unsigned long long start = 0, now;
  for (uint32_t polls = 1;; ++polls) {
    uint32_t seen;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(seen) : "l"(p) : "memory");
    if (seen == expected) return;
    if (polls % 1024) continue;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (!start) start = now;
    if (now - start > kPatienceNs) asm volatile("trap;");  // vLLM reports it, instead of a GPU that hangs
  }
}
#endif  // ML5_CPU_SHIM

__device__ __forceinline__ bool is_expert(int32_t id) { return id >= 0 && id < ML5_EXPERTS; }

__host__ __device__ __forceinline__ uint32_t record_parts(const Ml5Slots& to) {
  return (to.bytes[0] + to.bytes[1] + to.bytes[2] + to.bytes[3] + kPartBytes - 1) / kPartBytes;
}

__device__ __forceinline__ void stream_store_16(uint4* dst, uint4 value) {
#ifdef ML5_CPU_SHIM
  *dst = value;
#else
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(dst), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w) : "memory");
#endif
}

// One block copies one part of a record, whose sections follow one another, to an expert's slot.
// Decode fills keep L2 caching (StreamStore=false) so freshly arrived experts stay hot for MoE;
// bulk prefill waves & background promotions stream (StreamStore=true, st.global.cs) to protect L2.
template <bool StreamStore = false>
__device__ __forceinline__ void copy_part(const char* record, const Ml5Slots& to, uint32_t slot, uint32_t part,
                                          const Ml5Slots* home = nullptr, uint32_t promote = 0) {
  // Expert sections are 16-byte aligned, but can straddle two parts.
  // Intersect once per section so every lane uses constant pointer offsets
  // throughout its copy loop. Promotion still consumes the same system load.
  const uint32_t begin = part * kPartBytes, end = begin + kPartBytes;
  uint32_t base = 0;
#pragma unroll
  for (int section = 0; section < kSections; ++section) {
    const uint32_t size = to.bytes[section], limit = base + size;
    if (begin < limit && base < end) {
      const uint32_t first = begin > base ? begin - base : 0;
      const uint32_t stop = end < limit ? end - base : size;
      char* dst = to.base[section] + static_cast<uint64_t>(slot) * size;
      char* resident = promote ? home->base[section] + static_cast<uint64_t>(promote - 1) * size : nullptr;
      for (uint32_t at = first + threadIdx.x * 16; at < stop; at += kThreads * 16) {
        const uint4 value = load_pinned_16(record + base + at);
        if constexpr (StreamStore) {
          stream_store_16(reinterpret_cast<uint4*>(dst + at), value);
          if (promote) stream_store_16(reinterpret_cast<uint4*>(resident + at), value);
        } else {
          *reinterpret_cast<uint4*>(dst + at) = value;
          if (promote) *reinterpret_cast<uint4*>(resident + at) = value;
        }
      }
    }
    base = limit;
  }
}

__global__ void post(const Ml5StepArgs a) {
  constexpr int kWords = ML5_EXPERTS / 32;
  __shared__ uint32_t wanted[kWords], guessed[kWords], missed;
  const int tid = threadIdx.x;
  if (tid == 0) missed = 0;
  for (int w = tid; w < kWords; w += kThreads) wanted[w] = guessed[w] = 0;
  __syncthreads();
  for (int i = tid; i < a.count; i += kThreads) {
    const int32_t id = a.ids[i];
    if (is_expert(id)) atomicOr(&wanted[id / 32], 1u << id % 32);
    const int32_t slot = is_expert(id) ? a.table[id] : -1;
    if (slot < 0 && is_expert(id)) atomicOr(&missed, 1u);
    a.resident[i] = slot;
    a.arrived[i] = -1;  // safe even on runtimes without conditional graphs
  }
  for (int i = tid; i < a.guess_count; i += kThreads) {
    const int32_t id = a.guesses[i];
    if (is_expert(id)) atomicOr(&guessed[id / 32], 1u << id % 32);
  }
  for (int i = tid; i < ML5_FILLS; i += kThreads) a.state->landed[i] = 0;
  __syncthreads();
  if (tid == 0) {
    // A hit-only predecessor need not have run fill. Do not reuse the
    // mailbox until the host has consumed its mask and updated its scores.
    wait_for(&a.mailbox->answered, a.state->asked);
    a.state->missed = missed;
  }
  __syncthreads();
  for (int w = tid; w < kWords; w += kThreads) {
    store_pinned(&a.mailbox->wanted[w], wanted[w]);
    store_pinned(&a.mailbox->guessed[w], guessed[w]);
  }
  if (tid == 0) {
    a.state->claimed = a.state->finished = 0;
    store_pinned(&a.mailbox->layer, a.layer);
    store_pinned(&a.mailbox->guess_layer, a.guess_layer);
  }
  __threadfence_system();
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    store_pinned(&a.mailbox->asked, ++a.state->asked);
  }
}

__global__ void fill(const Ml5StepArgs a) {
  if (!a.state->missed) return;
  __shared__ uint32_t claimed;
  const int tid = threadIdx.x;
  const uint32_t number = a.state->asked, parts = record_parts(a.slots);
  ml5_mailbox* const m = a.mailbox;
  if (tid == 0) wait_for(&m->answered, number);
  __syncthreads();
  const uint32_t total = load_pinned(&m->count) * parts;
  // Blocks take the parts in order, whatever order they run in, so the records that arrive first are
  // copied first. The host needs their buffers for the later ones.
  for (;;) {
    if (tid == 0) claimed = atomicAdd(&a.state->claimed, 1u);
    __syncthreads();
    const uint32_t item = claimed;
    __syncthreads();
    if (item >= total) break;
    const uint32_t i = item / parts;
    if (tid == 0) wait_for(&m->arrived[i], number);
    __syncthreads();
    const uint32_t slot = load_pinned(&m->fill[i].slot);
    copy_part<false>(a.staging + load_pinned(&m->fill[i].buffer) * a.stride, a.slots, slot, item % parts);
    __threadfence_system();
    __syncthreads();
    if (tid == 0 && atomicAdd(&a.state->landed[i], 1u) == parts - 1) {
      const uint32_t evicted = load_pinned(&m->fill[i].evicted);
      if (evicted < ML5_EXPERTS) a.table[evicted] = -1;
      a.table[load_pinned(&m->fill[i].expert)] = slot;
      __threadfence_system();
      store_pinned(&m->taken[i], number);
    }
  }
  if (tid == 0) {
    __threadfence();
    claimed = atomicAdd(&a.state->finished, 1u);
    __threadfence();
  }
  __syncthreads();
  if (claimed != gridDim.x - 1) return;
  for (int i = tid; i < a.count; i += kThreads) {  // the last block: the table is complete
    const int32_t id = a.ids[i];
    a.arrived[i] = is_expert(id) && a.resident[i] < 0 ? a.table[id] : -1;
  }
}

__global__ void copy(const Ml5CopyArgs a) {
  const uint32_t parts = record_parts(a.slots), i = blockIdx.x / parts;
  copy_part<true>(a.staging + a.buffer[i] * a.stride, a.slots, a.slot[i], blockIdx.x % parts, &a.home, a.promote[i]);
}

cudaLaunchConfig_t on(void* stream, int blocks) {
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(blocks);
  config.blockDim = dim3(kThreads);
  config.stream = static_cast<cudaStream_t>(stream);
  return config;
}

bool aligned(const Ml5Slots& to) {
  for (int s = 0; s < kSections; ++s)
    if (to.bytes[s] == 0 || to.bytes[s] % 16 || reinterpret_cast<uintptr_t>(to.base[s]) % 16) return false;
  return true;
}

}  // namespace

extern "C" {

// Keep the CPU and CUDA addresses separate even on machines without
// identical host/device virtual addresses. The mapping outlives all reads.
int ml5_map(void* host, uint64_t bytes, void** device) {
#ifdef ML5_CPU_SHIM
  (void)bytes;
  *device = host;
  return 0;
#else
  cudaError_t error = cudaHostRegister(host, bytes, cudaHostRegisterMapped);
  if (error == cudaSuccess) {
    error = cudaHostGetDevicePointer(device, host, 0);
    if (error != cudaSuccess) cudaHostUnregister(host);
  }
  if (error != cudaSuccess) cudaGetLastError();
  return error;
#endif
}

int ml5_unmap(void* host) {
#ifdef ML5_CPU_SHIM
  (void)host;
  return 0;
#else
  return cudaHostUnregister(host);
#endif
}

int ml5_pager_abi(void) { return static_cast<int>(sizeof(Ml5StepArgs) << 20 | sizeof(Ml5CopyArgs) << 10 | sizeof(Ml5State)); }

int ml5_post(void* stream, const Ml5StepArgs* args) {
  if (args->count < 0 || args->count > ML5_FILLS || args->guess_count < 0 || args->guess_count > ML5_FILLS) return cudaErrorInvalidValue;
  const cudaLaunchConfig_t config = on(stream, 1);
  return cudaLaunchKernelEx(&config, post, *args);
}

int ml5_fill(void* stream, const Ml5StepArgs* args) {
  if (args->count < 0 || args->count > ML5_FILLS || !aligned(args->slots)) return cudaErrorInvalidValue;
  const cudaLaunchConfig_t config = on(stream, ML5_PAGER_FILL_BLOCKS);
  return cudaLaunchKernelEx(&config, fill, *args);
}

int ml5_copy(void* stream, const Ml5CopyArgs* args) {
  if (args->count < 1 || args->count > kCopies || !aligned(args->slots)) return cudaErrorInvalidValue;
  if (args->home.base[0]) {
    if (!aligned(args->home)) return cudaErrorInvalidValue;
    for (int s = 0; s < kSections; ++s)
      if (args->home.bytes[s] != args->slots.bytes[s]) return cudaErrorInvalidValue;
  }
  const cudaLaunchConfig_t config = on(stream, args->count * static_cast<int>(record_parts(args->slots)));
  return cudaLaunchKernelEx(&config, copy, *args);
}

}  // extern "C"
