// The part of NVIDIA's headers that csrc/*.cu use, declared with who may call it, as CUDA 13.2 has it. With this, clang
// checks the files as the CUDA they are. tests/cuda_shim/, which runs them on a CPU, takes them for C++.
#pragma once
#include <__clang_cuda_builtin_vars.h>  // threadIdx, blockIdx, gridDim

#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ __inline__ __attribute__((always_inline))

struct uint2 { unsigned x, y; };
struct uint4 { unsigned x, y, z, w; };
__host__ __device__ uint4 make_uint4(unsigned, unsigned, unsigned, unsigned);
struct dim3 { unsigned x, y, z; __host__ __device__ dim3(unsigned = 1, unsigned = 1, unsigned = 1); };

__device__ void __syncthreads(), __syncwarp(unsigned mask = 0xffffffffu), __threadfence(), __threadfence_system();
__device__ float __shfl_xor_sync(unsigned mask, float, int lane_mask, int width = 32);
__device__ unsigned atomicAdd(unsigned*, unsigned), atomicOr(unsigned*, unsigned), atomicMax(unsigned*, unsigned);
__device__ float __uint_as_float(unsigned);
__host__ __device__ float rsqrtf(float), fmaf(float, float, float), expf(float);
__device__ void cudaGridDependencySynchronize(), cudaTriggerProgrammaticLaunchCompletion();

enum cudaError_t { cudaSuccess, cudaErrorInvalidValue };
__host__ __device__ const char* cudaGetErrorString(cudaError_t);
typedef struct CUstream_st* cudaStream_t;
enum cudaLaunchAttributeID { cudaLaunchAttributeProgrammaticStreamSerialization = 6 };
struct cudaLaunchAttribute { cudaLaunchAttributeID id; union { int programmaticStreamSerializationAllowed; } val; };
struct cudaLaunchConfig_t {
  dim3 gridDim, blockDim;
  unsigned long dynamicSmemBytes;
  cudaStream_t stream;
  cudaLaunchAttribute* attrs;
  unsigned numAttrs;
};
template <typename... Params, typename... Args>
__host__ cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t*, void (*kernel)(Params...), Args&&...);

__device__ int __popc(unsigned), __clz(unsigned);
__device__ unsigned __float_as_uint(float);
__host__ __device__ float fmaxf(float, float), fabsf(float);
__device__ unsigned __ballot_sync(unsigned, bool);

constexpr unsigned cudaHostRegisterMapped = 2;
__host__ cudaError_t cudaHostRegister(void*, unsigned long, unsigned);
__host__ cudaError_t cudaHostGetDevicePointer(void**, void*, unsigned);
__host__ cudaError_t cudaHostUnregister(void*);
__host__ cudaError_t cudaGetLastError();
