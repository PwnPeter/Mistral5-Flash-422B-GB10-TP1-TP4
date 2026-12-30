// SPDX-License-Identifier: Apache-2.0
#pragma once

// A PDL successor must use coherent loads after its dependency wait.
// Only immutable weight records are safe to read before that wait.
__device__ __forceinline__ uint4 dependent_load(const uint4* src) {
#ifdef ML5_CPU_SHIM
  return *src;
#else
  // Unlike the immutable weights, activations are produced by the PDL
  // predecessor. Keep them coherent and below the dependency wait.
  uint4 x;
  asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(src) : "memory");
  return x;
#endif
}
