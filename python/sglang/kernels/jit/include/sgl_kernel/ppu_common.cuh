// SPDX-License-Identifier: Apache-2.0
// Shared PPU/SM89+ CUDA JIT device & host primitives for Kimi-K3 / SAIL kernels.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#ifndef USE_ROCM
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace sglang::ppu_common {

constexpr float kFp8E4M3Max = 448.0f;
constexpr float kFp8InvE4M3Max = 1.0f / 448.0f;

__device__ __forceinline__ uint4 ld_u4_cs(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
#else
  return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ float4 ld_f4_cs(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  float4 v;
  asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
#else
  return *reinterpret_cast<const float4*>(ptr);
#endif
}

__device__ __forceinline__ void st_u2_cs(void* ptr, uint2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" : : "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
#else
  *reinterpret_cast<uint2*>(ptr) = v;
#endif
}

__device__ __forceinline__ void st_u4_cs(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

__device__ __forceinline__ void st_f4_cs(void* ptr, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
#else
  *reinterpret_cast<float4*>(ptr) = v;
#endif
}

__device__ __forceinline__ float exact_rcp_f32(float x) {
#if defined(__HGGC_ARCH__)
  return static_cast<float>(1.0 / static_cast<double>(x));
#else
  return 1.0f / x;
#endif
}

__device__ __forceinline__ float exact_div_f32(float a, float b) {
#if defined(__HGGC_ARCH__)
  return static_cast<float>(static_cast<double>(a) / static_cast<double>(b));
#else
  return a / b;
#endif
}

__device__ __forceinline__ uint32_t bf16x2_max(uint32_t a, uint32_t b) {
#if (defined(__HGGC_ARCH__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890) || \
    (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  uint32_t out;
  asm("max.bf16x2 %0, %1, %2;\n" : "=r"(out) : "r"(a), "r"(b));
  return out;
#else
  const __nv_bfloat162 ca = *reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162 cb = *reinterpret_cast<const __nv_bfloat162*>(&b);
  const __nv_bfloat162 res = __floats2bfloat162_rn(
      fmaxf(__bfloat162float(ca.x), __bfloat162float(cb.x)),
      fmaxf(__bfloat162float(ca.y), __bfloat162float(cb.y)));
  return *reinterpret_cast<const uint32_t*>(&res);
#endif
}

__device__ __forceinline__ uint32_t bf16x2_abs_max_update(uint32_t max_bits, uint32_t v) {
#if (defined(__HGGC_ARCH__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890) || \
    (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  uint32_t abs_bits;
  asm("abs.bf16x2 %0, %1;\n" : "=r"(abs_bits) : "r"(v));
  return bf16x2_max(max_bits, abs_bits);
#else
  return bf16x2_max(max_bits, v & 0x7fff7fffu);
#endif
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float val_a, float val_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(packed) : "f"(val_b), "f"(val_a));
  return packed;
#else
  if (!isnan(val_a)) val_a = fmaxf(fminf(val_a, kFp8E4M3Max), -kFp8E4M3Max);
  if (!isnan(val_b)) val_b = fmaxf(fminf(val_b, kFp8E4M3Max), -kFp8E4M3Max);
  __nv_fp8_e4m3 fa(val_a), fb(val_b);
  return static_cast<uint16_t>(fa.__x) | (static_cast<uint16_t>(fb.__x) << 8);
#endif
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

inline bool ranges_overlap(const void* p1, size_t b1, const void* p2, size_t b2) {
  if (b1 == 0 || b2 == 0) return false;
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(p1), b0 = reinterpret_cast<uintptr_t>(p2);
  return (a0 < b0) ? ((b0 - a0) < b1) : ((a0 - b0) < b2);
}

}  // namespace sglang::ppu_common
#endif  // !USE_ROCM
