// SPDX-License-Identifier: Apache-2.0
// Fused SiTU (SoftCap-GLU) + Dynamic Per-Token FP8 E4M3 Quantization CUDA JIT kernel.
#pragma once

#ifndef USE_ROCM

#include <sgl_kernel/ppu_common.cuh>

#include <climits>

namespace sglang::situ_and_mul_quant_fp8_ppu {

using namespace sglang::ppu_common;

struct Params {
  const __nv_bfloat16* __restrict__ input;
  uint8_t* __restrict__ out_q;
  float* __restrict__ out_s;
  int64_t input_row_stride, hidden_dim, num_tokens;
  float beta, inv_beta, linear_beta, inv_linear_beta;
};

template <bool kHasLinearBeta>
__device__ __forceinline__ float situ_activate(float g, float u, const Params& p) {
#if defined(__HGGC_ARCH__)
  const float gate_out = p.beta * __ppu_tanhf(g * p.inv_beta) * __ppu_sgmdf(g);
  const float up_out = kHasLinearBeta ? (p.linear_beta * __ppu_tanhf(u * p.inv_linear_beta)) : u;
#else
  const float gate_out = p.beta * tanhf(g * p.inv_beta) * (1.0f / (1.0f + expf(-g)));
  const float up_out = kHasLinearBeta ? (p.linear_beta * tanhf(u * p.inv_linear_beta)) : u;
#endif
  return gate_out * up_out;
}

template <bool kHasLinearBeta>
__device__ __forceinline__ uint4 compute_situ_u4(uint4 g_raw, uint4 u_raw, const Params& p, uint32_t& max_bits) {
  const auto* gp = reinterpret_cast<const __nv_bfloat162*>(&g_raw);
  const auto* up = reinterpret_cast<const __nv_bfloat162*>(&u_raw);
  uint32_t b[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162 pair = __floats2bfloat162_rn(
        situ_activate<kHasLinearBeta>(__bfloat162float(gp[i].x), __bfloat162float(up[i].x), p),
        situ_activate<kHasLinearBeta>(__bfloat162float(gp[i].y), __bfloat162float(up[i].y), p));
    b[i] = *reinterpret_cast<const uint32_t*>(&pair);
    max_bits = bf16x2_abs_max_update(max_bits, b[i]);
  }
  return make_uint4(b[0], b[1], b[2], b[3]);
}

__device__ __forceinline__ uint2 quant_u4_bf16_to_u2_fp8(uint4 yb, float inv_scale) {
  const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&yb);
  uint16_t q[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    q[i] = cvt_f32x2_to_e4m3x2(__bfloat162float(pairs[i].x) * inv_scale, __bfloat162float(pairs[i].y) * inv_scale);
  return make_uint2(
      static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16),
      static_cast<uint32_t>(q[2]) | (static_cast<uint32_t>(q[3]) << 16));
}

template <int kWarps>
__device__ __forceinline__ void
reduce_scale(uint32_t max_bits, int warp_id, int lane, float& scale, float& inv_scale) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    max_bits = bf16x2_max(max_bits, __shfl_xor_sync(0xffffffffu, max_bits, offset));
  uint32_t row_max = max_bits;
  if constexpr (kWarps > 1) {
    __shared__ uint32_t smem_warp_max[kWarps];
    if (lane == 0) smem_warp_max[warp_id] = max_bits;
    __syncthreads();
    row_max = smem_warp_max[0];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) row_max = bf16x2_max(row_max, smem_warp_max[w]);
  }
  const __nv_bfloat162 mb = *reinterpret_cast<const __nv_bfloat162*>(&row_max);
  const float token_amax = fmaxf(__bfloat162float(mb.x), __bfloat162float(mb.y));
#if defined(__HGGC_ARCH__)
  // Exact 0-ULP IEEE-754 RN via FP64 avoids FP32 fdiv libcalls on PPU.
  scale = static_cast<float>(static_cast<double>(token_amax) * (1.0 / static_cast<double>(kFp8E4M3Max)));
#else
  scale = token_amax / kFp8E4M3Max;
#endif
  inv_scale = (scale >= 1.17549435e-38f) ? exact_rcp_f32(scale) : 0.0f;
}

// Tier 1 (kRowThreads=32, 4 tokens/CTA, 0 SMEM) & Tier 2 (kRowThreads=kBlockThreads, 1 token/CTA).
template <bool kHasLinearBeta, int kBlockThreads, int kRowThreads, int kMaxIters, bool kExactFull>
__global__ __launch_bounds__(kBlockThreads) void situ_and_mul_quant_fp8_reg_kernel(const __grid_constant__ Params p) {
  constexpr int kRowsPerCTA = kBlockThreads / kRowThreads;
  const int tid = (kRowsPerCTA > 1) ? (threadIdx.x & (kRowThreads - 1)) : threadIdx.x;
  const int64_t row = (kRowsPerCTA > 1)
                          ? (static_cast<int64_t>(blockIdx.x) * kRowsPerCTA + (threadIdx.x / kRowThreads))
                          : static_cast<int64_t>(blockIdx.x);
  if (row >= p.num_tokens) return;

  const int64_t num_u4 = p.hidden_dim >> 3;
  const __nv_bfloat16 *gate_ptr = p.input + row * p.input_row_stride, *up_ptr = gate_ptr + p.hidden_dim;
  uint8_t* dst_ptr = p.out_q + row * p.hidden_dim;

  uint4 y_bf[kMaxIters];
  uint32_t max_bits = 0u;
#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int64_t idx = static_cast<int64_t>(it) * kRowThreads + tid;
    if (kExactFull || idx < num_u4)
      y_bf[it] = compute_situ_u4<kHasLinearBeta>(ld_u4_cs(gate_ptr + idx * 8), ld_u4_cs(up_ptr + idx * 8), p, max_bits);
  }
  float scale, inv_scale;
  reduce_scale<kRowThreads / 32>(max_bits, tid >> 5, tid & 31, scale, inv_scale);
#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int64_t idx = static_cast<int64_t>(it) * kRowThreads + tid;
    if (kExactFull || idx < num_u4) st_u2_cs(dst_ptr + idx * 8, quant_u4_bf16_to_u2_fp8(y_bf[it], inv_scale));
  }
  if (tid == 0) p.out_s[row] = scale;
}

// Tier 3: Wide-I fallback (I > 8192): SMEM-cached (I <= 24560) or 2-pass recompute.
template <bool kHasLinearBeta, bool kUseSmem>
__global__ __launch_bounds__(256) void situ_and_mul_quant_fp8_wide_kernel(const __grid_constant__ Params p) {
  constexpr int kThreads = 256;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= p.num_tokens) return;

  const int tid = threadIdx.x;
  const int64_t num_u4 = p.hidden_dim >> 3;
  const __nv_bfloat16 *gate_ptr = p.input + row * p.input_row_stride, *up_ptr = gate_ptr + p.hidden_dim;
  uint8_t* dst_ptr = p.out_q + row * p.hidden_dim;

  extern __shared__ __align__(16) char smem_raw[];
  uint4* smem_y = kUseSmem ? reinterpret_cast<uint4*>(smem_raw) : nullptr;
  auto load_u4 = [](const void* ptr) -> uint4 { return kUseSmem ? ld_u4_cs(ptr) : *reinterpret_cast<const uint4*>(ptr); };

  uint32_t max_bits = 0u;
  for (int64_t idx = tid; idx < num_u4; idx += kThreads) {
    const uint4 yb = compute_situ_u4<kHasLinearBeta>(load_u4(gate_ptr + idx * 8), load_u4(up_ptr + idx * 8), p, max_bits);
    if constexpr (kUseSmem) smem_y[idx] = yb;
  }
  float scale, inv_scale;
  reduce_scale<kThreads / 32>(max_bits, tid >> 5, tid & 31, scale, inv_scale);
  for (int64_t idx = tid; idx < num_u4; idx += kThreads) {
    uint32_t dummy = 0u;
    const uint4 yb = kUseSmem
        ? smem_y[idx]
        : compute_situ_u4<kHasLinearBeta>(load_u4(gate_ptr + idx * 8), load_u4(up_ptr + idx * 8), p, dummy);
    st_u2_cs(dst_ptr + idx * 8, quant_u4_bf16_to_u2_fp8(yb, inv_scale));
  }
  if (tid == 0) p.out_s[row] = scale;
}

template <bool kLB, int kI, int kMax>
inline void dispatch_warp(uint32_t grid, DLDevice dev, const Params& p, int64_t buckets) {
  if (buckets <= kI || kI == kMax)
    host::LaunchKernel(grid, 128, dev)(situ_and_mul_quant_fp8_reg_kernel<kLB, 128, 32, kI, false>, p);
  else if constexpr (kI < kMax)
    dispatch_warp<kLB, kI + 1, kMax>(grid, dev, p, buckets);
}

template <bool kLB>
inline void dispatch_kernel(DLDevice dev, const Params& p, int64_t hidden_dim, int64_t num_tokens, uint32_t sm_count) {
  const int64_t num_u4 = hidden_dim >> 3;
  if (hidden_dim <= 1536) {
    dispatch_warp<kLB, 1, 6>(
        static_cast<uint32_t>((static_cast<uint64_t>(num_tokens) + 3ULL) / 4ULL), dev, p, (num_u4 + 31) >> 5);
    return;
  }
  const uint32_t grid = static_cast<uint32_t>(num_tokens);
  auto launch = [&](auto fn, uint32_t thr, uint32_t smem = 0) { host::LaunchKernel(grid, thr, dev, smem)(fn, p); };
  if (hidden_dim <= 2048) launch(situ_and_mul_quant_fp8_reg_kernel<kLB, 128, 128, 2, false>, 128);
  else if (num_u4 <= 512) launch(situ_and_mul_quant_fp8_reg_kernel<kLB, 256, 256, 2, false>, 256);
  else if (num_u4 == 768) {
    // Wave-aligned CTA occupancy selection for I = 6144 shared experts.
    const uint64_t nt = static_cast<uint64_t>(num_tokens), sm = static_cast<uint64_t>(sm_count);
    if (nt > sm * 8ULL && nt <= sm * 16ULL) launch(situ_and_mul_quant_fp8_reg_kernel<kLB, 128, 128, 6, true>, 128);
    else launch(situ_and_mul_quant_fp8_reg_kernel<kLB, 256, 256, 3, true>, 256);
  } else if (num_u4 < 768) launch(situ_and_mul_quant_fp8_reg_kernel<kLB, 256, 256, 3, false>, 256);
  else if (hidden_dim <= 8192) launch(situ_and_mul_quant_fp8_reg_kernel<kLB, 256, 256, 4, false>, 256);
  else {
    const size_t smem_bytes = static_cast<size_t>(hidden_dim) * sizeof(__nv_bfloat16);
    if (smem_bytes + sizeof(uint32_t) * 8 <= 48 * 1024)
      launch(situ_and_mul_quant_fp8_wide_kernel<kLB, true>, 256, static_cast<uint32_t>(smem_bytes));
    else launch(situ_and_mul_quant_fp8_wide_kernel<kLB, false>, 256);
  }
}

void run(
    const tvm::ffi::TensorView input, const tvm::ffi::TensorView out_q, const tvm::ffi::TensorView out_s,
    double beta, double linear_beta, bool has_linear_beta) {
  using namespace host;
  const auto dev = input.device(), oq_dev = out_q.device(), os_dev = out_s.device();
  RuntimeCheck(
      input.ndim() == 2 && out_q.ndim() == 2 && out_s.ndim() == 2 && dev.device_type == kDLCUDA &&
          oq_dev.device_type == kDLCUDA && oq_dev.device_id == dev.device_id && os_dev.device_type == kDLCUDA &&
          os_dev.device_id == dev.device_id && is_type<bf16_t>(input.dtype()) && out_q.dtype().bits == 8 &&
          out_q.dtype().lanes == 1 && is_type<float>(out_s.dtype()),
      "situ_and_mul_quant_fp8_ppu: invalid tensor device/ndim/dtype");

  const int64_t num_tokens = input.size(0), hidden_dim = out_q.size(1), in_row_stride = input.stride(0);
  RuntimeCheck(
      num_tokens >= 0 && num_tokens <= INT32_MAX && hidden_dim > 0 && hidden_dim <= (INT32_MAX / 2) &&
          (hidden_dim % 8) == 0 && input.size(1) == hidden_dim * 2 && out_q.size(0) == num_tokens &&
          out_s.size(0) == num_tokens && out_s.size(1) == 1 && input.stride(1) == 1 && in_row_stride >= 0 &&
          (in_row_stride % 8) == 0 && out_q.is_contiguous() && out_s.is_contiguous(),
      "situ_and_mul_quant_fp8_ppu: invalid shape/stride");

  auto parse_beta = [](double val, const char* name) -> float {
    RuntimeCheck(std::isfinite(val) && val != 0.0, "situ_and_mul_quant_fp8_ppu: invalid ", name);
    const float f = static_cast<float>(val), inv = 1.0f / f;
    RuntimeCheck(std::isfinite(f) && f != 0.0f && std::isfinite(inv), "situ_and_mul_quant_fp8_ppu: fp32 overflow ", name);
    return f;
  };
  const float beta_f = parse_beta(beta, "beta");
  const float linear_beta_f = has_linear_beta ? parse_beta(linear_beta, "linear_beta") : 0.0f;
  if (num_tokens == 0) return;

  const void* in_ptr = input.data_ptr();
  void *oq_ptr = out_q.data_ptr(), *os_ptr = out_s.data_ptr();
  RuntimeCheck(
      in_ptr && oq_ptr && os_ptr && (reinterpret_cast<uintptr_t>(in_ptr) % 16u) == 0u &&
          (reinterpret_cast<uintptr_t>(oq_ptr) % 8u) == 0u && (reinterpret_cast<uintptr_t>(os_ptr) % alignof(float)) == 0u,
      "situ_and_mul_quant_fp8_ppu: alignment mismatch");

  const int64_t in_cols = hidden_dim * 2;
  RuntimeCheck(num_tokens <= 1 || in_row_stride <= (INT64_MAX - in_cols) / (num_tokens - 1),
               "situ_and_mul_quant_fp8_ppu: stride overflow");
  const int64_t in_elem_span = (num_tokens > 1 ? (num_tokens - 1) * in_row_stride : 0) + in_cols;
  const uint64_t out_elems = static_cast<uint64_t>(num_tokens) * static_cast<uint64_t>(hidden_dim);
  RuntimeCheck(static_cast<uint64_t>(in_elem_span) <= (static_cast<uint64_t>(UINTPTR_MAX) / sizeof(__nv_bfloat16)) &&
                   out_elems <= static_cast<uint64_t>(UINTPTR_MAX),
               "situ_and_mul_quant_fp8_ppu: byte span overflow");
  const size_t in_bytes = static_cast<size_t>(in_elem_span) * sizeof(__nv_bfloat16);
  const size_t oq_bytes = static_cast<size_t>(out_elems), os_bytes = static_cast<size_t>(num_tokens) * sizeof(float);
  RuntimeCheck(!ranges_overlap(oq_ptr, oq_bytes, in_ptr, in_bytes) &&
                   !ranges_overlap(os_ptr, os_bytes, in_ptr, in_bytes) &&
                   !ranges_overlap(oq_ptr, oq_bytes, os_ptr, os_bytes),
               "situ_and_mul_quant_fp8_ppu: aliasing not allowed");

  Params p{static_cast<const __nv_bfloat16*>(in_ptr), static_cast<uint8_t*>(oq_ptr), static_cast<float*>(os_ptr),
           in_row_stride, hidden_dim, num_tokens, beta_f, 1.0f / beta_f, linear_beta_f,
           has_linear_beta ? (1.0f / linear_beta_f) : 0.0f};
  const uint32_t sm_count = host::runtime::get_sm_count(dev.device_id);
  if (has_linear_beta) dispatch_kernel<true>(dev, p, hidden_dim, num_tokens, sm_count);
  else dispatch_kernel<false>(dev, p, hidden_dim, num_tokens, sm_count);
}

}  // namespace sglang::situ_and_mul_quant_fp8_ppu
#endif  // !USE_ROCM
