// SPDX-License-Identifier: Apache-2.0
// PPU SM89 Fused KDA Sigmoid-Gated RMSNorm + CP Interleave + FP8 E4M3 Quantization JIT Kernel.
#pragma once

#ifndef USE_ROCM
#include <sgl_kernel/ppu_common.cuh>

#include <climits>

namespace sglang::kda_gate_norm_interleave_fp8_ppu {

using namespace sglang::ppu_common;

constexpr int kHeadDim = 128;
constexpr int kWarpsPerCTA = 8;

struct FastDivMod32 {
  uint32_t d, mul, shift, mask, is_pow2;

  static FastDivMod32 make(uint32_t divisor) {
    FastDivMod32 fm{};
    fm.d = divisor;
    if (divisor <= 1u || (divisor & (divisor - 1u)) == 0u) {
      fm.is_pow2 = 1u;
      if (divisor > 1u) {
        fm.shift = static_cast<uint32_t>(__builtin_ctz(divisor));
        fm.mask = divisor - 1u;
      }
      return fm;
    }
    const uint32_t l = 32u - static_cast<uint32_t>(__builtin_clz(divisor - 1u));
    const uint64_t rem =
        (l == 32u) ? (0x100000000ULL - divisor) : ((1ULL << l) - static_cast<uint64_t>(divisor));
    fm.mul = static_cast<uint32_t>(((rem << 32) / divisor) + 1ULL);
    fm.shift = l;
    return fm;
  }

  __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
    if (is_pow2) {
      q = n >> shift;
      r = n & mask;
    } else {
      const uint32_t t = __umulhi(n, mul);
      q = (t + ((n - t) >> 1)) >> (shift - 1u);
      r = n - q * d;
    }
  }
};

struct InterleaveLayout32 {
  uint32_t num_tokens, gathered_rows, cp_size, cp_shift, rank_rows_shift, rank_rows_mask;
  FastDivMod32 fm_rank_rows;
};

template <bool kPow2Fast>
__device__ __forceinline__ uint32_t invert_dst_to_src(uint32_t dst_row, const InterleaveLayout32& L) {
  if constexpr (kPow2Fast) return ((dst_row & L.rank_rows_mask) << L.cp_shift) | (dst_row >> L.rank_rows_shift);
  uint32_t cp_r, pos;
  L.fm_rank_rows.divmod(dst_row, cp_r, pos);
  return pos * L.cp_size + cp_r;
}

__device__ __forceinline__ float fast_sigmoid(float g) {
#ifdef __HGGC_ARCH__
  return __ppu_sgmdf(g);
#else
  return __fdividef(1.0f, 1.0f + __expf(-g));
#endif
}

template <int kHeads, bool kPow2Fast>
__global__ __launch_bounds__(kWarpsPerCTA * 32) void kda_gate_norm_interleave_fp8_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ g_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    uint8_t* __restrict__ out_q_ptr,
    float* __restrict__ out_s_ptr,
    float eps,
    int64_t x_row_stride,
    int64_t x_head_stride,
    int64_t g_row_stride,
    int64_t g_head_stride,
    InterleaveLayout32 layout) {
  static_assert(kHeads == 6 || kHeads == 12);
  constexpr int kHeadPairs = kHeads / 2;
  constexpr int64_t kHiddenDim = static_cast<int64_t>(kHeads) * kHeadDim;

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t sub_h = lane >> 4;
  const int d = static_cast<int>((lane & 15u) * 8u);
  const uint32_t warp_global_id = blockIdx.x * kWarpsPerCTA + (threadIdx.x >> 5);
  const uint32_t total_warps = gridDim.x * kWarpsPerCTA;

  const uint4 w_raw = *reinterpret_cast<const uint4*>(w_ptr + d);
  const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
  float w[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 wf = __bfloat1622float2(wp[i]);
    w[2 * i] = wf.x;
    w[2 * i + 1] = wf.y;
  }

  for (uint32_t dst_row = warp_global_id; dst_row < layout.gathered_rows; dst_row += total_warps) {
    const uint32_t src_t = invert_dst_to_src<kPow2Fast>(dst_row, layout);
    uint8_t* dst_base =
        out_q_ptr + static_cast<int64_t>(dst_row) * kHiddenDim + static_cast<int64_t>(sub_h) * kHeadDim + d;

    if (src_t >= layout.num_tokens) {
      const uint2 z = make_uint2(0u, 0u);
#pragma unroll
      for (int hp = 0; hp < kHeadPairs; ++hp) st_u2_cs(dst_base + static_cast<int64_t>(hp * 2) * kHeadDim, z);
      if (lane == 0u) out_s_ptr[dst_row] = 0.0f;
      continue;
    }

    const __nv_bfloat16* x_base =
        x_ptr + static_cast<int64_t>(src_t) * x_row_stride + static_cast<int64_t>(sub_h) * x_head_stride + d;
    const __nv_bfloat16* g_base =
        g_ptr + static_cast<int64_t>(dst_row) * g_row_stride + static_cast<int64_t>(sub_h) * g_head_stride + d;

    uint4 y_bf[kHeadPairs];
    uint32_t max_bits = 0u;

#pragma unroll
    for (int hp = 0; hp < kHeadPairs; ++hp) {
      const uint4 x_raw = ld_u4_cs(x_base + static_cast<int64_t>(hp * 2) * x_head_stride);
      const uint4 g_raw = ld_u4_cs(g_base + static_cast<int64_t>(hp * 2) * g_head_stride);
      const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x_raw);
      const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&g_raw);

      float2 xf[4];
      float sq = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        xf[i] = __bfloat1622float2(xb[i]);
        sq += xf[i].x * xf[i].x + xf[i].y * xf[i].y;
      }
      // 16-lane sub-warp reduction (1 half-warp = 1 head).
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
      const float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);

      uint32_t y_words[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 gf = __bfloat1622float2(gb[i]);
        const __nv_bfloat162 pair = __floats2bfloat162_rn(
            xf[i].x * rstd * w[2 * i] * fast_sigmoid(gf.x),
            xf[i].y * rstd * w[2 * i + 1] * fast_sigmoid(gf.y));
        y_words[i] = *reinterpret_cast<const uint32_t*>(&pair);
        max_bits = bf16x2_abs_max_update(max_bits, y_words[i]);
      }
      y_bf[hp] = make_uint4(y_words[0], y_words[1], y_words[2], y_words[3]);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      max_bits = bf16x2_max(max_bits, __shfl_xor_sync(0xffffffffu, max_bits, off));
    }
    const __nv_bfloat162 mb = *reinterpret_cast<const __nv_bfloat162*>(&max_bits);
    const float scale = exact_div_f32(fmaxf(__bfloat162float(mb.x), __bfloat162float(mb.y)), kFp8E4M3Max);
    const float inv_scale = (scale >= 1.17549435e-38f) ? exact_rcp_f32(scale) : 0.0f;

#pragma unroll
    for (int hp = 0; hp < kHeadPairs; ++hp) {
      const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&y_bf[hp]);
      uint16_t q[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 yf = __bfloat1622float2(yp[i]);
        q[i] = cvt_f32x2_to_e4m3x2(yf.x * inv_scale, yf.y * inv_scale);
      }
      st_u2_cs(
          dst_base + static_cast<int64_t>(hp * 2) * kHeadDim,
          make_uint2(
              static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16),
              static_cast<uint32_t>(q[2]) | (static_cast<uint32_t>(q[3]) << 16)));
    }
    if (lane == 0u) out_s_ptr[dst_row] = scale;
  }
}

inline bool is_pow2_u32(uint32_t x) {
  return x > 0u && (x & (x - 1u)) == 0u;
}

void kda_gate_norm_interleave_fp8(
    const tvm::ffi::TensorView x,
    const tvm::ffi::TensorView gate,
    const tvm::ffi::TensorView weight,
    const tvm::ffi::TensorView out_q,
    const tvm::ffi::TensorView out_s,
    double eps,
    int64_t cp_size,
    int64_t rank_rows) {
  using namespace host;

  RuntimeCheck(
      x.ndim() == 3 && gate.ndim() == 3 && weight.ndim() == 1 && out_q.ndim() == 2 && out_s.ndim() == 2,
      "kda_gate_norm_interleave_fp8: invalid tensor ranks");
  const auto dev = x.device();
  RuntimeCheck(dev.device_type == kDLCUDA, "kda_gate_norm_interleave_fp8: x must be CUDA tensor");
  for (const auto& t : {gate, weight, out_q, out_s}) {
    RuntimeCheck(t.device().device_type == kDLCUDA && t.device().device_id == dev.device_id, "device mismatch");
  }
  RuntimeCheck(
      is_type<bf16_t>(x.dtype()) && is_type<bf16_t>(gate.dtype()) && is_type<bf16_t>(weight.dtype()) &&
          out_q.dtype().bits == 8 && is_type<float>(out_s.dtype()),
      "kda_gate_norm_interleave_fp8: invalid dtypes");

  const int64_t gathered_rows = out_q.size(0);
  if (gathered_rows <= 0) return;

  const int64_t num_tokens = x.size(0), num_heads = x.size(1);
  RuntimeCheck(gathered_rows <= INT32_MAX, "kda_gate_norm_interleave_fp8: gathered_rows exceeds int32");
  RuntimeCheck(x.size(2) == kHeadDim && (num_heads == 6 || num_heads == 12), "bad x shape");
  RuntimeCheck(gate.size(0) == gathered_rows && gate.size(1) == num_heads && gate.size(2) == kHeadDim, "gate mismatch");
  RuntimeCheck(weight.size(0) == kHeadDim && weight.is_contiguous(), "bad weight");
  RuntimeCheck(
      out_q.size(1) == num_heads * kHeadDim && out_q.is_contiguous() &&
          out_s.size(0) == gathered_rows && out_s.size(1) == 1 && out_s.is_contiguous(),
      "output shape/layout mismatch");
  RuntimeCheck(cp_size > 0 && rank_rows > 0 && cp_size * rank_rows == gathered_rows && num_tokens <= gathered_rows, "bad CP");
  for (const auto& t : {x, gate}) {
    RuntimeCheck(t.stride(2) == 1 && (t.stride(0) % 8) == 0 && (t.stride(1) % 8) == 0, "unaligned strides");
  }
  for (const void* ptr : {x.data_ptr(), gate.data_ptr(), weight.data_ptr()}) {
    RuntimeCheck((reinterpret_cast<uintptr_t>(ptr) % 16u) == 0u, "unaligned input ptr");
  }
  RuntimeCheck((reinterpret_cast<uintptr_t>(out_q.data_ptr()) % 8u) == 0u, "unaligned out_q");

  InterleaveLayout32 layout{};
  layout.num_tokens = static_cast<uint32_t>(num_tokens);
  layout.gathered_rows = static_cast<uint32_t>(gathered_rows);
  layout.cp_size = static_cast<uint32_t>(cp_size);
  layout.fm_rank_rows = FastDivMod32::make(static_cast<uint32_t>(rank_rows));
  const bool pow2_fast = is_pow2_u32(layout.cp_size) && is_pow2_u32(static_cast<uint32_t>(rank_rows));
  if (pow2_fast) {
    layout.cp_shift = static_cast<uint32_t>(__builtin_ctz(layout.cp_size));
    layout.rank_rows_shift = static_cast<uint32_t>(__builtin_ctz(static_cast<uint32_t>(rank_rows)));
    layout.rank_rows_mask = static_cast<uint32_t>(rank_rows) - 1u;
  }

  const uint32_t grid = static_cast<uint32_t>(std::min<int64_t>((gathered_rows + kWarpsPerCTA - 1) / kWarpsPerCTA, 312));
  auto launch = [&]<int kHeads, bool kPow2>() {
    LaunchKernel(grid, kWarpsPerCTA * 32, dev)(
        kda_gate_norm_interleave_fp8_kernel<kHeads, kPow2>,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        static_cast<const __nv_bfloat16*>(gate.data_ptr()),
        static_cast<const __nv_bfloat16*>(weight.data_ptr()),
        static_cast<uint8_t*>(out_q.data_ptr()),
        static_cast<float*>(out_s.data_ptr()),
        static_cast<float>(eps),
        x.stride(0),
        x.stride(1),
        gate.stride(0),
        gate.stride(1),
        layout);
  };
  if (num_heads == 6) {
    if (pow2_fast) launch.template operator()<6, true>();
    else launch.template operator()<6, false>();
  } else {
    if (pow2_fast) launch.template operator()<12, true>();
    else launch.template operator()<12, false>();
  }
}

}  // namespace sglang::kda_gate_norm_interleave_fp8_ppu
#endif  // !USE_ROCM
