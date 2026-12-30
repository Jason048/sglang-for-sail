// Derived producer/layout code from FlashKDA, MIT License.
// Copyright (c) 2026 MoonshotAI
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// SAIL SM89 KDA ReplaySSM (raw-ring native): exact split-BF16 TC-WY verify
// (supporting BF16/FP32 states, request-scoped rings, ragged verify, and
// optional fused lazy commit) plus exact raw-ring accepted-prefix state fold.
#pragma once

#include <sgl_kernel/ppu_common.cuh>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <utility>

#ifndef USE_ROCM
namespace sglang {
namespace replay_ppu {

using BF16 = bf16_t;
constexpr int kD = 128;
constexpr int kWyBStride = 136;  // 128 + 8 BF16s = 272B -> 4 mod 32 banks -> 0 bank conflicts
constexpr int kWyHStride = 72;   // 64 + 8 BF16s = 144B -> 4 mod 32 banks -> 0 bank conflicts
constexpr int kCommitMaxFold = 8;
constexpr int32_t kMaxSelectedFlushSlots = 256;

template <typename State>
struct VerifyParams {
  const BF16 *q, *k, *v, *a, *b;
  const float *A, *dt;
  State* state;
  const int32_t* indices;
  const int32_t* ring_indices;     // [B], aliases indices when null
  const int32_t* query_start_loc;  // [B+1], null for uniform dense B*T
  BF16 *rawv, *rawk;               // [R, H, L, 128] BF16
  float *g_ring, *beta_ring;       // g_ring: [R, H, L, 128] FP32, beta_ring: [R, H, L] FP32
  BF16* out;
  const int32_t *pending_accept, *pending_track, *pending_track_step;
  int32_t H, T, L, slots, ring_slots, N;
  int64_t qs, ks, vs, as, bs;
  int64_t state_slot, rawv_slot, rawk_slot, g_slot, beta_slot;
  float lower;
};

template <typename State>
struct CommitParams {
  State* state;
  const BF16 *__restrict__ rawv, *__restrict__ rawk;
  const float *__restrict__ g_ring, *__restrict__ beta_ring;
  const int32_t *__restrict__ indices, *__restrict__ ring_indices, *__restrict__ accepts;
  const int32_t *__restrict__ track_indices, *__restrict__ track_steps;
  const int32_t* __restrict__ compact_count;
  int32_t Layers, HV, HK, L, slots, ring_slots, null_block_id;
  int64_t state_layer, state_slot;
  int64_t rawv_layer, rawv_slot;
  int64_t rawk_layer, rawk_slot;
  int64_t g_layer, g_slot;
  int64_t beta_layer, beta_slot;
};

SGL_DEVICE float sigmoid(float x) {
#ifdef __HGGC_ARCH__
  return __ppu_sgmdf(x);
#else
  return 1.f / (1.f + __expf(-x));
#endif
}

SGL_DEVICE float half_sum_all(float x) {
  const uint32_t mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
  for (int d = 8; d > 0; d >>= 1)
    x += __shfl_xor_sync(mask, x, d, 16);
  return x;
}

SGL_DEVICE float2 bf16x2_to_float2(uint32_t raw) {
  return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&raw));
}

SGL_DEVICE uint32_t pack_bf16x2(BF16 x, BF16 y) {
  const auto p2 = __halves2bfloat162(x, y);
  return *reinterpret_cast<const uint32_t*>(&p2);
}

SGL_DEVICE float4 scale_vec4(float4 v, float s) {
  return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}

SGL_DEVICE float dot4(float4 h, float4 k) {
  return h.x * k.x + h.y * k.y + h.z * k.z + h.w * k.w;
}

SGL_DEVICE void fma_vec4(float4& h, float4 k, float u) {
  h.x = __fmaf_rn(k.x, u, h.x);
  h.y = __fmaf_rn(k.y, u, h.y);
  h.z = __fmaf_rn(k.z, u, h.z);
  h.w = __fmaf_rn(k.w, u, h.w);
}

SGL_DEVICE void mul_vec4(float4& h, float4 d) {
  h.x = __fmul_rn(h.x, d.x);
  h.y = __fmul_rn(h.y, d.y);
  h.z = __fmul_rn(h.z, d.z);
  h.w = __fmul_rn(h.w, d.w);
}

SGL_DEVICE void unpack_bf16x8(uint4 raw, float4& h0, float4& h1) {
  const float2 a = bf16x2_to_float2(raw.x), b = bf16x2_to_float2(raw.y);
  const float2 c = bf16x2_to_float2(raw.z), d = bf16x2_to_float2(raw.w);
  h0 = make_float4(a.x, a.y, b.x, b.y);
  h1 = make_float4(c.x, c.y, d.x, d.y);
}

SGL_DEVICE uint4 pack_bf16x8(float4 h0, float4 h1) {
  const auto a = __floats2bfloat162_rn(h0.x, h0.y), b = __floats2bfloat162_rn(h0.z, h0.w);
  const auto c = __floats2bfloat162_rn(h1.x, h1.y), d = __floats2bfloat162_rn(h1.z, h1.w);
  return make_uint4(
      *reinterpret_cast<const uint32_t*>(&a),
      *reinterpret_cast<const uint32_t*>(&b),
      *reinterpret_cast<const uint32_t*>(&c),
      *reinterpret_cast<const uint32_t*>(&d));
}

SGL_DEVICE void split_bf16x8(float4 h0, float4 h1, uint4& hi, uint4& lo) {
  hi = pack_bf16x8(h0, h1);
  float4 f0, f1;
  unpack_bf16x8(hi, f0, f1);
  lo = pack_bf16x8(
      make_float4(h0.x - f0.x, h0.y - f0.y, h0.z - f0.z, h0.w - f0.w),
      make_float4(h1.x - f1.x, h1.y - f1.y, h1.z - f1.z, h1.w - f1.w));
}

template <typename State>
SGL_DEVICE void load_state8(const State* ptr, float4& h0, float4& h1) {
  if constexpr (sizeof(State) == sizeof(float)) {
    h0 = *reinterpret_cast<const float4*>(ptr);
    h1 = *reinterpret_cast<const float4*>(ptr + 4);
  } else {
    unpack_bf16x8(*reinterpret_cast<const uint4*>(ptr), h0, h1);
  }
}

template <typename State>
SGL_DEVICE void load_state8_cs(const State* ptr, float4& h0, float4& h1) {
  if constexpr (sizeof(State) == sizeof(float)) {
    h0 = ppu_common::ld_f4_cs(ptr);
    h1 = ppu_common::ld_f4_cs(ptr + 4);
  } else {
    unpack_bf16x8(ppu_common::ld_u4_cs(ptr), h0, h1);
  }
}

template <typename State>
SGL_DEVICE void save_state8(State* dst, float4 h0, float4 h1) {
  if constexpr (sizeof(State) == sizeof(float)) {
    *reinterpret_cast<float4*>(dst) = h0;
    *reinterpret_cast<float4*>(dst + 4) = h1;
  } else {
    *reinterpret_cast<uint4*>(dst) = pack_bf16x8(h0, h1);
  }
}

template <typename State>
SGL_DEVICE void save_state8_cs(State* dst, float4 h0, float4 h1) {
  if constexpr (sizeof(State) == sizeof(float)) {
    ppu_common::st_f4_cs(dst, h0);
    ppu_common::st_f4_cs(dst + 4, h1);
  } else {
    ppu_common::st_u4_cs(dst, pack_bf16x8(h0, h1));
  }
}

SGL_DEVICE void
mma_m16n8k16_bf16f32(float4& d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool kLazyCommit>
struct VerifyLazyRawSmem {};

template <>
struct VerifyLazyRawSmem<true> {
  alignas(16) float old_d[kCommitMaxFold][kD];
  alignas(16) float old_k[kCommitMaxFold][kD];
  alignas(16) BF16 old_v[kCommitMaxFold][kD];
  alignas(16) float old_beta[kCommitMaxFold];
};

template <int kT, bool kLazyCommit>
struct VerifyWySmem {
  union {
    struct {
      alignas(16) float sm_q[kT][kD];
      alignas(16) float sm_k[kT][kD];
      alignas(16) float sm_d[kT][kD];
    } p1;
    // Compact 2*kT-row split-BF16 B matrices + 16-row per-warp sm_h unioned
    // with Phase 1 q/k/d (~20.0 KB non-lazy, ~30.1 KB lazy at kT=8).
    struct {
      alignas(16) BF16 sm_h[4][16][kWyHStride];
      alignas(16) BF16 sm_B_hi[2 * kT][kWyBStride];
      alignas(16) BF16 sm_B_lo[2 * kT][kWyBStride];
    } p3;
  } u;
  alignas(16) BF16 sm_v[kT][kD];
  alignas(16) float sm_M[kT][kT];
  alignas(16) float sm_N[kT][kT];
  alignas(16) float sm_beta[kT];
  VerifyLazyRawSmem<kLazyCommit> lazy3;
};

// Exact split-BF16 WY Tensor Core GEMM for a 16x128 state tile (BF16 or FP32
// state) with optional in-place raw-ring lazy-commit fold (and track snapshot)
// fused right before the tile's Tensor Core reads so the updated 16x128 tile
// stays hot in L1 cache.
template <int kT, typename State, bool kLazyCommit>
SGL_DEVICE void wy_gemm_16x128_128B(
    State* __restrict__ H_tile,
    State* __restrict__ track_tile,
    BF16 (&sm_h)[16][kWyHStride],
    const BF16 (&sm_B_hi)[2 * kT][kWyBStride],
    const BF16 (&sm_B_lo)[2 * kT][kWyBStride],
    const float (*old_d)[kD],
    const float (*old_k)[kD],
    const BF16 (*old_v)[kD],
    const float* old_beta,
    int row_base,
    int prev_n,
    bool do_track,
    int prev_track_step,
    int lane,
    float4& dk,
    float4& dq) {
  const bool did_fold = kLazyCommit && (prev_n > 0);
  if constexpr (kLazyCommit) {
    if (prev_n > 0) {
      const int hw = lane >> 4;
      const int hl = lane & 15;
      const int col = hl * 8;
      float4 h0, h1;
      load_state8<State>(H_tile + hw * kD + col, h0, h1);
#pragma unroll 1
      for (int r_pair = 0; r_pair < 16; r_pair += 2) {
        const int r = r_pair + hw;
        float4 n0{}, n1{};
        if (r_pair + 2 < 16) {
          load_state8<State>(H_tile + (r + 2) * kD + col, n0, n1);
        }
        for (int s = 0; s < prev_n; ++s) {
          const float4 d0 = *reinterpret_cast<const float4*>(old_d[s] + col);
          const float4 d1 = *reinterpret_cast<const float4*>(old_d[s] + col + 4);
          const float4 k0 = *reinterpret_cast<const float4*>(old_k[s] + col);
          const float4 k1 = *reinterpret_cast<const float4*>(old_k[s] + col + 4);
          mul_vec4(h0, d0);
          mul_vec4(h1, d1);
          const float proj = half_sum_all(dot4(h0, k0) + dot4(h1, k1));
          const float u = old_beta[s] * (float(old_v[s][row_base + r]) - proj);
          fma_vec4(h0, k0, u);
          fma_vec4(h1, k1, u);
          if (do_track && s == prev_track_step) {
            save_state8_cs<State>(track_tile + r * kD + col, h0, h1);
          }
        }
        save_state8<State>(H_tile + r * kD + col, h0, h1);
        if (r_pair + 2 < 16) {
          h0 = n0;
          h1 = n1;
        }
      }
      __threadfence_block();
      __syncwarp();
    }
  }

  const int r_sub = lane >> 3, c_sub = lane & 7;  // 8 * 8 elems = 64 cols/row
  const int g = lane >> 2, t = lane & 3;
  // Clamp g >= kT to row 0 for branchless B loads (cols >= kT unused in Phase 4).
  const int g_k = (g < kT) ? g : 0;

  dk = make_float4(0.f, 0.f, 0.f, 0.f);
  dq = make_float4(0.f, 0.f, 0.f, 0.f);

  if constexpr (sizeof(State) == sizeof(BF16)) {
    auto load_bf16_row = [&](int r, int col_off) -> uint4 {
      const BF16* ptr = H_tile + r * kD + col_off + c_sub * 8;
      return did_fold ? *reinterpret_cast<const uint4*>(ptr) : ppu_common::ld_u4_cs(ptr);
    };
    uint4 t0 = load_bf16_row(0 + r_sub, 0);
    uint4 t1 = load_bf16_row(4 + r_sub, 0);
    uint4 b0 = load_bf16_row(8 + r_sub, 0);
    uint4 b1 = load_bf16_row(12 + r_sub, 0);

#pragma unroll
    for (int kh = 0; kh < kD; kh += 64) {
      *reinterpret_cast<uint4*>(&sm_h[0 + r_sub][c_sub * 8]) = t0;
      *reinterpret_cast<uint4*>(&sm_h[4 + r_sub][c_sub * 8]) = t1;
      *reinterpret_cast<uint4*>(&sm_h[8 + r_sub][c_sub * 8]) = b0;
      *reinterpret_cast<uint4*>(&sm_h[12 + r_sub][c_sub * 8]) = b1;
      if (kh == 0) {
        t0 = load_bf16_row(0 + r_sub, 64);
        t1 = load_bf16_row(4 + r_sub, 64);
        b0 = load_bf16_row(8 + r_sub, 64);
        b1 = load_bf16_row(12 + r_sub, 64);
      }
      __syncwarp();
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int ko = ks * 16, bko = kh + ko;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_h[g][ko + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_h[g + 8][ko + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_h[g][ko + 8 + 2 * t]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_h[g + 8][ko + 8 + 2 * t]);
        const uint32_t bk0 = *reinterpret_cast<const uint32_t*>(&sm_B_hi[g_k][bko + 2 * t]);
        const uint32_t bk1 = *reinterpret_cast<const uint32_t*>(&sm_B_hi[g_k][bko + 8 + 2 * t]);
        mma_m16n8k16_bf16f32(dk, a0, a1, a2, a3, bk0, bk1);
        const uint32_t bq0 = *reinterpret_cast<const uint32_t*>(&sm_B_hi[g_k + kT][bko + 2 * t]);
        const uint32_t bq1 = *reinterpret_cast<const uint32_t*>(&sm_B_hi[g_k + kT][bko + 8 + 2 * t]);
        mma_m16n8k16_bf16f32(dq, a0, a1, a2, a3, bq0, bq1);
        const uint32_t bk0l = *reinterpret_cast<const uint32_t*>(&sm_B_lo[g_k][bko + 2 * t]);
        const uint32_t bk1l = *reinterpret_cast<const uint32_t*>(&sm_B_lo[g_k][bko + 8 + 2 * t]);
        mma_m16n8k16_bf16f32(dk, a0, a1, a2, a3, bk0l, bk1l);
        const uint32_t bq0l = *reinterpret_cast<const uint32_t*>(&sm_B_lo[g_k + kT][bko + 2 * t]);
        const uint32_t bq1l = *reinterpret_cast<const uint32_t*>(&sm_B_lo[g_k + kT][bko + 8 + 2 * t]);
        mma_m16n8k16_bf16f32(dq, a0, a1, a2, a3, bq0l, bq1l);
      }
      if (kh == 0) __syncwarp();
    }
  } else {
    // FP32 state: split each 16x64 state half into (H_hi, H_lo) BF16 pairs and
    // evaluate H_hi @ B_hi + H_hi @ B_lo + H_lo @ B_hi (2^-16 relative precision).
    auto load_fp32_row = [&](int r, int col_off, uint4& hi, uint4& lo) {
      const float* ptr = H_tile + r * kD + col_off + c_sub * 8;
      float4 f0, f1;
      if (did_fold) {
        load_state8<float>(ptr, f0, f1);
      } else {
        load_state8_cs<float>(ptr, f0, f1);
      }
      split_bf16x8(f0, f1, hi, lo);
    };
#pragma unroll
    for (int kh = 0; kh < kD; kh += 64) {
      uint4 t0h, t1h, b0h, b1h, t0l, t1l, b0l, b1l;
      load_fp32_row(0 + r_sub, kh, t0h, t0l);
      load_fp32_row(4 + r_sub, kh, t1h, t1l);
      load_fp32_row(8 + r_sub, kh, b0h, b0l);
      load_fp32_row(12 + r_sub, kh, b1h, b1l);

      *reinterpret_cast<uint4*>(&sm_h[0 + r_sub][c_sub * 8]) = t0h;
      *reinterpret_cast<uint4*>(&sm_h[4 + r_sub][c_sub * 8]) = t1h;
      *reinterpret_cast<uint4*>(&sm_h[8 + r_sub][c_sub * 8]) = b0h;
      *reinterpret_cast<uint4*>(&sm_h[12 + r_sub][c_sub * 8]) = b1h;
      __syncwarp();
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int ko = ks * 16, bko = kh + ko;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_h[g][ko + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_h[g + 8][ko + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_h[g][ko + 8 + 2 * t]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_h[g + 8][ko + 8 + 2 * t]);
        const uint32_t bk0 = *reinterpret_cast<const uint32_t*>(&sm_B_hi[g_k][bko + 2 * t]);
        const uint32_t bk1 = *reinterpret_cast<const uint32_t*>(&sm_B_hi[g_k][bko + 8 + 2 * t]);
        mma_m16n8k16_bf16f32(dk, a0, a1, a2, a3, bk0, bk1);
        const uint32_t bq0 = *reinterpret_cast<const uint32_t*>(&sm_B_hi[g_k + kT][bko + 2 * t]);
        const uint32_t bq1 = *reinterpret_cast<const uint32_t*>(&sm_B_hi[g_k + kT][bko + 8 + 2 * t]);
        mma_m16n8k16_bf16f32(dq, a0, a1, a2, a3, bq0, bq1);
        const uint32_t bk0l = *reinterpret_cast<const uint32_t*>(&sm_B_lo[g_k][bko + 2 * t]);
        const uint32_t bk1l = *reinterpret_cast<const uint32_t*>(&sm_B_lo[g_k][bko + 8 + 2 * t]);
        mma_m16n8k16_bf16f32(dk, a0, a1, a2, a3, bk0l, bk1l);
        const uint32_t bq0l = *reinterpret_cast<const uint32_t*>(&sm_B_lo[g_k + kT][bko + 2 * t]);
        const uint32_t bq1l = *reinterpret_cast<const uint32_t*>(&sm_B_lo[g_k + kT][bko + 8 + 2 * t]);
        mma_m16n8k16_bf16f32(dq, a0, a1, a2, a3, bq0l, bq1l);
      }
      __syncwarp();
      *reinterpret_cast<uint4*>(&sm_h[0 + r_sub][c_sub * 8]) = t0l;
      *reinterpret_cast<uint4*>(&sm_h[4 + r_sub][c_sub * 8]) = t1l;
      *reinterpret_cast<uint4*>(&sm_h[8 + r_sub][c_sub * 8]) = b0l;
      *reinterpret_cast<uint4*>(&sm_h[12 + r_sub][c_sub * 8]) = b1l;
      __syncwarp();
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int ko = ks * 16, bko = kh + ko;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_h[g][ko + 2 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_h[g + 8][ko + 2 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_h[g][ko + 8 + 2 * t]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_h[g + 8][ko + 8 + 2 * t]);
        const uint32_t bk0 = *reinterpret_cast<const uint32_t*>(&sm_B_hi[g_k][bko + 2 * t]);
        const uint32_t bk1 = *reinterpret_cast<const uint32_t*>(&sm_B_hi[g_k][bko + 8 + 2 * t]);
        mma_m16n8k16_bf16f32(dk, a0, a1, a2, a3, bk0, bk1);
        const uint32_t bq0 = *reinterpret_cast<const uint32_t*>(&sm_B_hi[g_k + kT][bko + 2 * t]);
        const uint32_t bq1 = *reinterpret_cast<const uint32_t*>(&sm_B_hi[g_k + kT][bko + 8 + 2 * t]);
        mma_m16n8k16_bf16f32(dq, a0, a1, a2, a3, bq0, bq1);
      }
      if (kh == 0) __syncwarp();
    }
  }
}

// Exact split-BF16 WY-chunk Tensor Core KDA verify writing v1.0.1's 4 raw-ring
// tensors (rawv BF16, rawk BF16, g_ring FP32 log-decay, beta_ring FP32 sigmoid).
// Supports BF16 & FP32 states, separate request-unit ring_indices, ragged
// query_start_loc layouts, and fused in-tile lazy-commit fold (kLazyCommit=true).
template <int kT, typename State, bool kLazyCommit, bool kRagged>
__global__ __launch_bounds__(128) void verify_tc_wy_kernel(VerifyParams<State> p) {
  const int bh = blockIdx.x, batch = bh / p.H, head = bh % p.H;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  int32_t tok_start, seq_T;
  if constexpr (kRagged) {
    tok_start = p.query_start_loc[batch];
    const int32_t tok_end = p.query_start_loc[batch + 1];
    seq_T = tok_end - tok_start;
    if (tok_start < 0 || tok_start >= p.N || seq_T <= 0) {
      seq_T = 0;
    } else {
      if (tok_start + seq_T > p.N) seq_T = p.N - tok_start;
      if (seq_T > kT) seq_T = kT;
    }
  } else {
    tok_start = batch * kT;
    seq_T = kT;
  }

  const int slot = p.indices[batch];
  if (slot < 0 || slot >= p.slots) {
    for (int idx = tid; idx < seq_T * kD; idx += 128) {
      p.out[(int64_t(tok_start + (idx >> 7)) * p.H + head) * kD + (idx & 127)] = BF16(0.f);
    }
    return;
  }
  if constexpr (kRagged) {
    if (seq_T <= 0) return;
  }

  __shared__ VerifyWySmem<kT, kLazyCommit> sm;
  const int ring_slot = (p.ring_indices != nullptr) ? p.ring_indices[batch] : slot;
  const bool valid_ring = (ring_slot >= 0 && ring_slot < p.ring_slots);
  const int64_t rawv_base = int64_t(ring_slot) * p.rawv_slot + int64_t(head) * p.L * kD;
  const int64_t rawk_base = int64_t(ring_slot) * p.rawk_slot + int64_t(head) * p.L * kD;
  const int64_t g_base = int64_t(ring_slot) * p.g_slot + int64_t(head) * p.L * kD;
  const int64_t beta_base = int64_t(ring_slot) * p.beta_slot + int64_t(head) * p.L;
  State* H_base = p.state + int64_t(slot) * p.state_slot + int64_t(head) * kD * kD;

  const int hw = tid >> 4, hl = tid & 15, col8 = hl * 8;
  const float exp_A = __expf(p.A[head]);

  // Phase 0 (fused lazy-commit): preload prior-step raw ring into sm.lazy3
  // BEFORE any new ring writes can overwrite it.
  int prev_n = 0;
  bool do_track = false;
  int prev_track = -1;
  int prev_track_step = -1;
  if constexpr (kLazyCommit) {
    prev_n = p.pending_accept[slot];
    if (prev_n > 0) {
      if (prev_n > p.L) prev_n = p.L;
      if (prev_n > kCommitMaxFold) prev_n = kCommitMaxFold;
      prev_track = p.pending_track[slot];
      prev_track_step = p.pending_track_step[slot];
      do_track = (prev_track >= 0 && prev_track < p.slots && prev_track_step >= 0 && prev_track_step < prev_n);
      if (hw < prev_n) {
        const int64_t k_off = rawk_base + int64_t(hw) * kD + col8;
        float4 ok0, ok1;
        unpack_bf16x8(*reinterpret_cast<const uint4*>(p.rawk + k_off), ok0, ok1);
        const float inv_ok = rsqrtf(half_sum_all(dot4(ok0, ok0) + dot4(ok1, ok1)) + 1.0e-6f);
        *reinterpret_cast<float4*>(&sm.lazy3.old_k[hw][col8]) = scale_vec4(ok0, inv_ok);
        *reinterpret_cast<float4*>(&sm.lazy3.old_k[hw][col8 + 4]) = scale_vec4(ok1, inv_ok);

        const int64_t g_off = g_base + int64_t(hw) * kD + col8;
        const float4 og0 = *reinterpret_cast<const float4*>(p.g_ring + g_off);
        const float4 og1 = *reinterpret_cast<const float4*>(p.g_ring + g_off + 4);
        *reinterpret_cast<float4*>(&sm.lazy3.old_d[hw][col8]) =
            make_float4(__expf(og0.x), __expf(og0.y), __expf(og0.z), __expf(og0.w));
        *reinterpret_cast<float4*>(&sm.lazy3.old_d[hw][col8 + 4]) =
            make_float4(__expf(og1.x), __expf(og1.y), __expf(og1.z), __expf(og1.w));

        const int64_t v_off = rawv_base + int64_t(hw) * kD + col8;
        *reinterpret_cast<uint4*>(&sm.lazy3.old_v[hw][col8]) =
            *reinterpret_cast<const uint4*>(p.rawv + v_off);
        if (hl == 0) sm.lazy3.old_beta[hw] = p.beta_ring[beta_base + hw];
      }
    }
  }

  // Phase 1: load current step activations, normalize q/k, compute log-decay g
  // and exp(g), beta = sigmoid(b), and populate sm.u.p1 + sm_v + sm_beta.
  uint4 k_raw{}, v_raw{};
  float4 g0{}, g1{};
  float beta_val = 0.f;
  const bool active_step = (hw < seq_T);
  if (active_step) {
    const int64_t token = int64_t(tok_start) + hw;
    const BF16* q_ptr = p.q + token * p.qs + head * kD + col8;
    const BF16* k_ptr = p.k + token * p.ks + head * kD + col8;
    const BF16* a_ptr = p.a + token * p.as + head * kD + col8;
    const uint2 q_lo = *reinterpret_cast<const uint2*>(q_ptr);
    const uint2 q_hi = *reinterpret_cast<const uint2*>(q_ptr + 4);
    const uint2 k_lo = *reinterpret_cast<const uint2*>(k_ptr);
    const uint2 k_hi = *reinterpret_cast<const uint2*>(k_ptr + 4);
    const uint2 a_lo = *reinterpret_cast<const uint2*>(a_ptr);
    const uint2 a_hi = *reinterpret_cast<const uint2*>(a_ptr + 4);
    k_raw = make_uint4(k_lo.x, k_lo.y, k_hi.x, k_hi.y);
    v_raw = *reinterpret_cast<const uint4*>(p.v + token * p.vs + head * kD + col8);
    const float4 dt0 = *reinterpret_cast<const float4*>(p.dt + head * kD + col8);
    const float4 dt1 = *reinterpret_cast<const float4*>(p.dt + head * kD + col8 + 4);
    if (hl == 0) beta_val = sigmoid(float(p.b[token * p.bs + head]));

    float4 q0, q1, k0, k1, a0, a1;
    unpack_bf16x8(make_uint4(q_lo.x, q_lo.y, q_hi.x, q_hi.y), q0, q1);
    unpack_bf16x8(k_raw, k0, k1);
    unpack_bf16x8(make_uint4(a_lo.x, a_lo.y, a_hi.x, a_hi.y), a0, a1);
    const float inv_q = rsqrtf(half_sum_all(dot4(q0, q0) + dot4(q1, q1)) + 1.0e-6f) * 0.08838834764831844f;
    const float inv_k = rsqrtf(half_sum_all(dot4(k0, k0) + dot4(k1, k1)) + 1.0e-6f);
    const float4 qn0 = scale_vec4(q0, inv_q), qn1 = scale_vec4(q1, inv_q);
    const float4 kn0 = scale_vec4(k0, inv_k), kn1 = scale_vec4(k1, inv_k);
    g0 = make_float4(
        p.lower * sigmoid(exp_A * (a0.x + dt0.x)), p.lower * sigmoid(exp_A * (a0.y + dt0.y)),
        p.lower * sigmoid(exp_A * (a0.z + dt0.z)), p.lower * sigmoid(exp_A * (a0.w + dt0.w)));
    g1 = make_float4(
        p.lower * sigmoid(exp_A * (a1.x + dt1.x)), p.lower * sigmoid(exp_A * (a1.y + dt1.y)),
        p.lower * sigmoid(exp_A * (a1.z + dt1.z)), p.lower * sigmoid(exp_A * (a1.w + dt1.w)));
    const float4 dn0 = make_float4(__expf(g0.x), __expf(g0.y), __expf(g0.z), __expf(g0.w));
    const float4 dn1 = make_float4(__expf(g1.x), __expf(g1.y), __expf(g1.z), __expf(g1.w));
    *reinterpret_cast<float4*>(&sm.u.p1.sm_q[hw][col8]) = qn0;
    *reinterpret_cast<float4*>(&sm.u.p1.sm_q[hw][col8 + 4]) = qn1;
    *reinterpret_cast<float4*>(&sm.u.p1.sm_k[hw][col8]) = kn0;
    *reinterpret_cast<float4*>(&sm.u.p1.sm_k[hw][col8 + 4]) = kn1;
    *reinterpret_cast<float4*>(&sm.u.p1.sm_d[hw][col8]) = dn0;
    *reinterpret_cast<float4*>(&sm.u.p1.sm_d[hw][col8 + 4]) = dn1;
    *reinterpret_cast<uint4*>(&sm.sm_v[hw][col8]) = v_raw;
    if (hl == 0) sm.sm_beta[hw] = beta_val;

    if constexpr (!kLazyCommit) {
      if (valid_ring && hw < p.L) {
        const int64_t step_off = int64_t(hw) * kD + col8;
        ppu_common::st_u4_cs(p.rawv + rawv_base + step_off, v_raw);
        ppu_common::st_u4_cs(p.rawk + rawk_base + step_off, k_raw);
        ppu_common::st_f4_cs(p.g_ring + g_base + step_off, g0);
        ppu_common::st_f4_cs(p.g_ring + g_base + step_off + 4, g1);
        if (hl == 0) p.beta_ring[beta_base + hw] = beta_val;
      }
    }
  } else if (hw < kT) {
    // Padded steps past seq_T in ragged verify: neutral q=0, k=0, d=1, v=0, beta=0.
    const float4 zf = make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 of = make_float4(1.f, 1.f, 1.f, 1.f);
    *reinterpret_cast<float4*>(&sm.u.p1.sm_q[hw][col8]) = zf;
    *reinterpret_cast<float4*>(&sm.u.p1.sm_q[hw][col8 + 4]) = zf;
    *reinterpret_cast<float4*>(&sm.u.p1.sm_k[hw][col8]) = zf;
    *reinterpret_cast<float4*>(&sm.u.p1.sm_k[hw][col8 + 4]) = zf;
    *reinterpret_cast<float4*>(&sm.u.p1.sm_d[hw][col8]) = of;
    *reinterpret_cast<float4*>(&sm.u.p1.sm_d[hw][col8 + 4]) = of;
    *reinterpret_cast<uint4*>(&sm.sm_v[hw][col8]) = make_uint4(0u, 0u, 0u, 0u);
    if (hl == 0) sm.sm_beta[hw] = 0.f;
  }
  __syncthreads();

  // For lazy commit, write new raw-ring entries AFTER all Phase 0 old ring reads complete.
  if constexpr (kLazyCommit) {
    if (active_step && valid_ring && hw < p.L) {
      const int64_t step_off = int64_t(hw) * kD + col8;
      ppu_common::st_u4_cs(p.rawv + rawv_base + step_off, v_raw);
      ppu_common::st_u4_cs(p.rawk + rawk_base + step_off, k_raw);
      ppu_common::st_f4_cs(p.g_ring + g_base + step_off, g0);
      ppu_common::st_f4_cs(p.g_ring + g_base + step_off + 4, g1);
      if (hl == 0) p.beta_ring[beta_base + hw] = beta_val;
    }
  }

  // Phase 2b: Balanced 16-lane half-warp relative products M[t][s] (s<t) and N[t][s] (s<=t).
  {
    int s_idx = hw, t_start = hw + 1, t_end = kT - 1;
    bool do_diag = true, active = (hw < kT);
    if constexpr (kT == 5) {
      static constexpr int8_t kS[8] = {0, 1, 2, 3, 4, 0, 1, 0};
      static constexpr int8_t kT0[8] = {1, 2, 3, 4, 5, 3, 3, 5};
      static constexpr int8_t kT1[8] = {2, 2, 4, 4, 4, 4, 4, 4};
      s_idx = kS[hw];
      t_start = kT0[hw];
      t_end = kT1[hw];
      do_diag = (hw < 5);
      active = (hw < 7);
    }
    if (active) {
      float4 ks0 = *reinterpret_cast<const float4*>(&sm.u.p1.sm_k[s_idx][col8]);
      float4 ks1 = *reinterpret_cast<const float4*>(&sm.u.p1.sm_k[s_idx][col8 + 4]);
      if (do_diag) {
        const float4 qs0 = *reinterpret_cast<const float4*>(&sm.u.p1.sm_q[s_idx][col8]);
        const float4 qs1 = *reinterpret_cast<const float4*>(&sm.u.p1.sm_q[s_idx][col8 + 4]);
        const float n_ss = half_sum_all(dot4(ks0, qs0) + dot4(ks1, qs1));
        if (hl == 0) sm.sm_N[s_idx][s_idx] = n_ss;
      } else {
        for (int r = s_idx + 1; r < t_start; ++r) {
          mul_vec4(ks0, *reinterpret_cast<const float4*>(&sm.u.p1.sm_d[r][col8]));
          mul_vec4(ks1, *reinterpret_cast<const float4*>(&sm.u.p1.sm_d[r][col8 + 4]));
        }
      }
      for (int step = t_start; step <= t_end; ++step) {
        mul_vec4(ks0, *reinterpret_cast<const float4*>(&sm.u.p1.sm_d[step][col8]));
        mul_vec4(ks1, *reinterpret_cast<const float4*>(&sm.u.p1.sm_d[step][col8 + 4]));
        const float4 kt0 = *reinterpret_cast<const float4*>(&sm.u.p1.sm_k[step][col8]);
        const float4 kt1 = *reinterpret_cast<const float4*>(&sm.u.p1.sm_k[step][col8 + 4]);
        const float4 qt0 = *reinterpret_cast<const float4*>(&sm.u.p1.sm_q[step][col8]);
        const float4 qt1 = *reinterpret_cast<const float4*>(&sm.u.p1.sm_q[step][col8 + 4]);
        const float m_ts = half_sum_all(dot4(ks0, kt0) + dot4(ks1, kt1));
        const float n_ts = half_sum_all(dot4(ks0, qt0) + dot4(ks1, qt1));
        if (hl == 0) {
          sm.sm_M[step][s_idx] = m_ts;
          sm.sm_N[step][s_idx] = n_ts;
        }
      }
    }
  }

  // Phase 2a: 2x-packed BF16x2 split B = [P_t*k_t, P_t*q_t] (tid < 64 -> k, tid >= 64 -> q).
  {
    const bool is_q = (tid >= 64);
    const int j2 = (tid & 63) * 2, row_off = is_q ? kT : 0;
    float2 P = make_float2(1.0f, 1.0f);
    uint32_t hi_r[kT], lo_r[kT];
#pragma unroll
    for (int step = 0; step < kT; ++step) {
      const float2 d2 = *reinterpret_cast<const float2*>(&sm.u.p1.sm_d[step][j2]);
      P.x *= d2.x;
      P.y *= d2.y;
      const float2 x2 =
          *reinterpret_cast<const float2*>(is_q ? &sm.u.p1.sm_q[step][j2] : &sm.u.p1.sm_k[step][j2]);
      const float vx = x2.x * P.x, vy = x2.y * P.y;
      const BF16 hx = __float2bfloat16_rn(vx), hy = __float2bfloat16_rn(vy);
      hi_r[step] = pack_bf16x2(hx, hy);
      lo_r[step] = pack_bf16x2(
          __float2bfloat16_rn(vx - __bfloat162float(hx)), __float2bfloat16_rn(vy - __bfloat162float(hy)));
    }
    __syncthreads();
#pragma unroll
    for (int step = 0; step < kT; ++step) {
      *reinterpret_cast<uint32_t*>(&sm.u.p3.sm_B_hi[row_off + step][j2]) = hi_r[step];
      *reinterpret_cast<uint32_t*>(&sm.u.p3.sm_B_lo[row_off + step][j2]) = lo_r[step];
    }
  }
  __syncthreads();

  // Phase 3 & 4: Two sequential 16x128 tiles per warp (32 rows/warp -> all 128 rows).
  const int g = lane >> 2, t = lane & 3;
  constexpr int kSrcCount = (kT + 1) / 2;
  State* track_base =
      (kLazyCommit && do_track) ? (p.state + int64_t(prev_track) * p.state_slot + int64_t(head) * kD * kD) : nullptr;
  const float(*old_d_ptr)[kD] = nullptr;
  const float(*old_k_ptr)[kD] = nullptr;
  const BF16(*old_v_ptr)[kD] = nullptr;
  const float* old_beta_ptr = nullptr;
  if constexpr (kLazyCommit) {
    old_d_ptr = sm.lazy3.old_d;
    old_k_ptr = sm.lazy3.old_k;
    old_v_ptr = sm.lazy3.old_v;
    old_beta_ptr = sm.lazy3.old_beta;
  }

  for (int tile = 0; tile < 2; ++tile) {
    const int row_base = warp * 32 + tile * 16;
    float4 dk, dq;
    wy_gemm_16x128_128B<kT, State, kLazyCommit>(
        H_base + row_base * kD,
        track_base != nullptr ? (track_base + row_base * kD) : nullptr,
        sm.u.p3.sm_h[warp],
        sm.u.p3.sm_B_hi,
        sm.u.p3.sm_B_lo,
        old_d_ptr,
        old_k_ptr,
        old_v_ptr,
        old_beta_ptr,
        row_base,
        prev_n,
        do_track,
        prev_track_step,
        lane,
        dk,
        dq);

    float yk[kSrcCount * 2], yq[kSrcCount * 2];
    const int grp_base = g * 4;
#pragma unroll
    for (int src = 0; src < kSrcCount; ++src) {
      const int sl = grp_base + src;
      const float k0_r0 = __shfl_sync(0xffffffffu, dk.x, sl), k1_r0 = __shfl_sync(0xffffffffu, dk.y, sl);
      const float k0_r1 = __shfl_sync(0xffffffffu, dk.z, sl), k1_r1 = __shfl_sync(0xffffffffu, dk.w, sl);
      const float q0_r0 = __shfl_sync(0xffffffffu, dq.x, sl), q1_r0 = __shfl_sync(0xffffffffu, dq.y, sl);
      const float q0_r1 = __shfl_sync(0xffffffffu, dq.z, sl), q1_r1 = __shfl_sync(0xffffffffu, dq.w, sl);
      yk[2 * src] = (t == 0) ? k0_r0 : k0_r1;
      yk[2 * src + 1] = (t == 0) ? k1_r0 : k1_r1;
      yq[2 * src] = (t == 0) ? q0_r0 : q0_r1;
      yq[2 * src + 1] = (t == 0) ? q1_r0 : q1_r1;
    }

    // Reuse warp's sm_h (2,304 B >= kT * 32 B for kT <= 8) for coalesced uint4 out stores.
    BF16* sm_o = reinterpret_cast<BF16*>(&sm.u.p3.sm_h[warp][0][0]);
    __syncwarp();
    if (t < 2) {
      const int local_r = g + t * 8, row = row_base + local_r;
      float u[kT];
#pragma unroll
      for (int step = 0; step < kT; ++step) {
        float hk = yk[step];
#pragma unroll
        for (int s = 0; s < step; ++s)
          hk = __fmaf_rn(u[s], sm.sm_M[step][s], hk);
        const float u_val = (float(sm.sm_v[step][row]) - hk) * sm.sm_beta[step];
        u[step] = u_val;
        float hq = yq[step];
#pragma unroll
        for (int s = 0; s <= step; ++s)
          hq = __fmaf_rn(u[s], sm.sm_N[step][s], hq);
        sm_o[step * 16 + local_r] = BF16(hq);
      }
    }
    __syncwarp();
    if (lane < kT * 2) {
      const int step = lane >> 1, c8 = (lane & 1) * 8;
      if (!kRagged || step < seq_T) {
        *reinterpret_cast<uint4*>(
            p.out + (int64_t(tok_start + step) * p.H + head) * kD + row_base + c8) =
            *reinterpret_cast<const uint4*>(sm_o + step * 16 + c8);
      }
    }
    if (tile == 0) __syncwarp();
  }
}

struct CommitSmem {
  alignas(16) float sm_d[kCommitMaxFold][kD];
  alignas(16) float sm_k[kCommitMaxFold][kD];
  alignas(16) BF16 sm_v[kCommitMaxFold][64];
  alignas(16) float sm_beta[kCommitMaxFold];
};

// Exact raw-ring 64x128 tile fold for chunk [t_base, t_base + chunk_n) where
// chunk_n <= kCommitMaxFold (8). Matches kda_replayssm_exact_fold_kernel order:
// L2-norm rawk -> decay h *= exp(g) -> proj = sum(h * k_norm) -> u = beta*(v - proj)
// -> rank-1 h += u * k_norm -> optional track snapshot at (t_base + t) == track_step.
template <typename State, bool kTrack>
SGL_DEVICE void commit_tile_chunk(
    State* tile_mat,
    State* track_tile,
    const CommitParams<State>& p,
    int64_t rawv_base,
    int64_t rawk_base,
    int64_t g_base,
    int64_t beta_base,
    int row_offset,
    int t_base,
    int chunk_n,
    bool do_track,
    int track_step,
    int tid,
    CommitSmem& smem) {
  const int hw = tid >> 4, hl = tid & 15, col = hl * 8;
  if (hw < chunk_n) {
    const int step = t_base + hw;
    const int64_t k_off = rawk_base + int64_t(step) * kD + col;
    float4 k0, k1;
    unpack_bf16x8(*reinterpret_cast<const uint4*>(p.rawk + k_off), k0, k1);
    const float inv_k = rsqrtf(half_sum_all(dot4(k0, k0) + dot4(k1, k1)) + 1.0e-6f);
    *reinterpret_cast<float4*>(&smem.sm_k[hw][col]) = scale_vec4(k0, inv_k);
    *reinterpret_cast<float4*>(&smem.sm_k[hw][col + 4]) = scale_vec4(k1, inv_k);

    const int64_t g_off = g_base + int64_t(step) * kD + col;
    const float4 g0 = *reinterpret_cast<const float4*>(p.g_ring + g_off);
    const float4 g1 = *reinterpret_cast<const float4*>(p.g_ring + g_off + 4);
    *reinterpret_cast<float4*>(&smem.sm_d[hw][col]) =
        make_float4(__expf(g0.x), __expf(g0.y), __expf(g0.z), __expf(g0.w));
    *reinterpret_cast<float4*>(&smem.sm_d[hw][col + 4]) =
        make_float4(__expf(g1.x), __expf(g1.y), __expf(g1.z), __expf(g1.w));

    if (hl < 8) {
      const int64_t v_off = rawv_base + int64_t(step) * kD + row_offset + hl * 8;
      *reinterpret_cast<uint4*>(&smem.sm_v[hw][hl * 8]) =
          *reinterpret_cast<const uint4*>(p.rawv + v_off);
    }
    if (hl == 0) {
      smem.sm_beta[hw] = p.beta_ring[beta_base + step];
    }
  }
  __syncthreads();

  float4 hA0, hA1, hB0, hB1;
  load_state8<State>(tile_mat + hw * kD + col, hA0, hA1);
  load_state8<State>(tile_mat + (hw + 8) * kD + col, hB0, hB1);
#pragma unroll
  for (int row_base = 0; row_base < 64; row_base += 16) {
    const int rA = row_base + hw, rB = row_base + 8 + hw;
    float4 nA0{}, nA1{}, nB0{}, nB1{};
    if (row_base + 16 < 64) {
      load_state8<State>(tile_mat + (rA + 16) * kD + col, nA0, nA1);
      load_state8<State>(tile_mat + (rB + 16) * kD + col, nB0, nB1);
    }
    for (int t = 0; t < chunk_n; ++t) {
      const float4 d0 = *reinterpret_cast<const float4*>(smem.sm_d[t] + col);
      const float4 d1 = *reinterpret_cast<const float4*>(smem.sm_d[t] + col + 4);
      const float4 k0 = *reinterpret_cast<const float4*>(smem.sm_k[t] + col);
      const float4 k1 = *reinterpret_cast<const float4*>(smem.sm_k[t] + col + 4);
      mul_vec4(hA0, d0);
      mul_vec4(hA1, d1);
      mul_vec4(hB0, d0);
      mul_vec4(hB1, d1);
      const float projA = half_sum_all(dot4(hA0, k0) + dot4(hA1, k1));
      const float projB = half_sum_all(dot4(hB0, k0) + dot4(hB1, k1));
      const float beta_t = smem.sm_beta[t];
      const float uA = beta_t * (float(smem.sm_v[t][rA]) - projA);
      const float uB = beta_t * (float(smem.sm_v[t][rB]) - projB);
      fma_vec4(hA0, k0, uA);
      fma_vec4(hA1, k1, uA);
      fma_vec4(hB0, k0, uB);
      fma_vec4(hB1, k1, uB);
      if constexpr (kTrack) {
        if (do_track && (t_base + t) == track_step) {
          save_state8_cs<State>(track_tile + rA * kD + col, hA0, hA1);
          save_state8_cs<State>(track_tile + rB * kD + col, hB0, hB1);
        }
      }
    }
    save_state8<State>(tile_mat + rA * kD + col, hA0, hA1);
    save_state8<State>(tile_mat + rB * kD + col, hB0, hB1);
    if (row_base + 16 < 64) {
      hA0 = nA0;
      hA1 = nA1;
      hB0 = nB0;
      hB1 = nB1;
    }
  }
}

template <typename State, bool kTrack>
SGL_DEVICE void commit_tile_dispatch(
    const CommitParams<State>& p,
    int layer,
    int slot,
    int ring_slot,
    int head,
    int tile,
    int n,
    int track,
    int track_step,
    int tid,
    CommitSmem& smem) {
  const int row_offset = tile * 64;
  const int head_k = head / (p.HV / p.HK);
  const int64_t state_base = int64_t(layer) * p.state_layer + int64_t(slot) * p.state_slot + int64_t(head) * kD * kD;
  const int64_t rawv_base = int64_t(layer) * p.rawv_layer + int64_t(ring_slot) * p.rawv_slot + int64_t(head) * p.L * kD;
  const int64_t rawk_base =
      int64_t(layer) * p.rawk_layer + int64_t(ring_slot) * p.rawk_slot + int64_t(head_k) * p.L * kD;
  const int64_t g_base = int64_t(layer) * p.g_layer + int64_t(ring_slot) * p.g_slot + int64_t(head) * p.L * kD;
  const int64_t beta_base = int64_t(layer) * p.beta_layer + int64_t(ring_slot) * p.beta_slot + int64_t(head) * p.L;
  State* tile_mat = p.state + state_base + row_offset * kD;
  const bool do_track =
      kTrack && (track > p.null_block_id && track < p.slots && track_step >= 0 && track_step < n);
  State* track_tile = do_track
      ? (p.state + int64_t(layer) * p.state_layer + int64_t(track) * p.state_slot + int64_t(head) * kD * kD +
         row_offset * kD)
      : nullptr;
  for (int t_base = 0; t_base < n; t_base += kCommitMaxFold) {
    const int chunk_n = (n - t_base < kCommitMaxFold) ? (n - t_base) : kCommitMaxFold;
    commit_tile_chunk<State, kTrack>(
        tile_mat, track_tile, p, rawv_base, rawk_base, g_base, beta_base, row_offset, t_base, chunk_n, do_track,
        track_step, tid, smem);
    if (t_base + kCommitMaxFold < n) __syncthreads();
  }
}

template <typename State, bool kTrack>
__global__ __launch_bounds__(128) void commit_kernel(CommitParams<State> p) {
  const int layer = blockIdx.y, tile = blockIdx.x & 1, bh = blockIdx.x >> 1;
  const int batch = bh / p.HV, head = bh % p.HV;
  const int slot = p.indices[batch];
  if (slot <= p.null_block_id || slot >= p.slots) return;
  const int ring_slot = (p.ring_indices != nullptr) ? p.ring_indices[batch] : slot;
  if (ring_slot < 0 || ring_slot >= p.ring_slots) return;
  int n = p.accepts[batch];
  if (n <= 0) return;
  if (n > p.L) n = p.L;
  const int track = kTrack ? p.track_indices[batch] : -1;
  const int track_step = kTrack ? p.track_steps[batch] : -1;
  __shared__ CommitSmem smem;
  commit_tile_dispatch<State, kTrack>(p, layer, slot, ring_slot, head, tile, n, track, track_step, threadIdx.x, smem);
}

// Record per-slot pending accepted prefix lengths for fused lazy-commit.
__global__ __launch_bounds__(128) void record_pending_commit_kernel(
    int32_t* __restrict__ pending_accept,
    int32_t* __restrict__ pending_track,
    int32_t* __restrict__ pending_track_step,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ accepts,
    const int32_t* __restrict__ track_indices,
    const int32_t* __restrict__ track_steps,
    int32_t B,
    int32_t slots,
    int32_t max_steps) {
  const int b = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  if (b >= B) return;
  const int slot = indices[b];
  if (slot < 0 || slot >= slots) return;
  int n = accepts[b];
  if (n > max_steps) n = max_steps;
  pending_accept[slot] = n > 0 ? n : 0;
  if (track_indices != nullptr && track_steps != nullptr) {
    const int tr = track_indices[b], ts = track_steps[b];
    pending_track[slot] = (tr >= 0 && tr < slots) ? tr : -1;
    pending_track_step[slot] = (tr >= 0 && tr < slots) ? ts : -1;
  } else {
    pending_track[slot] = -1;
    pending_track_step[slot] = -1;
  }
}

// Single-CTA GPU-only compaction of pending slots (all or selective slots
// touching target_slots[0..K-1]), resetting matched entries to (0, -1, -1).
template <bool kSelective>
__global__ __launch_bounds__(256) void compact_pending_slots_kernel(
    int32_t* __restrict__ pending_accept,
    int32_t* __restrict__ pending_track,
    int32_t* __restrict__ pending_track_step,
    const int32_t* __restrict__ target_slots,
    int32_t K,
    int32_t* __restrict__ compact_slots,
    int32_t* __restrict__ compact_accepts,
    int32_t* __restrict__ compact_tracks,
    int32_t* __restrict__ compact_track_steps,
    int32_t* __restrict__ compact_count,
    int32_t slots) {
  __shared__ int32_t sm_targets[kSelective ? kMaxSelectedFlushSlots : 1];
  __shared__ int32_t sm_k_valid;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    *compact_count = 0;
    if constexpr (kSelective) sm_k_valid = 0;
  }
  __syncthreads();
  int k_valid = 0;
  if constexpr (kSelective) {
    if (tid < K) {
      const int32_t t = target_slots[tid];
      if (t >= 0 && t < slots) sm_targets[atomicAdd(&sm_k_valid, 1)] = t;
    }
    __syncthreads();
    k_valid = sm_k_valid;
    if (k_valid <= 0) return;
  }
  for (int s = tid; s < slots; s += 256) {
    const int n = pending_accept[s];
    if (n <= 0) continue;
    const int tr = pending_track[s];
    if constexpr (kSelective) {
      bool matched = false;
      for (int i = 0; i < k_valid; ++i) {
        const int tgt = sm_targets[i];
        if (s == tgt || (tr >= 0 && tr == tgt)) {
          matched = true;
          break;
        }
      }
      if (!matched) continue;
    }
    const int idx = atomicAdd(compact_count, 1);
    compact_slots[idx] = s;
    compact_accepts[idx] = n;
    compact_tracks[idx] = tr;
    compact_track_steps[idx] = pending_track_step[s];
    pending_accept[s] = 0;
    pending_track[s] = -1;
    pending_track_step[s] = -1;
  }
}

// GPU-only persistent flush kernel: reads device-side active count produced by
// compact_pending_slots_kernel (zero CPU sync) and commits every matched slot.
template <typename State>
__global__ __launch_bounds__(128) void flush_compact_commit_kernel(CommitParams<State> p) {
  const int B_act = *p.compact_count;
  if (B_act <= 0) return;
  const int total_bh2 = B_act * p.HV * 2, total_tasks = total_bh2 * p.Layers;
  __shared__ CommitSmem smem;
  for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x)) {
    const int layer = task / total_bh2, bx = task - layer * total_bh2;
    const int tile = bx & 1, bh = bx >> 1, batch = bh / p.HV, head = bh - batch * p.HV;
    const int slot = p.indices[batch];
    int n = p.accepts[batch];
    if (slot < 0 || slot >= p.slots || slot >= p.ring_slots || n <= 0) continue;
    if (n > p.L) n = p.L;
    commit_tile_dispatch<State, true>(
        p, layer, slot, slot, head, tile, n, p.track_indices[batch], p.track_steps[batch], threadIdx.x, smem);
    __syncthreads();
  }
}

inline void validate_commit_state_and_raw_ring(
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView rawv,
    tvm::ffi::TensorView rawk,
    tvm::ffi::TensorView g_ring,
    tvm::ffi::TensorView beta_ring,
    host::SymbolicDevice& device,
    host::SymbolicSize& Layers,
    host::SymbolicSize& S,
    host::SymbolicSize& R,
    host::SymbolicSize& HV,
    host::SymbolicSize& HK,
    host::SymbolicSize& L) {
  using namespace host;
  auto st_l = SymbolicSize{"st_l"}, st_s = SymbolicSize{"st_s"};
  auto rv_l = SymbolicSize{"rv_l"}, rv_s = SymbolicSize{"rv_s"}, rv_h = SymbolicSize{"rv_h"};
  auto rk_l = SymbolicSize{"rk_l"}, rk_s = SymbolicSize{"rk_s"};
  auto g_l = SymbolicSize{"g_l"}, g_s = SymbolicSize{"g_s"};
  auto b_l = SymbolicSize{"b_l"}, b_s = SymbolicSize{"b_s"};
  TensorMatcher({Layers, S, HV, 128, 128})
      .with_dtype<bf16_t, float>()
      .with_device(device)
      .with_strides({st_l, st_s, 128 * 128, 128, 1})
      .verify(state);
  TensorMatcher({Layers, R, HV, L, 128})
      .with_dtype<bf16_t>()
      .with_device(device)
      .with_strides({rv_l, rv_s, rv_h, 128, 1})
      .verify(rawv);
  CHECK_HOST(L.unwrap() > 0) << "KDA raw-ring commit requires positive ring_len";
  const int64_t l_val = L.unwrap();
  const int64_t head_stride = l_val * 128;
  CHECK_HOST(HV.unwrap() == 1 || rv_h.unwrap() == head_stride)
      << "KDA rawv head stride must equal ring_len * 128";
  TensorMatcher({Layers, R, HK, L, 128})
      .with_dtype<bf16_t>()
      .with_device(device)
      .with_strides({rk_l, rk_s, head_stride, 128, 1})
      .verify(rawk);
  TensorMatcher({Layers, R, HV, L, 128})
      .with_dtype<float>()
      .with_device(device)
      .with_strides({g_l, g_s, head_stride, 128, 1})
      .verify(g_ring);
  TensorMatcher({Layers, R, HV, L})
      .with_dtype<float>()
      .with_device(device)
      .with_strides({b_l, b_s, l_val, 1})
      .verify(beta_ring);
  CHECK_HOST(HV.unwrap() > 0 && HK.unwrap() > 0 && HV.unwrap() % HK.unwrap() == 0 && L.unwrap() > 0)
      << "KDA raw-ring commit requires positive HV divisible by HK and positive ring_len";
  const uint64_t elem_bytes = is_type<bf16_t>(state.dtype()) ? 2ull : 4ull;
  CHECK_HOST(
      reinterpret_cast<uintptr_t>(state.data_ptr()) % 16 == 0 &&
      (static_cast<uint64_t>(state.stride(0)) * elem_bytes) % 16ull == 0ull &&
      (static_cast<uint64_t>(state.stride(1)) * elem_bytes) % 16ull == 0ull)
      << "KDA state must be 16-byte aligned";
  for (const auto& [tensor, bpe] : {std::pair{rawv, 2ull}, std::pair{rawk, 2ull}, std::pair{g_ring, 4ull}}) {
    CHECK_HOST(
        reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0 &&
        (static_cast<uint64_t>(tensor.stride(0)) * bpe) % 16ull == 0ull &&
        (static_cast<uint64_t>(tensor.stride(1)) * bpe) % 16ull == 0ull)
        << "KDA raw-ring vector buffers must be 16-byte aligned";
  }
}

template <typename State>
inline CommitParams<State> make_commit_params(
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView rawv,
    tvm::ffi::TensorView rawk,
    tvm::ffi::TensorView g_ring,
    tvm::ffi::TensorView beta_ring,
    const int32_t* indices,
    const int32_t* ring_indices,
    const int32_t* accepts,
    const int32_t* tracks,
    const int32_t* steps,
    const int32_t* compact_count,
    int32_t layers,
    int32_t hv,
    int32_t hk,
    int32_t ring_len,
    int32_t slots,
    int32_t ring_slots,
    int32_t null_block_id) {
  return {
      static_cast<State*>(state.data_ptr()),
      static_cast<const BF16*>(rawv.data_ptr()),
      static_cast<const BF16*>(rawk.data_ptr()),
      static_cast<const float*>(g_ring.data_ptr()),
      static_cast<const float*>(beta_ring.data_ptr()),
      indices,
      ring_indices,
      accepts,
      tracks,
      steps,
      compact_count,
      layers,
      hv,
      hk,
      ring_len,
      slots,
      ring_slots,
      null_block_id,
      int64_t(state.stride(0)),
      int64_t(state.stride(1)),
      int64_t(rawv.stride(0)),
      int64_t(rawv.stride(1)),
      int64_t(rawk.stride(0)),
      int64_t(rawk.stride(1)),
      int64_t(g_ring.stride(0)),
      int64_t(g_ring.stride(1)),
      int64_t(beta_ring.stride(0)),
      int64_t(beta_ring.stride(1)),
  };
}

inline bool validate_optional_tracks(
    const tvm::ffi::Optional<tvm::ffi::TensorView>& track_indices,
    const tvm::ffi::Optional<tvm::ffi::TensorView>& track_steps,
    host::SymbolicSize& B,
    host::SymbolicDevice& device,
    const int32_t*& ti,
    const int32_t*& ts) {
  using namespace host;
  const bool has_track = track_indices.has_value();
  CHECK_HOST(has_track == track_steps.has_value()) << "track tensors must be paired";
  if (has_track) {
    TensorMatcher({B})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(track_indices.value())
        .verify(track_steps.value());
    ti = static_cast<const int32_t*>(track_indices.value().data_ptr());
    ts = static_cast<const int32_t*>(track_steps.value().data_ptr());
  }
  return has_track;
}
}  // namespace replay_ppu

/// Exact split-BF16 TC-WY KDA verify writing v1.0.1's 4 raw-ring tensors
/// (BF16/FP32 state, optional ring_indices, ragged query_start_loc, lazy commit).
void replay_verify(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView b,
    tvm::ffi::TensorView A,
    tvm::ffi::TensorView dt,
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView rawv,
    tvm::ffi::TensorView rawk,
    tvm::ffi::TensorView g_ring,
    tvm::ffi::TensorView beta_ring,
    tvm::ffi::TensorView out,
    double lower,
    int64_t draft_token_num,
    const tvm::ffi::Optional<tvm::ffi::TensorView> ring_indices,
    const tvm::ffi::Optional<tvm::ffi::TensorView> query_start_loc,
    const tvm::ffi::Optional<tvm::ffi::TensorView> pending_accept,
    const tvm::ffi::Optional<tvm::ffi::TensorView> pending_track,
    const tvm::ffi::Optional<tvm::ffi::TensorView> pending_track_step) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto B = SymbolicSize{"batch"}, N = SymbolicSize{"tokens"}, H = SymbolicSize{"heads"};
  auto S = SymbolicSize{"slots"}, R = SymbolicSize{"ring_slots"}, L = SymbolicSize{"ring_len"};
  auto q0 = SymbolicSize{"q0"}, q1 = SymbolicSize{"q1"}, k0 = SymbolicSize{"k0"}, k1 = SymbolicSize{"k1"};
  auto v0 = SymbolicSize{"v0"}, v1 = SymbolicSize{"v1"}, a0 = SymbolicSize{"a0"}, a1 = SymbolicSize{"a1"};
  auto b0 = SymbolicSize{"b0"}, b1 = SymbolicSize{"b1"};
  auto st0 = SymbolicSize{"st0"}, rv0 = SymbolicSize{"rv0"}, rv_h = SymbolicSize{"rv_h"};
  auto rk0 = SymbolicSize{"rk0"}, g0 = SymbolicSize{"g0"}, bt0 = SymbolicSize{"bt0"};
  TensorMatcher({1, N, H, 128}).with_dtype<bf16_t>().with_device(device).with_strides({q0, q1, 128, 1}).verify(q);
  TensorMatcher({1, N, H, 128}).with_dtype<bf16_t>().with_device(device).with_strides({k0, k1, 128, 1}).verify(k);
  TensorMatcher({1, N, H, 128}).with_dtype<bf16_t>().with_device(device).with_strides({v0, v1, 128, 1}).verify(v);
  TensorMatcher({1, N, H, 128}).with_dtype<bf16_t>().with_device(device).with_strides({a0, a1, 128, 1}).verify(a);
  TensorMatcher({1, N, H}).with_dtype<bf16_t>().with_device(device).with_strides({b0, b1, 1}).verify(b);
  TensorMatcher({H}).with_dtype<float>().with_device(device).verify(A);
  TensorMatcher({H, 128}).with_dtype<float>().with_device(device).verify(dt);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(indices);
  TensorMatcher({S, H, 128, 128})
      .with_dtype<bf16_t, float>()
      .with_device(device)
      .with_strides({st0, 128 * 128, 128, 1})
      .verify(state);
  TensorMatcher({R, H, L, 128})
      .with_dtype<bf16_t>()
      .with_device(device)
      .with_strides({rv0, rv_h, 128, 1})
      .verify(rawv);
  CHECK_HOST(H.unwrap() > 0 && L.unwrap() > 0) << "KDA verify requires positive heads and ring_len";
  const int64_t l_val = L.unwrap();
  const int64_t head_stride = l_val * 128;
  CHECK_HOST(H.unwrap() == 1 || rv_h.unwrap() == head_stride)
      << "KDA rawv head stride must equal ring_len * 128";
  TensorMatcher({R, H, L, 128})
      .with_dtype<bf16_t>()
      .with_device(device)
      .with_strides({rk0, head_stride, 128, 1})
      .verify(rawk);
  TensorMatcher({R, H, L, 128})
      .with_dtype<float>()
      .with_device(device)
      .with_strides({g0, head_stride, 128, 1})
      .verify(g_ring);
  TensorMatcher({R, H, L})
      .with_dtype<float>()
      .with_device(device)
      .with_strides({bt0, l_val, 1})
      .verify(beta_ring);
  TensorMatcher({1, N, H, 128}).with_dtype<bf16_t>().with_device(device).verify(out);

  const int32_t* ring_idx_ptr = nullptr;
  if (ring_indices.has_value()) {
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(ring_indices.value());
    ring_idx_ptr = static_cast<const int32_t*>(ring_indices.value().data_ptr());
  }

  const bool is_ragged = query_start_loc.has_value();
  const int32_t* qsl_ptr = nullptr;
  if (is_ragged) {
    TensorMatcher({B.unwrap() + 1}).with_dtype<int32_t>().with_device(device).verify(query_start_loc.value());
    qsl_ptr = static_cast<const int32_t*>(query_start_loc.value().data_ptr());
  }

  const bool lazy_commit = pending_accept.has_value();
  CHECK_HOST(lazy_commit == pending_track.has_value() && lazy_commit == pending_track_step.has_value())
      << "pending lazy-commit tables must all be provided together";
  if (lazy_commit) {
    CHECK_HOST(!is_ragged && !ring_indices.has_value())
        << "fused lazy-commit requires dense slot-indexed verify";
    CHECK_HOST(R.unwrap() == S.unwrap()) << "fused lazy-commit requires ring_slots == slots";
    TensorMatcher({S})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(pending_accept.value())
        .verify(pending_track.value())
        .verify(pending_track_step.value());
  }
  if (B.unwrap() == 0) return;
  CHECK_HOST(B.unwrap() <= INT32_MAX / H.unwrap()) << "KDA verify grid B * H exceeds INT32_MAX";

  int64_t T64 = draft_token_num;
  if (!is_ragged) {
    CHECK_HOST(N.unwrap() % B.unwrap() == 0) << "dense chains required when query_start_loc is omitted";
    T64 = N.unwrap() / B.unwrap();
  }
  CHECK_HOST(T64 >= 1 && T64 <= 8 && T64 <= L.unwrap())
      << "TC-WY verify requires 1 <= draft_token_num <= min(8, ring_len)";

  for (const auto tensor : {q, k, v, a}) {
    CHECK_HOST(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 8 == 0 && tensor.stride(1) % 4 == 0)
        << "KDA activation views must be 8-byte aligned";
  }
  CHECK_HOST(reinterpret_cast<uintptr_t>(v.data_ptr()) % 16 == 0 && v.stride(1) % 8 == 0)
      << "KDA v activation view must be 16-byte aligned for uint4 loads";
  const uint64_t st_bpe = is_type<bf16_t>(state.dtype()) ? 2ull : 4ull;
  CHECK_HOST(
      reinterpret_cast<uintptr_t>(state.data_ptr()) % 16 == 0 &&
      (static_cast<uint64_t>(state.stride(0)) * st_bpe) % 16ull == 0ull)
      << "KDA state must be 16-byte aligned";
  for (const auto tensor : {dt, out}) {
    CHECK_HOST(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0)
        << "KDA dt/out buffers must be 16-byte aligned";
  }
  for (const auto& [tensor, bpe] : {std::pair{rawv, 2ull}, std::pair{rawk, 2ull}, std::pair{g_ring, 4ull}}) {
    CHECK_HOST(
        reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0 &&
        (static_cast<uint64_t>(tensor.stride(0)) * bpe) % 16ull == 0ull)
        << "KDA raw-ring vector buffers must be 16-byte aligned";
  }

  const dim3 grid(static_cast<uint32_t>(B.unwrap() * H.unwrap())), block(128);
  auto launch = [&]<typename State>() {
    auto p = replay_ppu::VerifyParams<State>{
        static_cast<const bf16_t*>(q.data_ptr()),
        static_cast<const bf16_t*>(k.data_ptr()),
        static_cast<const bf16_t*>(v.data_ptr()),
        static_cast<const bf16_t*>(a.data_ptr()),
        static_cast<const bf16_t*>(b.data_ptr()),
        static_cast<const float*>(A.data_ptr()),
        static_cast<const float*>(dt.data_ptr()),
        static_cast<State*>(state.data_ptr()),
        static_cast<const int32_t*>(indices.data_ptr()),
        ring_idx_ptr,
        qsl_ptr,
        static_cast<bf16_t*>(rawv.data_ptr()),
        static_cast<bf16_t*>(rawk.data_ptr()),
        static_cast<float*>(g_ring.data_ptr()),
        static_cast<float*>(beta_ring.data_ptr()),
        static_cast<bf16_t*>(out.data_ptr()),
        lazy_commit ? static_cast<const int32_t*>(pending_accept.value().data_ptr()) : nullptr,
        lazy_commit ? static_cast<const int32_t*>(pending_track.value().data_ptr()) : nullptr,
        lazy_commit ? static_cast<const int32_t*>(pending_track_step.value().data_ptr()) : nullptr,
        int32_t(H.unwrap()),
        int32_t(T64),
        int32_t(L.unwrap()),
        int32_t(S.unwrap()),
        int32_t(R.unwrap()),
        int32_t(N.unwrap()),
        q1.unwrap(),
        k1.unwrap(),
        v1.unwrap(),
        a1.unwrap(),
        b1.unwrap(),
        st0.unwrap(),
        rv0.unwrap(),
        rk0.unwrap(),
        g0.unwrap(),
        bt0.unwrap(),
        float(lower),
    };
#define LAUNCH_WY_T(KT)                                                                                               \
  case KT:                                                                                                            \
    if (is_ragged) {                                                                                                  \
      LaunchKernel(grid, block, device.unwrap())(replay_ppu::verify_tc_wy_kernel<KT, State, false, true>, p);         \
    } else if (lazy_commit) {                                                                                         \
      LaunchKernel(grid, block, device.unwrap())(replay_ppu::verify_tc_wy_kernel<KT, State, true, false>, p);         \
    } else {                                                                                                          \
      LaunchKernel(grid, block, device.unwrap())(replay_ppu::verify_tc_wy_kernel<KT, State, false, false>, p);        \
    }                                                                                                                 \
    return
    switch (static_cast<int>(T64)) {
      LAUNCH_WY_T(1);
      LAUNCH_WY_T(2);
      LAUNCH_WY_T(3);
      LAUNCH_WY_T(4);
      LAUNCH_WY_T(5);
      LAUNCH_WY_T(6);
      LAUNCH_WY_T(7);
      LAUNCH_WY_T(8);
      default:
        break;
    }
#undef LAUNCH_WY_T
  };
  if (is_type<bf16_t>(state.dtype())) {
    launch.operator()<bf16_t>();
  } else {
    launch.operator()<float>();
  }
}

/// Exact raw-ring accepted-prefix fold (and optional prefix-cache crossing
/// snapshots) across all KDA layers.
void replay_commit(
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView rawv,
    tvm::ffi::TensorView rawk,
    tvm::ffi::TensorView g_ring,
    tvm::ffi::TensorView beta_ring,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView accepts,
    const tvm::ffi::Optional<tvm::ffi::TensorView> track_indices,
    const tvm::ffi::Optional<tvm::ffi::TensorView> track_steps,
    const tvm::ffi::Optional<tvm::ffi::TensorView> ring_indices,
    int64_t null_block_id) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto Layers = SymbolicSize{"layers"}, S = SymbolicSize{"slots"}, R = SymbolicSize{"ring_slots"};
  auto HV = SymbolicSize{"hv"}, HK = SymbolicSize{"hk"}, L = SymbolicSize{"ring_len"}, B = SymbolicSize{"batch"};
  replay_ppu::validate_commit_state_and_raw_ring(state, rawv, rawk, g_ring, beta_ring, device, Layers, S, R, HV, HK, L);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(indices).verify(accepts);
  const int32_t *ti = nullptr, *ts = nullptr, *ri = nullptr;
  const bool has_track = replay_ppu::validate_optional_tracks(track_indices, track_steps, B, device, ti, ts);
  if (ring_indices.has_value()) {
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(ring_indices.value());
    ri = static_cast<const int32_t*>(ring_indices.value().data_ptr());
  }
  if (B.unwrap() == 0 || Layers.unwrap() == 0) return;
  const dim3 grid(static_cast<uint32_t>(B.unwrap() * HV.unwrap() * 2), static_cast<uint32_t>(Layers.unwrap()));
  auto launch = [&]<typename State>() {
    auto p = replay_ppu::make_commit_params<State>(
        state,
        rawv,
        rawk,
        g_ring,
        beta_ring,
        static_cast<const int32_t*>(indices.data_ptr()),
        ri,
        static_cast<const int32_t*>(accepts.data_ptr()),
        ti,
        ts,
        nullptr,
        int32_t(Layers.unwrap()),
        int32_t(HV.unwrap()),
        int32_t(HK.unwrap()),
        int32_t(L.unwrap()),
        int32_t(S.unwrap()),
        int32_t(R.unwrap()),
        int32_t(null_block_id));
    LaunchKernel(grid, dim3(128), device.unwrap())(
        has_track ? replay_ppu::commit_kernel<State, true> : replay_ppu::commit_kernel<State, false>, p);
  };
  if (is_type<bf16_t>(state.dtype())) {
    launch.operator()<bf16_t>();
  } else {
    launch.operator()<float>();
  }
}

/// Record pending accepted prefix lengths (and optional crossing track info).
void replay_record_pending(
    tvm::ffi::TensorView pending_accept,
    tvm::ffi::TensorView pending_track,
    tvm::ffi::TensorView pending_track_step,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView accepts,
    const tvm::ffi::Optional<tvm::ffi::TensorView> track_indices,
    const tvm::ffi::Optional<tvm::ffi::TensorView> track_steps,
    int64_t max_steps) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto S = SymbolicSize{"slots"}, B = SymbolicSize{"batch"};
  TensorMatcher({S})
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(pending_accept)
      .verify(pending_track)
      .verify(pending_track_step);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(indices).verify(accepts);
  const int32_t *ti = nullptr, *ts = nullptr;
  replay_ppu::validate_optional_tracks(track_indices, track_steps, B, device, ti, ts);
  CHECK_HOST(max_steps > 0 && max_steps <= replay_ppu::kCommitMaxFold)
      << "invalid max_steps for lazy commit (expected 1..8)";
  if (B.unwrap() == 0) return;
  LaunchKernel(dim3(static_cast<uint32_t>((B.unwrap() + 127) / 128)), dim3(128), device.unwrap())(
      replay_ppu::record_pending_commit_kernel,
      static_cast<int32_t*>(pending_accept.data_ptr()),
      static_cast<int32_t*>(pending_track.data_ptr()),
      static_cast<int32_t*>(pending_track_step.data_ptr()),
      static_cast<const int32_t*>(indices.data_ptr()),
      static_cast<const int32_t*>(accepts.data_ptr()),
      ti,
      ts,
      static_cast<int32_t>(B.unwrap()),
      static_cast<int32_t>(S.unwrap()),
      static_cast<int32_t>(max_steps));
}

/// GPU-only zero-sync flush of all pending lazy-commit slots (or only those
/// touching `target_slots` when provided) across all layers using v1.0.1 raw rings.
void replay_flush_pending(
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView rawv,
    tvm::ffi::TensorView rawk,
    tvm::ffi::TensorView g_ring,
    tvm::ffi::TensorView beta_ring,
    tvm::ffi::TensorView pending_accept,
    tvm::ffi::TensorView pending_track,
    tvm::ffi::TensorView pending_track_step,
    const tvm::ffi::Optional<tvm::ffi::TensorView> target_slots,
    tvm::ffi::TensorView compact_slots,
    tvm::ffi::TensorView compact_accepts,
    tvm::ffi::TensorView compact_tracks,
    tvm::ffi::TensorView compact_track_steps,
    tvm::ffi::TensorView compact_count) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto Layers = SymbolicSize{"layers"}, S = SymbolicSize{"slots"}, R = SymbolicSize{"ring_slots"};
  auto HV = SymbolicSize{"hv"}, HK = SymbolicSize{"hk"}, L = SymbolicSize{"ring_len"};
  replay_ppu::validate_commit_state_and_raw_ring(state, rawv, rawk, g_ring, beta_ring, device, Layers, S, R, HV, HK, L);
  CHECK_HOST(R.unwrap() == S.unwrap()) << "lazy-commit flush requires slot-indexed ring (ring_slots == slots)";
  TensorMatcher({S})
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(pending_accept)
      .verify(pending_track)
      .verify(pending_track_step)
      .verify(compact_slots)
      .verify(compact_accepts)
      .verify(compact_tracks)
      .verify(compact_track_steps);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(compact_count);

  const bool selective = target_slots.has_value();
  int64_t K_val = 0;
  const int32_t* tgt_ptr = nullptr;
  if (selective) {
    auto K = SymbolicSize{"target_count"};
    TensorMatcher({K}).with_dtype<int32_t>().with_device(device).verify(target_slots.value());
    K_val = K.unwrap();
    CHECK_HOST(K_val <= replay_ppu::kMaxSelectedFlushSlots)
        << "selective lazy-commit flush requires target_slots.numel() <= 256";
    tgt_ptr = static_cast<const int32_t*>(target_slots.value().data_ptr());
  }
  if (Layers.unwrap() == 0 || S.unwrap() == 0 || (selective && K_val == 0)) return;

  LaunchKernel(dim3(1u), dim3(256u), device.unwrap())(
      selective ? replay_ppu::compact_pending_slots_kernel<true> : replay_ppu::compact_pending_slots_kernel<false>,
      static_cast<int32_t*>(pending_accept.data_ptr()),
      static_cast<int32_t*>(pending_track.data_ptr()),
      static_cast<int32_t*>(pending_track_step.data_ptr()),
      tgt_ptr,
      static_cast<int32_t>(K_val),
      static_cast<int32_t*>(compact_slots.data_ptr()),
      static_cast<int32_t*>(compact_accepts.data_ptr()),
      static_cast<int32_t*>(compact_tracks.data_ptr()),
      static_cast<int32_t*>(compact_track_steps.data_ptr()),
      static_cast<int32_t*>(compact_count.data_ptr()),
      static_cast<int32_t>(S.unwrap()));

  constexpr uint32_t kFlushCtas = 1024u;
  auto launch = [&]<typename State>() {
    auto p = replay_ppu::make_commit_params<State>(
        state,
        rawv,
        rawk,
        g_ring,
        beta_ring,
        static_cast<const int32_t*>(compact_slots.data_ptr()),
        nullptr,
        static_cast<const int32_t*>(compact_accepts.data_ptr()),
        static_cast<const int32_t*>(compact_tracks.data_ptr()),
        static_cast<const int32_t*>(compact_track_steps.data_ptr()),
        static_cast<const int32_t*>(compact_count.data_ptr()),
        int32_t(Layers.unwrap()),
        int32_t(HV.unwrap()),
        int32_t(HK.unwrap()),
        int32_t(L.unwrap()),
        int32_t(S.unwrap()),
        int32_t(R.unwrap()),
        -1);
    LaunchKernel(dim3(kFlushCtas), dim3(128u), device.unwrap())(replay_ppu::flush_compact_commit_kernel<State>, p);
  };
  if (is_type<bf16_t>(state.dtype())) {
    launch.operator()<bf16_t>();
  } else {
    launch.operator()<float>();
  }
}
}  // namespace sglang
#endif  // !USE_ROCM
