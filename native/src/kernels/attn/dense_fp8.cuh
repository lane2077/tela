#pragma once

#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/phases.h"
#include "kernels/attn/rows.cuh"
#include "kernels/common/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tela::attn::detail {

inline constexpr int k_bytes = tile * head_dim;
inline constexpr float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;

struct DenseParams {
  Source src;
  const std::int32_t* order;
  DenseOperands ops;
  int rows, tiles, heads, out_heads;
  __nv_bfloat16* out;
  float pv_tau;
  float pv_eps;
  bool reverse_kv;
  std::uint32_t* tile_counter;
  int q_blocks;
  int total_tiles;
  tela::kernels::FastDiv q_blocks_div;
  TemporalBias tara;
};

__device__ __forceinline__ float tara_penalty_log2(float qt, float kt, const TemporalBias& tb) {
  const float dt = fabsf(qt - kt);
  const float excess = fmaxf(dt - tb.window, 0.f) * tb.inv_falloff;
  return fminf(tb.cap_log2, tb.strength_log2 * excess * excess);
}

__device__ __forceinline__ void scores_and_scale_fp8_raw(std::uint32_t kt, std::uint32_t ks_s,
                                                         const std::uint32_t (&qa)[4][4], int lane,
                                                         float (&t)[8][4]) {
  const std::uint32_t ks_lane = ks_s + std::uint32_t(16 * (lane & 3));
  const int r = lane & 7, col = lane >> 3;
  std::uint32_t b[2][4];
  ptx::ldsm4(b[0], kt + ptx::swizzle_xor8(r, col, head_dim));
#pragma unroll
  for (int grp = 0; grp < 2; ++grp) {
    const int base_n = grp * 4;
    int s[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int cur = n & 1;
      if (n + 1 < 4) ptx::ldsm4(b[cur ^ 1], kt + ptx::swizzle_xor8((base_n + n + 1) * 8 + r, col, head_dim));
      else ptx::ldsm4(b[cur ^ 1], kt + ptx::swizzle_xor8(base_n * 8 + r, 4 + col, head_dim));
      ptx::mma_s8(s[n], qa[0], b[cur][0], b[cur][1]);
      ptx::mma_s8(s[n], qa[1], b[cur][2], b[cur][3]);
    }
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int cur = n & 1;
      if (n + 1 < 4) ptx::ldsm4(b[cur ^ 1], kt + ptx::swizzle_xor8((base_n + n + 1) * 8 + r, 4 + col, head_dim));
      else if (grp == 0) ptx::ldsm4(b[cur ^ 1], kt + ptx::swizzle_xor8(4 * 8 + r, col, head_dim));
      ptx::mma_s8(s[n], qa[2], b[cur][0], b[cur][1]);
      ptx::mma_s8(s[n], qa[3], b[cur][2], b[cur][3]);
      float4 kq;
      asm("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
          : "=f"(kq.x), "=f"(kq.y), "=f"(kq.z), "=f"(kq.w)
          : "r"(ks_lane + std::uint32_t((base_n + n) * 64)));
      t[base_n + n][0] = fmaf(ptx::s32_to_f32_biased(s[n][0]), kq.x, kq.y);
      t[base_n + n][1] = fmaf(ptx::s32_to_f32_biased(s[n][1]), kq.z, kq.w);
      t[base_n + n][2] = fmaf(ptx::s32_to_f32_biased(s[n][2]), kq.x, kq.y);
      t[base_n + n][3] = fmaf(ptx::s32_to_f32_biased(s[n][3]), kq.z, kq.w);
    }
  }
}

struct PvFp8 {
  static constexpr int v_bytes = tile * head_dim;
  static constexpr int f16_flush_tiles = 4;
  static constexpr float slack = 0.0f, shift = 8.0f, pv_tau = -11.0f;
  static constexpr bool has_tile_v = false, has_f16_buf = true;

  __device__ static std::uint32_t v_dst(int tid) { return ptx::swizzle64(tid >> 2, tid & 3); }

  __device__ static void pack_half0(const float (&t)[8][4], const float (&qs)[2], float ref0, float ref1,
                                    std::uint32_t (&pa)[4], float (&sum)[2]) {
    {
      const float v00 = ptx::ex2(fmaf(t[0][0], qs[0], ref0)), v01 = ptx::ex2(fmaf(t[0][1], qs[0], ref0));
      const float v10 = ptx::ex2(fmaf(t[1][0], qs[0], ref0)), v11 = ptx::ex2(fmaf(t[1][1], qs[0], ref0));
      pa[0] = ptx::pack_e4m3(v00, v01, v10, v11);
      float s = (v00 + v01) + (v10 + v11);
      const float v20 = ptx::ex2(fmaf(t[2][0], qs[0], ref0)), v21 = ptx::ex2(fmaf(t[2][1], qs[0], ref0));
      const float v30 = ptx::ex2(fmaf(t[3][0], qs[0], ref0)), v31 = ptx::ex2(fmaf(t[3][1], qs[0], ref0));
      pa[2] = ptx::pack_e4m3(v20, v21, v30, v31);
      s += v20 + v21;
      s += v30 + v31;
      sum[0] = s;
    }
    {
      const float v02 = ptx::ex2(fmaf(t[0][2], qs[1], ref1)), v03 = ptx::ex2(fmaf(t[0][3], qs[1], ref1));
      const float v12 = ptx::ex2(fmaf(t[1][2], qs[1], ref1)), v13 = ptx::ex2(fmaf(t[1][3], qs[1], ref1));
      pa[1] = ptx::pack_e4m3(v02, v03, v12, v13);
      float s = (v02 + v03) + (v12 + v13);
      const float v22 = ptx::ex2(fmaf(t[2][2], qs[1], ref1)), v23 = ptx::ex2(fmaf(t[2][3], qs[1], ref1));
      const float v32 = ptx::ex2(fmaf(t[3][2], qs[1], ref1)), v33 = ptx::ex2(fmaf(t[3][3], qs[1], ref1));
      pa[3] = ptx::pack_e4m3(v22, v23, v32, v33);
      s += v22 + v23;
      s += v32 + v33;
      sum[1] = s;
    }
  }

  __device__ static void softmax_pv_prepacked(const float (&t)[8][4], const float (&qs)[2], const float (&m)[2],
                                              std::uint32_t v, int lane, float (&l)[2], std::uint32_t (&o16)[16][2],
                                              const std::uint32_t (&pa0)[4], float (&sum)[2]) {
    const float ref0 = shift - m[0], ref1 = shift - m[1];
    const std::uint32_t v_lo = v + ptx::swizzle64(lane & 7, (lane >> 3) & 1) + std::uint32_t((lane >> 4) * 8 * tile);
    const std::uint32_t v_hi = v_lo ^ 32u;
    std::uint32_t pa1[4];
    std::uint32_t b[2][4];
    ptx::ldsm4(b[0], v_lo);
#pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
      const int cur = dp & 1;
      if (dp + 1 < 8) ptx::ldsm4(b[cur ^ 1], v_lo + std::uint32_t((dp + 1) * 16 * tile));
      else ptx::ldsm4(b[cur ^ 1], v_hi);
      ptx::mma_e4m3_f16(o16[2 * dp], pa0, b[cur][0], b[cur][1]);
      if (dp == 0) {
        const float v0 = ptx::ex2(fmaf(t[4][0], qs[0], ref0)), v1 = ptx::ex2(fmaf(t[4][1], qs[0], ref0));
        const float v2 = ptx::ex2(fmaf(t[5][0], qs[0], ref0)), v3 = ptx::ex2(fmaf(t[5][1], qs[0], ref0));
        sum[0] += v0 + v1;
        sum[0] += v2 + v3;
        pa1[0] = ptx::pack_e4m3(v0, v1, v2, v3);
        const float w0 = ptx::ex2(fmaf(t[4][2], qs[1], ref1)), w1 = ptx::ex2(fmaf(t[4][3], qs[1], ref1));
        const float w2 = ptx::ex2(fmaf(t[5][2], qs[1], ref1)), w3 = ptx::ex2(fmaf(t[5][3], qs[1], ref1));
        sum[1] += w0 + w1;
        sum[1] += w2 + w3;
        pa1[1] = ptx::pack_e4m3(w0, w1, w2, w3);
      } else if (dp == 2) {
        const float v0 = ptx::ex2(fmaf(t[6][0], qs[0], ref0)), v1 = ptx::ex2(fmaf(t[6][1], qs[0], ref0));
        const float v2 = ptx::ex2(fmaf(t[7][0], qs[0], ref0)), v3 = ptx::ex2(fmaf(t[7][1], qs[0], ref0));
        sum[0] += v0 + v1;
        sum[0] += v2 + v3;
        pa1[2] = ptx::pack_e4m3(v0, v1, v2, v3);
        const float w0 = ptx::ex2(fmaf(t[6][2], qs[1], ref1)), w1 = ptx::ex2(fmaf(t[6][3], qs[1], ref1));
        const float w2 = ptx::ex2(fmaf(t[7][2], qs[1], ref1)), w3 = ptx::ex2(fmaf(t[7][3], qs[1], ref1));
        sum[1] += w0 + w1;
        sum[1] += w2 + w3;
        pa1[3] = ptx::pack_e4m3(w0, w1, w2, w3);
      }
      ptx::mma_e4m3_f16(o16[2 * dp + 1], pa0, b[cur][2], b[cur][3]);
    }
    l[0] += sum[0];
    l[1] += sum[1];
#pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
      const int cur = dp & 1;
      if (dp + 1 < 8) ptx::ldsm4(b[cur ^ 1], v_hi + std::uint32_t((dp + 1) * 16 * tile));
      ptx::mma_e4m3_f16(o16[2 * dp], pa1, b[cur][0], b[cur][1]);
      ptx::mma_e4m3_f16(o16[2 * dp + 1], pa1, b[cur][2], b[cur][3]);
    }
  }

  __device__ static float2 v_scale2(const DenseOperands& ops, int h, int dim) {
    return *reinterpret_cast<const float2*>(ops.v_scale + h * head_dim + dim);
  }
};

template <class Pv, int stages>
struct Smem {
  static constexpr int stage = k_bytes + Pv::v_bytes;
  static constexpr int scales = stages * stage;
  static constexpr int per_stage = tile * 8 + (Pv::has_tile_v ? head_dim * 4 : 0);
  static constexpr int bytes = scales + stages * per_stage;
  static constexpr int total_bytes = bytes + (std::is_same_v<Pv, PvFp8> ? 16 : 0);
};

template <class Pv, int warps, int stages>
constexpr int min_ctas = (2 * (Smem<Pv, stages>::total_bytes + 1024) <= 100 * 1024 && 2 * warps <= 8) ? 2 : 1;

// Speculative half-0 pack uses ex2_pinned so ptxas overlaps MUFU.EX2 with row-max SHFL/FMNMX/VOTE
// instead of sinking it past the active/rescale branches; recomputed on the cold rescale path.
__device__ __forceinline__ void scores_and_scale_fp8_spec(std::uint32_t kt, std::uint32_t ks_s,
                                                          const std::uint32_t (&qa)[4][4], const float (&qs)[2],
                                                          const float (&m)[2], int lane, float (&t)[8][4],
                                                          float (&top)[2], std::uint32_t (&pa0)[4], float (&sum0)[2]) {
  const std::uint32_t ks_lane = ks_s + std::uint32_t(16 * (lane & 3));
  const int r = lane & 7, col = lane >> 3;
  const float ref0 = PvFp8::shift - m[0], ref1 = PvFp8::shift - m[1];
  top[0] = top[1] = -3e38f;
  std::uint32_t b[2][4];
  ptx::ldsm4(b[0], kt + ptx::swizzle_xor8(r, col, head_dim));
  float e00 = 0.f, e01 = 0.f, e10 = 0.f, e11 = 0.f;
  float e02 = 0.f, e03 = 0.f, e12 = 0.f, e13 = 0.f;
  float s0_acc = 0.f, s1_acc = 0.f;
#pragma unroll
  for (int grp = 0; grp < 2; ++grp) {
    const int base_n = grp * 4;
    int s[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int cur = n & 1;
      if (n + 1 < 4) ptx::ldsm4(b[cur ^ 1], kt + ptx::swizzle_xor8((base_n + n + 1) * 8 + r, col, head_dim));
      else ptx::ldsm4(b[cur ^ 1], kt + ptx::swizzle_xor8(base_n * 8 + r, 4 + col, head_dim));
      ptx::mma_s8(s[n], qa[0], b[cur][0], b[cur][1]);
      if (grp == 1) {
        if (n == 0) e00 = ptx::ex2_pinned(fmaf(t[0][0], qs[0], ref0));
        else if (n == 1) e10 = ptx::ex2_pinned(fmaf(t[1][0], qs[0], ref0));
        else if (n == 2) e02 = ptx::ex2_pinned(fmaf(t[0][2], qs[1], ref1));
        else e12 = ptx::ex2_pinned(fmaf(t[1][2], qs[1], ref1));
      }
      ptx::mma_s8(s[n], qa[1], b[cur][2], b[cur][3]);
      if (grp == 1) {
        if (n == 0) e01 = ptx::ex2_pinned(fmaf(t[0][1], qs[0], ref0));
        else if (n == 1) {
          e11 = ptx::ex2_pinned(fmaf(t[1][1], qs[0], ref0));
          pa0[0] = ptx::pack_e4m3(e00, e01, e10, e11);
          s0_acc = (e00 + e01) + (e10 + e11);
        } else if (n == 2) e03 = ptx::ex2_pinned(fmaf(t[0][3], qs[1], ref1));
        else {
          e13 = ptx::ex2_pinned(fmaf(t[1][3], qs[1], ref1));
          pa0[1] = ptx::pack_e4m3(e02, e03, e12, e13);
          s1_acc = (e02 + e03) + (e12 + e13);
        }
      }
    }
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int cur = n & 1;
      if (n + 1 < 4) ptx::ldsm4(b[cur ^ 1], kt + ptx::swizzle_xor8((base_n + n + 1) * 8 + r, 4 + col, head_dim));
      else if (grp == 0) ptx::ldsm4(b[cur ^ 1], kt + ptx::swizzle_xor8(4 * 8 + r, col, head_dim));
      ptx::mma_s8(s[n], qa[2], b[cur][0], b[cur][1]);
      if (grp == 1) {
        if (n == 0) e00 = ptx::ex2_pinned(fmaf(t[2][0], qs[0], ref0));
        else if (n == 1) e10 = ptx::ex2_pinned(fmaf(t[3][0], qs[0], ref0));
        else if (n == 2) e02 = ptx::ex2_pinned(fmaf(t[2][2], qs[1], ref1));
        else e12 = ptx::ex2_pinned(fmaf(t[3][2], qs[1], ref1));
      }
      ptx::mma_s8(s[n], qa[3], b[cur][2], b[cur][3]);
      if (grp == 1) {
        if (n == 0) e01 = ptx::ex2_pinned(fmaf(t[2][1], qs[0], ref0));
        else if (n == 1) {
          e11 = ptx::ex2_pinned(fmaf(t[3][1], qs[0], ref0));
          pa0[2] = ptx::pack_e4m3(e00, e01, e10, e11);
          s0_acc += e00 + e01;
          s0_acc += e10 + e11;
          sum0[0] = s0_acc;
        } else if (n == 2) e03 = ptx::ex2_pinned(fmaf(t[2][3], qs[1], ref1));
        else {
          e13 = ptx::ex2_pinned(fmaf(t[3][3], qs[1], ref1));
          pa0[3] = ptx::pack_e4m3(e02, e03, e12, e13);
          s1_acc += e02 + e03;
          s1_acc += e12 + e13;
          sum0[1] = s1_acc;
        }
      }
      float4 kq;
      asm("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
          : "=f"(kq.x), "=f"(kq.y), "=f"(kq.z), "=f"(kq.w)
          : "r"(ks_lane + std::uint32_t((base_n + n) * 64)));
      t[base_n + n][0] = fmaf(ptx::s32_to_f32_biased(s[n][0]), kq.x, kq.y);
      t[base_n + n][1] = fmaf(ptx::s32_to_f32_biased(s[n][1]), kq.z, kq.w);
      t[base_n + n][2] = fmaf(ptx::s32_to_f32_biased(s[n][2]), kq.x, kq.y);
      t[base_n + n][3] = fmaf(ptx::s32_to_f32_biased(s[n][3]), kq.z, kq.w);
      top[0] = fmaxf(top[0], fmaxf(t[base_n + n][0], t[base_n + n][1]));
      top[1] = fmaxf(top[1], fmaxf(t[base_n + n][2], t[base_n + n][3]));
    }
  }
}

__device__ __forceinline__ void apply_max_rescale(const float (&top)[2], const bool (&up)[2], float (&m)[2],
                                                  float (&l)[2], float (&o)[16][4]) {
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float alpha = up[r] ? ptx::ex2(m[r] - top[r]) : 1.f;
    m[r] = up[r] ? top[r] : m[r];
    l[r] *= alpha;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][2 * r] *= alpha, o[nt][2 * r + 1] *= alpha;
  }
}

__device__ __forceinline__ void reduce_top(float (&top)[2], const float (&qs)[2]) {
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2)) * qs[r];
  }
}

__device__ __forceinline__ void process_fp8_tile(std::uint32_t kt, std::uint32_t ks_s, const std::uint32_t (&qa)[4][4],
                                                 const float (&qs)[2], float pv_tau, int lane, float (&m)[2],
                                                 float (&l)[2], float (&o)[16][4], std::uint32_t (&o16)[16][2],
                                                 int& acc_n) {
  float t[8][4], top[2], sum0[2];
  std::uint32_t pa0[4];
  scores_and_scale_fp8_spec(kt, ks_s, qa, qs, m, lane, t, top, pa0, sum0);
  reduce_top(top, qs);
  const bool active = __any_sync(0xffffffffu, top[0] > m[0] + pv_tau || top[1] > m[1] + pv_tau);
  if (!active) return;
  const bool up[2] = {top[0] > m[0] + PvFp8::slack, top[1] > m[1] + PvFp8::slack};
  if (__any_sync(0xffffffffu, up[0] || up[1])) {
    if (acc_n > 0) {
      ptx::flush_f16(o16, o);
      acc_n = 0;
    }
    apply_max_rescale(top, up, m, l, o);
    PvFp8::pack_half0(t, qs, PvFp8::shift - m[0], PvFp8::shift - m[1], pa0, sum0);
  }
  PvFp8::softmax_pv_prepacked(t, qs, m, kt + k_bytes, lane, l, o16, pa0, sum0);
  if (++acc_n == PvFp8::f16_flush_tiles) {
    ptx::flush_f16(o16, o);
    acc_n = 0;
  }
}

__device__ __noinline__ void process_fp8_tile_tara_src_mixed(
    std::uint32_t kt, std::uint32_t ks_s, const std::uint32_t (&qa)[4][4], const float (&qs)[2], float pv_tau,
    int lane, int ktile, const bool (&is_tgt)[2], const float (&qt)[2], const TemporalBias& tb, float (&m0)[2],
    float (&l0)[2], float (&m)[2], float (&l)[2], float (&o)[16][4], std::uint32_t (&o16)[16][2], int& acc_n) {
  float t[8][4];
  scores_and_scale_fp8_raw(kt, ks_s, qa, lane, t);
  float s_orig[8][4], s_bias[8][4];
  float top0[2] = {-3e38f, -3e38f};
  float topb[2] = {-3e38f, -3e38f};
  const int c2 = 2 * (lane & 3);
  const int k_base = ktile * tile;
  const bool live0 = qs[0] > 0.f;
  const bool live1 = qs[1] > 0.f;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int k0 = k_base + key_of(nt * 8 + c2);
    const int k1 = k_base + key_of(nt * 8 + c2 + 1);
    const bool in0 = (k0 >= tb.source_begin && k0 < tb.source_end);
    const bool in1 = (k1 >= tb.source_begin && k1 < tb.source_end);
    const float kt0 = in0 ? tb.row_times[k0] : 0.f;
    const float kt1 = in1 ? tb.row_times[k1] : 0.f;

    const float o00 = (in0 && live0 && t[nt][0] > -1e20f) ? (t[nt][0] * qs[0]) : -1e30f;
    const float o01 = (in1 && live0 && t[nt][1] > -1e20f) ? (t[nt][1] * qs[0]) : -1e30f;
    const float o10 = (in0 && live1 && t[nt][2] > -1e20f) ? (t[nt][2] * qs[1]) : -1e30f;
    const float o11 = (in1 && live1 && t[nt][3] > -1e20f) ? (t[nt][3] * qs[1]) : -1e30f;
    s_orig[nt][0] = o00;
    s_orig[nt][1] = o01;
    s_orig[nt][2] = o10;
    s_orig[nt][3] = o11;
    top0[0] = fmaxf(top0[0], fmaxf(o00, o01));
    top0[1] = fmaxf(top0[1], fmaxf(o10, o11));

    const float p00 = (in0 && is_tgt[0]) ? tara_penalty_log2(qt[0], kt0, tb) : 0.f;
    const float p01 = (in1 && is_tgt[0]) ? tara_penalty_log2(qt[0], kt1, tb) : 0.f;
    const float p10 = (in0 && is_tgt[1]) ? tara_penalty_log2(qt[1], kt0, tb) : 0.f;
    const float p11 = (in1 && is_tgt[1]) ? tara_penalty_log2(qt[1], kt1, tb) : 0.f;
    const float b00 = (o00 > -1e20f) ? (o00 - p00) : -1e30f;
    const float b01 = (o01 > -1e20f) ? (o01 - p01) : -1e30f;
    const float b10 = (o10 > -1e20f) ? (o10 - p10) : -1e30f;
    const float b11 = (o11 > -1e20f) ? (o11 - p11) : -1e30f;
    s_bias[nt][0] = b00;
    s_bias[nt][1] = b01;
    s_bias[nt][2] = b10;
    s_bias[nt][3] = b11;
    topb[0] = fmaxf(topb[0], fmaxf(b00, b01));
    topb[1] = fmaxf(topb[1], fmaxf(b10, b11));
  }
  if (tb.redistribute) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      top0[r] = fmaxf(top0[r], __shfl_xor_sync(0xffffffffu, top0[r], 1));
      top0[r] = fmaxf(top0[r], __shfl_xor_sync(0xffffffffu, top0[r], 2));
      if (top0[r] > -1e20f) {
        if (top0[r] > m0[r]) {
          l0[r] *= ptx::ex2(m0[r] - top0[r]);
          m0[r] = top0[r];
        }
        const float neg_m0 = -m0[r];
        float acc_l0 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const float x0 = s_orig[nt][2 * r];
          const float x1 = s_orig[nt][2 * r + 1];
          if (x0 > -1e20f) acc_l0 += ptx::ex2(x0 + neg_m0);
          if (x1 > -1e20f) acc_l0 += ptx::ex2(x1 + neg_m0);
        }
        l0[r] += acc_l0;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    topb[r] = fmaxf(topb[r], __shfl_xor_sync(0xffffffffu, topb[r], 1));
    topb[r] = fmaxf(topb[r], __shfl_xor_sync(0xffffffffu, topb[r], 2));
  }
  const bool active = __any_sync(0xffffffffu, (topb[0] > -1e20f && topb[0] > m[0] + pv_tau) ||
                                              (topb[1] > -1e20f && topb[1] > m[1] + pv_tau));
  if (!active) return;
  const bool up[2] = {topb[0] > -1e20f && topb[0] > m[0] + PvFp8::slack,
                      topb[1] > -1e20f && topb[1] > m[1] + PvFp8::slack};
  if (__any_sync(0xffffffffu, up[0] || up[1])) {
    if (acc_n > 0) {
      ptx::flush_f16(o16, o);
      acc_n = 0;
    }
    apply_max_rescale(topb, up, m, l, o);
  }
  const float qs_one[2] = {1.f, 1.f};
  const float m_eff[2] = {m[0] > -1e20f ? m[0] : 1e30f, m[1] > -1e20f ? m[1] : 1e30f};
  std::uint32_t pa0[4];
  float sum0[2];
  PvFp8::pack_half0(s_bias, qs_one, PvFp8::shift - m_eff[0], PvFp8::shift - m_eff[1], pa0, sum0);
  PvFp8::softmax_pv_prepacked(s_bias, qs_one, m_eff, kt + k_bytes, lane, l, o16, pa0, sum0);
  if (++acc_n == PvFp8::f16_flush_tiles) {
    ptx::flush_f16(o16, o);
    acc_n = 0;
  }
}

__device__ __forceinline__ void process_fp8_tile_tara_src(
    std::uint32_t kt, std::uint32_t ks_s, const std::uint32_t (&qa)[4][4], const float (&qs)[2], float pv_tau,
    int lane, int ktile, const bool (&is_tgt)[2], const float (&qt)[2], const TemporalBias& tb, float (&m0)[2],
    float (&l0)[2], float (&m)[2], float (&l)[2], float (&o)[16][4], std::uint32_t (&o16)[16][2], int& acc_n) {
  const int k_base = ktile * tile;
  if (k_base >= tb.source_begin && k_base + tile <= tb.source_end) {
    const float kt0 = tb.row_times[k_base];
    const float kt1 = tb.row_times[k_base + tile - 1];
    if (kt0 == kt1) {
      // Uniform-timestamp interior motion tile (>93% of video tiles): constant shift per query row.
      // Reuses speculative scores_and_scale_fp8_spec with zero extra score arrays in registers.
      const float pen[2] = {is_tgt[0] ? tara_penalty_log2(qt[0], kt0, tb) : 0.f,
                            is_tgt[1] ? tara_penalty_log2(qt[1], kt0, tb) : 0.f};
      const float m_spec[2] = {m[0] + pen[0], m[1] + pen[1]};
      float t[8][4], top[2], sum0[2];
      std::uint32_t pa0[4];
      scores_and_scale_fp8_spec(kt, ks_s, qa, qs, m_spec, lane, t, top, pa0, sum0);
      reduce_top(top, qs);
      const float topb[2] = {top[0] - pen[0], top[1] - pen[1]};
      const bool active = __any_sync(0xffffffffu, topb[0] > m[0] + pv_tau || topb[1] > m[1] + pv_tau);
      if (active) {
        const bool up[2] = {topb[0] > m[0] + PvFp8::slack, topb[1] > m[1] + PvFp8::slack};
        if (__any_sync(0xffffffffu, up[0] || up[1])) {
          if (acc_n > 0) {
            ptx::flush_f16(o16, o);
            acc_n = 0;
          }
          apply_max_rescale(topb, up, m, l, o);
          PvFp8::pack_half0(t, qs, PvFp8::shift - (m[0] + pen[0]), PvFp8::shift - (m[1] + pen[1]), pa0, sum0);
        }
        const float l_before[2] = {l[0], l[1]};
        const float m_eff[2] = {m[0] + pen[0], m[1] + pen[1]};
        PvFp8::softmax_pv_prepacked(t, qs, m_eff, kt + k_bytes, lane, l, o16, pa0, sum0);
        if (++acc_n == PvFp8::f16_flush_tiles) {
          ptx::flush_f16(o16, o);
          acc_n = 0;
        }
        if (tb.redistribute) {
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            if (qs[r] > 0.f && top[r] > -1e20f) {
              if (top[r] > m0[r]) {
                l0[r] *= ptx::ex2(m0[r] - top[r]);
                m0[r] = top[r];
              }
              if (topb[r] >= m[r] - 12.f) {
                const float tile_sum_b = l[r] - l_before[r];
                if (tile_sum_b > 0.f) l0[r] += tile_sum_b * ptx::ex2(m[r] + pen[r] - PvFp8::shift - m0[r]);
              } else if (top[r] > m0[r] - 20.f) {
                const float neg_m0 = -m0[r];
                float acc = 0.f;
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                  acc += ptx::ex2(fmaf(t[nt][2 * r], qs[r], neg_m0));
                  acc += ptx::ex2(fmaf(t[nt][2 * r + 1], qs[r], neg_m0));
                }
                l0[r] += acc;
              }
            }
          }
        }
      } else if (tb.redistribute) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          if (qs[r] > 0.f && top[r] > -1e20f) {
            if (top[r] > m0[r]) {
              l0[r] *= ptx::ex2(m0[r] - top[r]);
              m0[r] = top[r];
            }
            if (top[r] > m0[r] - 20.f) {
              const float neg_m0 = -m0[r];
              float acc = 0.f;
#pragma unroll
              for (int nt = 0; nt < 8; ++nt) {
                acc += ptx::ex2(fmaf(t[nt][2 * r], qs[r], neg_m0));
                acc += ptx::ex2(fmaf(t[nt][2 * r + 1], qs[r], neg_m0));
              }
              l0[r] += acc;
            }
          }
        }
      }
      return;
    }
  }
  process_fp8_tile_tara_src_mixed(kt, ks_s, qa, qs, pv_tau, lane, ktile, is_tgt, qt, tb, m0, l0, m, l, o, o16, acc_n);
}

__device__ __forceinline__ void process_fp8_tile_tara_non_src(
    std::uint32_t kt, std::uint32_t ks_s, const std::uint32_t (&qa)[4][4], const float (&qs)[2], float pv_tau,
    int lane, int ktile, const TemporalBias& tb, float (&m)[2], float (&l)[2], float (&o)[16][4],
    std::uint32_t (&o16)[16][2], int& acc_n) {
  float t[8][4];
  scores_and_scale_fp8_raw(kt, ks_s, qa, lane, t);
  float s_out[8][4];
  float top[2] = {-3e38f, -3e38f};
  const int c2 = 2 * (lane & 3);
  const int k_base = ktile * tile;
  const bool live0 = qs[0] > 0.f;
  const bool live1 = qs[1] > 0.f;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int k0 = k_base + key_of(nt * 8 + c2);
    const int k1 = k_base + key_of(nt * 8 + c2 + 1);
    const bool keep0 = !(k0 >= tb.source_begin && k0 < tb.source_end);
    const bool keep1 = !(k1 >= tb.source_begin && k1 < tb.source_end);
    const float x00 = (keep0 && live0 && t[nt][0] > -1e20f) ? (t[nt][0] * qs[0]) : -1e30f;
    const float x01 = (keep1 && live0 && t[nt][1] > -1e20f) ? (t[nt][1] * qs[0]) : -1e30f;
    const float x10 = (keep0 && live1 && t[nt][2] > -1e20f) ? (t[nt][2] * qs[1]) : -1e30f;
    const float x11 = (keep1 && live1 && t[nt][3] > -1e20f) ? (t[nt][3] * qs[1]) : -1e30f;
    s_out[nt][0] = x00;
    s_out[nt][1] = x01;
    s_out[nt][2] = x10;
    s_out[nt][3] = x11;
    top[0] = fmaxf(top[0], fmaxf(x00, x01));
    top[1] = fmaxf(top[1], fmaxf(x10, x11));
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2));
  }
  const bool active = __any_sync(0xffffffffu, (top[0] > -1e20f && top[0] > m[0] + pv_tau) ||
                                              (top[1] > -1e20f && top[1] > m[1] + pv_tau));
  if (!active) return;
  const bool up[2] = {top[0] > -1e20f && top[0] > m[0] + PvFp8::slack,
                      top[1] > -1e20f && top[1] > m[1] + PvFp8::slack};
  if (__any_sync(0xffffffffu, up[0] || up[1])) {
    if (acc_n > 0) {
      ptx::flush_f16(o16, o);
      acc_n = 0;
    }
    apply_max_rescale(top, up, m, l, o);
  }
  const float qs_one[2] = {1.f, 1.f};
  const float m_eff[2] = {m[0] > -1e20f ? m[0] : 1e30f, m[1] > -1e20f ? m[1] : 1e30f};
  std::uint32_t pa0[4];
  float sum0[2];
  PvFp8::pack_half0(s_out, qs_one, PvFp8::shift - m_eff[0], PvFp8::shift - m_eff[1], pa0, sum0);
  PvFp8::softmax_pv_prepacked(s_out, qs_one, m_eff, kt + k_bytes, lane, l, o16, pa0, sum0);
  if (++acc_n == PvFp8::f16_flush_tiles) {
    ptx::flush_f16(o16, o);
    acc_n = 0;
  }
}

__device__ __forceinline__ void tara_finish_phase1(const TemporalBias& tb, const bool (&is_tgt)[2],
                                                   const float (&qs)[2], float shift, const float (&m0)[2],
                                                   const float (&l0)[2], float (&m)[2], float (&l)[2],
                                                   float (&o)[16][4]) {
  if (!tb.redistribute) return;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    float lr_full = l[r];
    lr_full += __shfl_xor_sync(0xffffffffu, lr_full, 1);
    lr_full += __shfl_xor_sync(0xffffffffu, lr_full, 2);
    float l0_full = l0[r];
    l0_full += __shfl_xor_sync(0xffffffffu, l0_full, 1);
    l0_full += __shfl_xor_sync(0xffffffffu, l0_full, 2);
    if (is_tgt[r] && qs[r] > 0.f && lr_full > 0.f && l0_full > 0.f && m0[r] > -1e20f) {
      const float scale = exp2f(tb.mass_log2 + shift) * (l0_full / lr_full);
      l[r] *= scale;
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        o[nt][2 * r] *= scale;
        o[nt][2 * r + 1] *= scale;
      }
      m[r] = m0[r];
    }
  }
}

template <int warps, bool no_unroll_q>
__device__ __forceinline__ bool load_q_stage(const DenseParams& p, unsigned char* smem, int h, int row0, int warp,
                                             int lane, int gid, std::uint32_t (&qa)[4][4], float (&qs)[2]) {
  constexpr int block_rows = warps * 16;
  unsigned char* q8 = smem + warp * 16 * head_dim;
  float* qscale = reinterpret_cast<float*>(smem + block_rows * head_dim) + warp * 16;
  bool any_query = false;
  if (p.ops.q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#pragma unroll(no_unroll_q ? 1 : 16)
#endif
    for (int i = 0; i < 16; ++i) {
      const int r = row0 + i;
      std::uint32_t word = 0u;
      float qs_i = -1.f;
      if (r < p.rows) {
        qs_i = p.ops.q_scale[std::size_t(h) * p.rows + r];
        if (qs_i >= 0.f) {
          any_query = true;
          word = *reinterpret_cast<const std::uint32_t*>(p.ops.q + (std::size_t(h) * p.rows + r) * head_dim + 4 * lane);
        }
      }
      *reinterpret_cast<std::uint32_t*>(q8 + ptx::swizzle_xor8(i, lane >> 2, head_dim) + 4 * (lane & 3)) = word;
      if (lane == 0) qscale[i] = qs_i;
    }
  } else {
    for (int i = 0; i < 16; ++i) {
      const int r = row0 + i, e = r < p.rows ? (p.order ? p.order[std::size_t(h) * p.rows + r] : r) : -1;
      float x[4] = {0.f, 0.f, 0.f, 0.f};
      if (e >= 0 && e < p.src.queries) {
        any_query = true;
        load_head_row(p.src.q, p.src.q_norm, p.src, e, h, lane, x);
      }
      rotate(x, lane);
      float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
      for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
      const float inv = a > 0.f ? 127.f / a : 0.f;
      *reinterpret_cast<std::uint32_t*>(q8 + ptx::swizzle_xor8(i, lane >> 2, head_dim) + 4 * (lane & 3)) =
          pack_s8x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
      if (lane == 0) qscale[i] = (e >= 0 && e < p.src.queries) ? a * (scale_log2 / 127.f) : -1.f;
    }
  }
  __syncwarp();
  const int row = ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
  for (int kc = 0; kc < 4; ++kc)
    ptx::ldsm4(qa[kc], ptx::to_smem(q8) + ptx::swizzle_xor8(row, 2 * kc + (lane >> 4), head_dim));
  qs[0] = qscale[gid];
  qs[1] = qscale[gid + 8];
  return __syncthreads_or(any_query);
}

bool try_launch_dense_fp8_tma_120a(DenseParams p, cudaStream_t stream);

}  // namespace tela::attn::detail
