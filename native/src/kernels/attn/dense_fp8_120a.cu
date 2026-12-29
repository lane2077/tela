#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/dense_fp8.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/tma.cuh"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace tela::attn::detail {
namespace {

constexpr int k_tma_warps = 4;
constexpr int k_tma_threads = k_tma_warps * 32;
constexpr int k_tma_block_rows = k_tma_warps * 16;
constexpr int k_tma_stages = 2;
constexpr std::uint32_t k_stage_tx_bytes = std::uint32_t(k_bytes + PvFp8::v_bytes + tile * 8);

static_assert(Smem<PvFp8, k_tma_stages>::stage % 1024 == 0 && k_bytes % 512 == 0);

struct SmemTmaFp8 {
  using Base = Smem<PvFp8, k_tma_stages>;
  static constexpr int mbar_off = Base::bytes;
  static constexpr int meta_off = mbar_off + k_tma_stages * int(sizeof(std::uint64_t));
  static constexpr int total_bytes = meta_off + 16;
};

__global__ void __launch_bounds__(k_tma_threads, 2)
    attend_dense_fp8_tma_120a(TELA_GRID_CONSTANT tela::kernels::tma::Desc tma_k,
                              TELA_GRID_CONSTANT tela::kernels::tma::Desc tma_v, TELA_GRID_CONSTANT DenseParams p) {
  namespace tma = tela::kernels::tma;
  using S = Smem<PvFp8, k_tma_stages>;
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31;
  const std::uint32_t base = ptx::to_smem(smem);
  const std::uint64_t pol = l2::policy<l2::Evict::last>();

  auto* full = reinterpret_cast<std::uint64_t*>(smem + SmemTmaFp8::mbar_off);
  int* meta = reinterpret_cast<int*>(smem + SmemTmaFp8::meta_off);
  if (tid == 0) {
    tma::mbarrier_init(&full[0], 1);
    tma::mbarrier_init(&full[1], 1);
    tma::mbarrier_fence_init();
    meta[0] = int(blockIdx.x);
  }
  __syncthreads();
  tela::kernels::pdl_wait();

  std::uint32_t phase_mask = 0u;

  while (meta[0] < p.total_tiles) {
    if (tid == 0) {
      std::uint32_t h_u = 0u, qb_u = 0u;
      p.q_blocks_div.divmod(std::uint32_t(meta[0]), h_u, qb_u);
      meta[1] = int(h_u);
      meta[2] = int(qb_u) * k_tma_block_rows;
    }
    __syncthreads();
    const int h_init = meta[1], warp_init = tid >> 5, row0_init = meta[2] + warp_init * 16;

    std::uint32_t qa[4][4];
    float qs[2];
    if (!load_q_stage<k_tma_warps, true>(p, smem, h_init, row0_init, warp_init, lane, lane >> 2, qa, qs)) {
      const int next_tile = tela::kernels::fetch_next_tile(p.tile_counter, p.total_tiles, &meta[0], tid);
      if (next_tile >= p.total_tiles) tela::kernels::pdl_launch_dependents();
      continue;
    }
    float m[2] = {qs[0] >= 0.f ? -INFINITY : 1e30f, qs[1] >= 0.f ? -INFINITY : 1e30f};
    qs[0] = fmaxf(qs[0], 0.f);
    qs[1] = fmaxf(qs[1], 0.f);

    auto issue_tma = [&](int slot, int toff) {
      if (tid == 0) {
        unsigned char* st_ptr = smem + slot * S::stage;
        unsigned char* ks_ptr = smem + S::scales + slot * S::per_stage;
        tma::mbarrier_arrive_expect_tx(&full[slot], k_stage_tx_bytes);
        tma::load_2d_hint(st_ptr, &tma_k, &full[slot], 0, toff * tile, pol);
        tma::load_2d_hint(st_ptr + k_bytes, &tma_v, &full[slot], 0, toff * head_dim, pol);
        tma::load_1d(ks_ptr, p.ops.k_scale + std::size_t(toff) * tile, std::uint32_t(tile * 8), &full[slot]);
      }
    };

    const bool tara_cta = p.tara.row_times != nullptr &&
                          (meta[2] + k_tma_block_rows > p.tara.target_begin) && (meta[2] < p.tara.target_end);

    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
    std::uint32_t o16[16][2];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o16[nt][0] = o16[nt][1] = 0u;
    int acc_n = 0;

    if (!tara_cta) {
      const int step_dir = p.reverse_kv ? -1 : 1;
      int tile_off = h_init * p.tiles + (p.reverse_kv ? (p.tiles - 1) : 0);
      if (0 < p.tiles) {
        issue_tma(0, tile_off);
        tile_off += step_dir;
      }
      for (int j = 0; j < p.tiles; ++j) {
        const int cur_slot = j & 1;
        const int nxt_slot = cur_slot ^ 1;
        tma::mbarrier_wait_parity(&full[cur_slot], (phase_mask >> cur_slot) & 1u);
        phase_mask ^= (1u << cur_slot);
        __syncthreads();
        if (j + 1 < p.tiles) {
          issue_tma(nxt_slot, tile_off);
          tile_off += step_dir;
        }
        const std::uint32_t kt = base + std::uint32_t(cur_slot * S::stage);
        const std::uint32_t ks_s = base + std::uint32_t(S::scales + cur_slot * S::per_stage);
        process_fp8_tile(kt, ks_s, qa, qs, p.pv_tau, lane, m, l, o, o16, acc_n);
      }
    } else {
      const int gid = lane >> 2;
      const int qr0 = row0_init + gid, qr1 = qr0 + 8;
      const bool is_tgt[2] = {qr0 >= p.tara.target_begin && qr0 < p.tara.target_end,
                              qr1 >= p.tara.target_begin && qr1 < p.tara.target_end};
      const float qt[2] = {is_tgt[0] ? p.tara.row_times[qr0] : 0.f, is_tgt[1] ? p.tara.row_times[qr1] : 0.f};
      const int h_base = h_init * p.tiles;
      const int t_first = p.tara.source_begin / tile;
      const int t_last = (p.tara.source_end - 1) / tile;
      const int n_src = t_last - t_first + 1;
      float m0[2] = {-INFINITY, -INFINITY}, l0[2] = {0.f, 0.f};

      // Phase 1: motion video tiles [t_first .. t_last]
      if (n_src > 0) issue_tma(0, h_base + t_first);
      for (int j = 0; j < n_src; ++j) {
        const int cur_slot = j & 1;
        const int nxt_slot = cur_slot ^ 1;
        tma::mbarrier_wait_parity(&full[cur_slot], (phase_mask >> cur_slot) & 1u);
        phase_mask ^= (1u << cur_slot);
        __syncthreads();
        if (j + 1 < n_src) issue_tma(nxt_slot, h_base + t_first + j + 1);
        const std::uint32_t kt = base + std::uint32_t(cur_slot * S::stage);
        const std::uint32_t ks_s = base + std::uint32_t(S::scales + cur_slot * S::per_stage);
        process_fp8_tile_tara_src(kt, ks_s, qa, qs, p.pv_tau, lane, t_first + j, is_tgt, qt, p.tara, m0, l0, m, l, o,
                                  o16, acc_n);
      }
      if (acc_n > 0) {
        ptx::flush_f16(o16, o);
        acc_n = 0;
      }
      tara_finish_phase1(p.tara, is_tgt, qs, PvFp8::shift, m0, l0, m, l, o);
      __syncthreads();

      // Phase 2: all remaining non-motion tiles (interior fast path + up to 2 boundary tiles)
      const int n_before = t_first;
      const int n_after = p.tiles - 1 - t_last;
      const int n_interior = n_before + n_after;
      const bool bdy_left = (p.tara.source_begin % tile) != 0;
      const bool bdy_right = (p.tara.source_end % tile) != 0 && (t_last != t_first || !bdy_left);
      const int n_other = n_interior + (bdy_left ? 1 : 0) + (bdy_right ? 1 : 0);
      auto other_tile = [&](int idx) -> int {
        if (idx < n_before) return idx;
        if (idx < n_interior) return t_last + 1 + (idx - n_before);
        if (bdy_left && idx == n_interior) return t_first;
        return t_last;
      };
      if (n_other > 0) issue_tma(0, h_base + other_tile(0));
      for (int j = 0; j < n_other; ++j) {
        const int cur_slot = j & 1;
        const int nxt_slot = cur_slot ^ 1;
        tma::mbarrier_wait_parity(&full[cur_slot], (phase_mask >> cur_slot) & 1u);
        phase_mask ^= (1u << cur_slot);
        __syncthreads();
        if (j + 1 < n_other) issue_tma(nxt_slot, h_base + other_tile(j + 1));
        const std::uint32_t kt = base + std::uint32_t(cur_slot * S::stage);
        const std::uint32_t ks_s = base + std::uint32_t(S::scales + cur_slot * S::per_stage);
        if (j < n_interior) {
          process_fp8_tile(kt, ks_s, qa, qs, p.pv_tau, lane, m, l, o, o16, acc_n);
        } else {
          process_fp8_tile_tara_non_src(kt, ks_s, qa, qs, p.pv_tau, lane, other_tile(j), p.tara, m, l, o, o16, acc_n);
        }
      }
    }
    if (acc_n > 0) ptx::flush_f16(o16, o);
    const int h_ep = meta[1], row0_ep = meta[2] + (tid >> 5) * 16;
    const int next_tile = tela::kernels::fetch_next_tile(p.tile_counter, p.total_tiles, &meta[0], tid);
    if (next_tile >= p.total_tiles) tela::kernels::pdl_launch_dependents();
    ptx::store_dense_output<false, false, true>(o, l, row0_ep, lane >> 2, lane & 3, h_ep, p.rows, p.src.queries,
                                                p.out_heads, p.order, p.out,
                                                [&](int d) { return PvFp8::v_scale2(p.ops, h_ep, d); });
    if (next_tile < p.total_tiles) __syncthreads();
  }
}

void note_dense_fp8_tma_fallback(const char* reason) {
  static std::once_flag once;
  std::call_once(once, [reason]() { perf::state().note("dense_fp8_tma_fallback", reason); });
}

}  // namespace

bool try_launch_dense_fp8_tma_120a(DenseParams p, cudaStream_t stream) {
  if (p.tiles <= 0 || p.heads <= 0) return false;
  if (!p.ops.k_scale || (reinterpret_cast<std::uintptr_t>(p.ops.k_scale) & 15u) != 0u) {
    note_dense_fp8_tma_fallback("k_scale_align");
    return false;
  }
  const std::uint64_t total_kv_tiles = std::uint64_t(p.heads) * std::uint64_t(p.tiles);
  const std::uint64_t k_rows = total_kv_tiles * std::uint64_t(tile);
  const std::uint64_t v_rows = total_kv_tiles * std::uint64_t(head_dim);
  if (v_rows > std::uint64_t(INT_MAX)) {
    note_dense_fp8_tma_fallback("v_rows_overflow");
    return false;
  }

  tela::kernels::tma::Desc tma_k{}, tma_v{};
  if (!tela::kernels::tma::make_desc_2d(tma_k, p.ops.k, k_rows, head_dim, head_dim, tile, CU_TENSOR_MAP_SWIZZLE_128B)) {
    note_dense_fp8_tma_fallback("tma_desc_k");
    return false;
  }
  if (!tela::kernels::tma::make_desc_2d(tma_v, p.ops.v, v_rows, tile, tile, head_dim, CU_TENSOR_MAP_SWIZZLE_64B)) {
    note_dense_fp8_tma_fallback("tma_desc_v");
    return false;
  }

  constexpr int bytes = SmemTmaFp8::total_bytes;
  ptx::configure_smem<attend_dense_fp8_tma_120a>(bytes);
  p.q_blocks = div_up(p.rows, k_tma_block_rows);
  p.total_tiles = p.q_blocks * p.heads;
  p.q_blocks_div = tela::kernels::FastDiv::make(std::uint32_t(p.q_blocks));
  if (p.total_tiles <= 0) return true;

  const int max_ctas = tela::kernels::device_sm_count() * 2;
  dim3 grid(std::uint32_t(p.total_tiles));
  if (p.ops.k_sum != nullptr && p.total_tiles > max_ctas) {
    p.tile_counter = reinterpret_cast<std::uint32_t*>(p.ops.k_sum);
    CUDA_CHECK(cudaMemsetAsync(p.tile_counter, 0, sizeof(std::uint32_t), stream));
    grid = dim3(std::uint32_t(max_ctas));
  } else {
    p.tile_counter = nullptr;
  }
  CUDA_CHECK(tela::kernels::pdl_launch(attend_dense_fp8_tma_120a, grid, dim3(k_tma_threads), bytes, stream,
                                       tela::kernels::device_supports_pdl(), tma_k, tma_v, p));
  return true;
}

}  // namespace tela::attn::detail
