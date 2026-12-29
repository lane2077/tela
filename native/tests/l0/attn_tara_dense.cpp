#include "core/check.h"
#include "gpu/profile.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct DevBuf {
  void* ptr = nullptr;
  explicit DevBuf(std::size_t bytes) { CUDA_CHECK(cudaMalloc(&ptr, std::max<std::size_t>(bytes, 16))); }
  ~DevBuf() { if (ptr) cudaFree(ptr); }
  void* data() const { return ptr; }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

using namespace tela;

double rel_l2(const std::vector<double>& ref, const std::vector<__nv_bfloat16>& got, int rows, int heads, int h) {
  double num = 0.0, den = 0.0;
  for (int i = 0; i < rows; ++i) {
    for (int d = 0; d < attn::head_dim; ++d) {
      const double a = ref[(std::size_t(i) * heads + h) * attn::head_dim + d];
      const double b = double(__bfloat162float(got[(std::size_t(i) * heads + h) * attn::head_dim + d]));
      const double diff = a - b;
      num += diff * diff;
      den += a * a;
    }
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

std::vector<double> cpu_tara_oracle(const std::vector<__nv_bfloat16>& q, const std::vector<__nv_bfloat16>& k,
                                    const std::vector<__nv_bfloat16>& v, const std::vector<float>& times, int rows,
                                    int heads, int sa, int sb, int ta, int tb, double strength, double window,
                                    double falloff, double cap, double mass, bool redistribute) {
  const double inv_sqrt_d = 1.0 / std::sqrt(double(attn::head_dim));
  std::vector<double> out(std::size_t(rows) * heads * attn::head_dim, 0.0);
  for (int h = 0; h < heads; ++h) {
    for (int qi = 0; qi < rows; ++qi) {
      const bool is_tgt = (qi >= ta && qi < tb);
      const double qt = is_tgt ? double(times[qi]) : 0.0;
      std::vector<double> s(rows, 0.0), p(rows, 0.0);
      for (int ki = 0; ki < rows; ++ki) {
        double dot = 0.0;
        for (int d = 0; d < attn::head_dim; ++d) {
          dot += double(__bfloat162float(q[(std::size_t(qi) * heads + h) * attn::head_dim + d])) *
                 double(__bfloat162float(k[(std::size_t(ki) * heads + h) * attn::head_dim + d]));
        }
        s[ki] = dot * inv_sqrt_d;
        if (is_tgt && ki >= sa && ki < sb) {
          const double dt = std::abs(qt - double(times[ki]));
          const double ex = std::max(dt - window, 0.0) / falloff;
          p[ki] = std::min(cap, strength * ex * ex);
        }
      }
      auto logsumexp = [](const std::vector<double>& vals) {
        double mx = -1e300;
        for (double x : vals) mx = std::max(mx, x);
        double sum = 0.0;
        for (double x : vals) sum += std::exp(x - mx);
        return mx + std::log(sum);
      };
      std::vector<double> w(rows, 0.0);
      if (!is_tgt || !redistribute) {
        std::vector<double> biased(rows);
        for (int ki = 0; ki < rows; ++ki) biased[ki] = s[ki] - p[ki];
        const double lse = logsumexp(biased);
        for (int ki = 0; ki < rows; ++ki) w[ki] = std::exp(biased[ki] - lse);
      } else {
        std::vector<double> s_o, s_r_orig, s_r_bias;
        for (int ki = 0; ki < rows; ++ki) {
          if (ki >= sa && ki < sb) {
            s_r_orig.push_back(s[ki]);
            s_r_bias.push_back(s[ki] - p[ki]);
          } else {
            s_o.push_back(s[ki]);
          }
        }
        const double lse_o = logsumexp(s_o);
        const double lse_r0 = logsumexp(s_r_orig);
        const double lse_rb = logsumexp(s_r_bias);
        const double lm = lse_r0 + std::log(mass);
        const double top = std::max(lse_o, lm);
        const double wo = std::exp(lse_o - top);
        const double wr = std::exp(lm - top);
        const double z = wo + wr;
        for (int ki = 0; ki < rows; ++ki) {
          if (ki >= sa && ki < sb) {
            w[ki] = (wr / z) * std::exp((s[ki] - p[ki]) - lse_rb);
          } else {
            w[ki] = (wo / z) * std::exp(s[ki] - lse_o);
          }
        }
      }
      for (int d = 0; d < attn::head_dim; ++d) {
        double acc = 0.0;
        for (int ki = 0; ki < rows; ++ki) {
          acc += w[ki] * double(__bfloat162float(v[(std::size_t(ki) * heads + h) * attn::head_dim + d]));
        }
        out[(std::size_t(qi) * heads + h) * attn::head_dim + d] = acc;
      }
    }
  }
  return out;
}

void run_case(const gpu::Facts& facts, attn::Path path, bool redistribute, float mass, bool permute_order,
              bool uniform_fastpath = false) {
  // Mixed mode: unaligned boundaries (14 rows/frame) testing boundary & mixed-timestamp tiles.
  // Uniform fastpath mode: 128 rows/frame (2 full 64-key tiles per frame) with large temporal
  // gaps (0..1.5s, cap=10) so interior tiles hit kt0 == kt1 uniform-timestamp fast path, PV-skip,
  // and low-topb l0 accumulation.
  const int rows = uniform_fastpath ? 1024 : 300;
  constexpr int heads = 4;
  const int sa = uniform_fastpath ? 64 : 37;
  const int sb = uniform_fastpath ? 576 : 149;
  const int ta = uniform_fastpath ? 640 : 183;
  const int tb = uniform_fastpath ? 1024 : 295;
  constexpr float strength = 2.0f, window = 0.2f, falloff = 0.25f, cap = 10.0f;

  std::mt19937 rng(uniform_fastpath ? 1337 : 42);
  std::normal_distribution<float> dist(0.f, 0.7f);
  const std::size_t n_elems = std::size_t(rows) * heads * attn::head_dim;
  std::vector<__nv_bfloat16> h_q(n_elems), h_k(n_elems), h_v(n_elems);
  for (std::size_t i = 0; i < n_elems; ++i) {
    h_q[i] = __float2bfloat16(dist(rng));
    h_k[i] = __float2bfloat16(dist(rng));
    h_v[i] = __float2bfloat16(dist(rng));
  }
  std::vector<float> h_times(rows, 0.f);
  if (uniform_fastpath) {
    // 4 source frames x 128 rows/frame at 0.0, 0.5, 1.0, 1.5s; 3 target frames x 128 rows/frame at 0.0, 0.75, 1.5s.
    for (int i = sa; i < sb; ++i) h_times[i] = float((i - sa) / 128) * 0.5f;
    for (int i = ta; i < tb; ++i) h_times[i] = float((i - ta) / 128) * 0.75f;
  } else {
    for (int i = sa; i < sb; ++i) h_times[i] = float((i - sa) / 14) * 0.2f;
    for (int i = ta; i < tb; ++i) h_times[i] = float((i - ta) / 14) * 0.2f;
  }

  // Oracle operates in logical layout space [0..rows).
  const auto oracle =
      cpu_tara_oracle(h_q, h_k, h_v, h_times, rows, heads, sa, sb, ta, tb, strength, window, falloff, cap, mass,
                      redistribute);

  // When permute_order=true, shuffle engine_row (mimicking layout::regroup moving target video to group 0)
  // and place Q/K/V into engine_row order while passing order[r] = engine_row[r].
  std::vector<std::int32_t> eng_of_logical(rows);
  for (int r = 0; r < rows; ++r) eng_of_logical[r] = permute_order ? ((r + 117) % rows) : r;
  std::vector<__nv_bfloat16> h_q_eng(n_elems), h_k_eng(n_elems), h_v_eng(n_elems);
  for (int r = 0; r < rows; ++r) {
    const int e = eng_of_logical[r];
    for (int h = 0; h < heads; ++h) {
      const std::size_t src = (std::size_t(r) * heads + h) * attn::head_dim;
      const std::size_t dst = (std::size_t(e) * heads + h) * attn::head_dim;
      std::copy_n(h_q.begin() + src, attn::head_dim, h_q_eng.begin() + dst);
      std::copy_n(h_k.begin() + src, attn::head_dim, h_k_eng.begin() + dst);
      std::copy_n(h_v.begin() + src, attn::head_dim, h_v_eng.begin() + dst);
    }
  }
  std::vector<std::int32_t> h_order(std::size_t(heads) * rows);
  for (int h = 0; h < heads; ++h) {
    std::copy(eng_of_logical.begin(), eng_of_logical.end(), h_order.begin() + std::size_t(h) * rows);
  }

  DevBuf d_q(n_elems * sizeof(__nv_bfloat16));
  DevBuf d_k(n_elems * sizeof(__nv_bfloat16));
  DevBuf d_v(n_elems * sizeof(__nv_bfloat16));
  DevBuf d_out(n_elems * sizeof(__nv_bfloat16));
  DevBuf d_times(rows * sizeof(float));
  DevBuf d_order(h_order.size() * sizeof(std::int32_t));
  const std::size_t ws_bytes = attn::workspace_bytes(path, rows, heads);
  DevBuf d_ws(ws_bytes);
  CUDA_CHECK(cudaMemcpy(d_q.data(), h_q_eng.data(), n_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_k.data(), h_k_eng.data(), n_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_v.data(), h_v_eng.data(), n_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_times.data(), h_times.data(), rows * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_order.data(), h_order.data(), h_order.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));

  constexpr float k_log2e = 1.4426950408889634f;
  attn::TemporalBias tara{};
  tara.row_times = static_cast<const float*>(d_times.data());
  tara.target_begin = ta;
  tara.target_end = tb;
  tara.source_begin = sa;
  tara.source_end = sb;
  tara.strength_log2 = strength * k_log2e;
  tara.window = window;
  tara.inv_falloff = 1.f / falloff;
  tara.cap_log2 = cap * k_log2e;
  tara.mass_log2 = std::log2(mass);
  tara.redistribute = redistribute;

  attn::Args args{};
  args.q = static_cast<const __nv_bfloat16*>(d_q.data());
  args.k = static_cast<const __nv_bfloat16*>(d_k.data());
  args.v = static_cast<const __nv_bfloat16*>(d_v.data());
  args.rows = rows;
  args.heads = heads;
  args.device = {facts.sms, facts.smem_per_sm, facts.l2};
  args.path = path;
  args.workspace = d_ws.data();
  args.workspace_bytes = ws_bytes;
  args.out = static_cast<__nv_bfloat16*>(d_out.data());
  args.tara = tara;

  attn::Plan plan{};
  plan.rows.active_rows = rows;
  if (permute_order) plan.order = static_cast<const std::int32_t*>(d_order.data());
  attn::attend(args, plan, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> h_out_eng(n_elems), h_out(n_elems);
  CUDA_CHECK(cudaMemcpy(h_out_eng.data(), d_out.data(), n_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  for (int r = 0; r < rows; ++r) {
    const int e = eng_of_logical[r];
    for (int h = 0; h < heads; ++h) {
      const std::size_t src = (std::size_t(e) * heads + h) * attn::head_dim;
      const std::size_t dst = (std::size_t(r) * heads + h) * attn::head_dim;
      std::copy_n(h_out_eng.begin() + src, attn::head_dim, h_out.begin() + dst);
    }
  }

  double max_err = 0.0;
  for (int h = 0; h < heads; ++h) {
    max_err = std::max(max_err, rel_l2(oracle, h_out, rows, heads, h));
  }
  const char* pname = path == attn::Path::mma_fp8 ? "mma_fp8" : "mma_int8_f16";
  std::printf("attn_tara_dense [%s, %s, %s, mass=%.2f, perm=%d]: max rel L2 = %.4e\n", pname,
              uniform_fastpath ? "uniform128" : "mixed14", redistribute ? "redistribute" : "bias", mass,
              permute_order ? 1 : 0, max_err);
  const double limit = (path == attn::Path::mma_fp8) ? 0.08 : 0.04;
  if (!(max_err < limit))
    throw std::runtime_error(std::string(pname) + " rel L2 " + std::to_string(max_err) + " >= " + std::to_string(limit));
}

}  // namespace

int main() {
  try {
    const gpu::Facts facts = gpu::read(0);
    for (bool uniform : {false, true}) {
      for (bool perm : {false, true}) {
        run_case(facts, attn::Path::mma_int8_f16, true, 0.8f, perm, uniform);
        run_case(facts, attn::Path::mma_int8_f16, true, 1.0f, perm, uniform);
        run_case(facts, attn::Path::mma_int8_f16, false, 1.0f, perm, uniform);
        if (gpu::supported(attn::Path::mma_fp8, facts)) {
          run_case(facts, attn::Path::mma_fp8, true, 0.8f, perm, uniform);
          run_case(facts, attn::Path::mma_fp8, true, 1.0f, perm, uniform);
          run_case(facts, attn::Path::mma_fp8, false, 1.0f, perm, uniform);
        }
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
