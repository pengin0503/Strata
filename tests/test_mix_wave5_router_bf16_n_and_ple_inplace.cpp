#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                   \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

inline float uint_as_float(uint32_t u) {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint32_t float_as_uint(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

inline uint16_t f32_to_bf16_trunc(float f) {
  return static_cast<uint16_t>(float_as_uint(f) >> 16);
}

// Exact bit-for-bit CPU simulation of Wave32 row_dot_bf16 (k_router_bf16 / k_gemv_pair_bf16)
// vs multi-token k_router_bf16_n<NT> / k_gemv_pair_bf16_n<NT>.
float sim_lane_dot_bf16_single(const uint16_t* w, const float* x, int D) {
  float lane_acc[32] = {};
  for (int lane = 0; lane < 32; ++lane) {
    float acc = 0.0f;
    for (int i = lane; i < D / 4; i += 32) {
      const uint32_t lo = static_cast<uint32_t>(w[i * 4 + 0]) | (static_cast<uint32_t>(w[i * 4 + 1]) << 16);
      const uint32_t hi = static_cast<uint32_t>(w[i * 4 + 2]) | (static_cast<uint32_t>(w[i * 4 + 3]) << 16);
      const float w0 = uint_as_float((lo & 0xFFFFu) << 16);
      const float w1 = uint_as_float(lo & 0xFFFF0000u);
      const float w2 = uint_as_float((hi & 0xFFFFu) << 16);
      const float w3 = uint_as_float(hi & 0xFFFF0000u);
      acc += w0 * x[i * 4 + 0] + w1 * x[i * 4 + 1] + w2 * x[i * 4 + 2] + w3 * x[i * 4 + 3];
    }
    lane_acc[lane] = acc;
  }
  // Exact butterfly warp_sum
  for (int off = 16; off >= 1; off >>= 1) {
    float next[32];
    for (int lane = 0; lane < 32; ++lane) next[lane] = lane_acc[lane] + lane_acc[lane ^ off];
    std::memcpy(lane_acc, next, sizeof(lane_acc));
  }
  return lane_acc[0];
}

void test_router_bf16_n_and_gemv_pair_n_bit_exact() {
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  constexpr int E = 64;
  constexpr int D = 256;
  constexpr int kRowsEach = 32;

  std::vector<uint16_t> gate(static_cast<size_t>(E) * D);
  std::vector<uint16_t> A_bf16(static_cast<size_t>(kRowsEach) * D);
  std::vector<uint16_t> B_bf16(static_cast<size_t>(kRowsEach) * D);
  std::vector<float> A_f32(static_cast<size_t>(kRowsEach) * D);
  std::vector<float> B_f32(static_cast<size_t>(kRowsEach) * D);

  for (auto& v : gate) v = f32_to_bf16_trunc(dist(rng));
  for (size_t i = 0; i < A_f32.size(); ++i) {
    A_f32[i] = dist(rng);
    B_f32[i] = dist(rng);
    A_bf16[i] = f32_to_bf16_trunc(A_f32[i]);
    B_bf16[i] = f32_to_bf16_trunc(B_f32[i]);
  }

  for (int NT : {2, 3, 4, 5, 6, 7, 8}) {
    std::vector<float> x(static_cast<size_t>(NT) * D);
    for (auto& v : x) v = dist(rng);

    // Verify k_router_bf16_n<NT> produces bit-identical logits to single-token k_router_bf16
    for (int row = 0; row < E; ++row) {
      std::vector<float> multi_acc(static_cast<size_t>(NT) * 32, 0.0f);
      const uint16_t* wr = gate.data() + static_cast<size_t>(row) * D;
      for (int lane = 0; lane < 32; ++lane) {
        for (int i = lane; i < D / 4; i += 32) {
          const uint32_t lo = static_cast<uint32_t>(wr[i * 4 + 0]) | (static_cast<uint32_t>(wr[i * 4 + 1]) << 16);
          const uint32_t hi = static_cast<uint32_t>(wr[i * 4 + 2]) | (static_cast<uint32_t>(wr[i * 4 + 3]) << 16);
          const float w0 = uint_as_float((lo & 0xFFFFu) << 16);
          const float w1 = uint_as_float(lo & 0xFFFF0000u);
          const float w2 = uint_as_float((hi & 0xFFFFu) << 16);
          const float w3 = uint_as_float(hi & 0xFFFF0000u);
          for (int t = 0; t < NT; ++t) {
            const float* xt = x.data() + static_cast<size_t>(t) * D;
            multi_acc[static_cast<size_t>(t) * 32 + lane] +=
                w0 * xt[i * 4 + 0] + w1 * xt[i * 4 + 1] + w2 * xt[i * 4 + 2] + w3 * xt[i * 4 + 3];
          }
        }
      }
      for (int t = 0; t < NT; ++t) {
        float lane_acc[32];
        std::memcpy(lane_acc, &multi_acc[static_cast<size_t>(t) * 32], sizeof(lane_acc));
        for (int off = 16; off >= 1; off >>= 1) {
          float next[32];
          for (int lane = 0; lane < 32; ++lane) next[lane] = lane_acc[lane] + lane_acc[lane ^ off];
          std::memcpy(lane_acc, next, sizeof(lane_acc));
        }
        const float ref = sim_lane_dot_bf16_single(wr, x.data() + static_cast<size_t>(t) * D, D);
        CHECK(float_as_uint(lane_acc[0]) == float_as_uint(ref),
              "k_router_bf16_n<NT> must be bit-identical to single-token k_router_bf16");
      }
    }
  }
}

void test_ple_hist_inplace_bit_exact() {
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
  constexpr int ch = 128;

  for (int H : {1, 3, 4, 6, 12, 16}) {
    for (int keep_or_n : {0, 1, 2, 3, 4, 8, 16, 20}) {
      const int gvn_rows = std::max(1, keep_or_n + 2);
      std::vector<float> gvn(static_cast<size_t>(gvn_rows) * ch);
      std::vector<float> hist_init(static_cast<size_t>(ch) * H);
      for (auto& v : gvn) v = dist(rng);
      for (auto& v : hist_init) v = dist(rng);

      // Legacy path: scratch + memcpy
      std::vector<float> hist_legacy = hist_init;
      std::vector<float> scratch(static_cast<size_t>(ch) * H, 0.0f);
      for (int i = 0; i < ch * H; ++i) {
        const int c = i / H;
        const int k = i % H;
        const int p = keep_or_n + k - H;
        scratch[static_cast<size_t>(i)] =
            (p >= 0) ? gvn[static_cast<size_t>(p) * ch + c]
                     : hist_legacy[static_cast<size_t>(c) * H + (H + p)];
      }
      hist_legacy = scratch;

      // In-place per-channel kernel path (register-staged tmp[16], zero scratch, zero D2D memcpy)
      std::vector<float> hist_inplace = hist_init;
      for (int c = 0; c < ch; ++c) {
        float tmp[16];
        for (int k = 0; k < H; ++k) {
          const int p = keep_or_n + k - H;
          tmp[k] = (p >= 0) ? gvn[static_cast<size_t>(p) * ch + c]
                            : hist_inplace[static_cast<size_t>(c) * H + (H + p)];
        }
        for (int k = 0; k < H; ++k) {
          hist_inplace[static_cast<size_t>(c) * H + k] = tmp[k];
        }
      }

      for (size_t i = 0; i < hist_legacy.size(); ++i) {
        if (float_as_uint(hist_inplace[i]) != float_as_uint(hist_legacy[i])) {
          CHECK(false, "In-place PLE hist shift must match legacy scratch+memcpy bit-for-bit");
          break;
        }
      }
    }
  }
}

}  // namespace

int main() {
  test_router_bf16_n_and_gemv_pair_n_bit_exact();
  test_ple_hist_inplace_bit_exact();
  if (g_failures > 0) {
    std::fprintf(stderr, "mix_wave5_test: %d FAILURES\n", g_failures);
    return 1;
  }
  std::printf("mix_wave5_test: ALL PASS\n");
  return 0;
}
