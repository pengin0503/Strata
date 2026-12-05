#include <cstdint>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int CH = 64;
constexpr int S  = 128;

inline int kkt_swizzle(int row, int col) noexcept { return col ^ (row & 31); }

float det_f32(uint32_t seed) {
    uint32_t x = seed * 1664525u + 1013904223u;
    x ^= (x >> 16);
    x *= 0x7feb352du;
    x ^= (x >> 15);
    return (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
}

#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
            return 1;                                                       \
        }                                                                   \
    } while (0)

}  // namespace

int main() {
    // 1. Exact 64 KiB LDS ceiling check for RDNA 3 (gfx1101)
    constexpr size_t hip_lds_bytes = 2u * CH * S * sizeof(float);
    static_assert(hip_lds_bytes == 65536u, "HIP XOR-swizzled LDS must be exactly 64 KiB (65,536 B)");
    std::printf("[PASS] 1. HIP XOR-swizzled LDS == %zu B (exact 64.0 KiB RDNA 3 ceiling)\n", hip_lds_bytes);

    // 2. Bijection + 0 bank conflicts on row-staging & column-strided reads (32 banks)
    for (int row = 0; row < CH; ++row) {
        std::array<int, S> seen{};
        for (int col = 0; col < S; ++col) {
            const int sw = kkt_swizzle(row, col);
            CHECK(sw >= 0 && sw < S, "swizzled index out of bounds");
            CHECK(seen[sw] == 0, "swizzle not bijective");
            seen[sw] = 1;
        }
        for (int group = 0; group < S; group += 32) {
            std::array<int, 32> bank_hits{};
            for (int lane = 0; lane < 32; ++lane) {
                const int bank = (row * S + kkt_swizzle(row, group + lane)) & 31;
                CHECK(bank_hits[bank] == 0, "row-staging bank conflict");
                bank_hits[bank] = 1;
            }
        }
    }
    for (int col = 0; col < S; ++col) {
        for (int rbase = 0; rbase < CH; rbase += 32) {
            std::array<int, 32> bank_hits{};
            for (int lane = 0; lane < 32; ++lane) {
                const int r = rbase + lane;
                const int bank = (r * S + kkt_swizzle(r, col)) & 31;
                CHECK(bank_hits[bank] == 0, "column-strided bank conflict");
                bank_hits[bank] = 1;
            }
        }
    }
    std::printf("[PASS] 2. Bijection & 0/32 LDS bank conflicts verified for both row and column access\n");

    // 3. Bitwise-exact Gram matrices A and P (SP = S + 1 unswizzled vs SP = S XOR-swizzled)
    std::vector<float> k_in(CH * S), q_in(CH * S), beta(CH), gcum(CH);
    for (int i = 0; i < CH * S; ++i) {
        k_in[i] = det_f32(1000u + static_cast<uint32_t>(i));
        q_in[i] = det_f32(9000u + static_cast<uint32_t>(i));
    }
    for (int t = 0; t < CH; ++t) {
        beta[t] = 0.5f + det_f32(20000u + static_cast<uint32_t>(t));
        gcum[t] = -0.05f * static_cast<float>(t);
    }

    constexpr int SP_REF = S + 1;
    std::vector<float> ks_ref(CH * SP_REF, 0.0f), qs_ref(CH * SP_REF, 0.0f);
    std::vector<float> ks_hip(CH * S, 0.0f),      qs_hip(CH * S, 0.0f);
    for (int t = 0; t < CH; ++t) {
        for (int j = 0; j < S; ++j) {
            ks_ref[t * SP_REF + j] = k_in[t * S + j];
            qs_ref[t * SP_REF + j] = q_in[t * S + j];
            const int sj = kkt_swizzle(t, j);
            ks_hip[t * S + sj] = k_in[t * S + j];
            qs_hip[t * S + sj] = q_in[t * S + j];
        }
    }

    std::vector<float> A_ref(CH * CH, 0.0f), P_ref(CH * CH, 0.0f);
    std::vector<float> A_hip(CH * CH, 0.0f), P_hip(CH * CH, 0.0f);
    for (int t = 0; t < CH; ++t) {
        for (int s = 0; s <= t; ++s) {
            const float dec = std::exp(gcum[t] - gcum[s]);
            float pq0 = 0.0f, pq1 = 0.0f, hpq0 = 0.0f, hpq1 = 0.0f;
            for (int i = 0; i < S; i += 2) {
                pq0  = std::fma(qs_ref[t * SP_REF + i],     ks_ref[s * SP_REF + i],     pq0);
                pq1  = std::fma(qs_ref[t * SP_REF + i + 1], ks_ref[s * SP_REF + i + 1], pq1);
                hpq0 = std::fma(qs_hip[t * S + kkt_swizzle(t, i)],     ks_hip[s * S + kkt_swizzle(s, i)],     hpq0);
                hpq1 = std::fma(qs_hip[t * S + kkt_swizzle(t, i + 1)], ks_hip[s * S + kkt_swizzle(s, i + 1)], hpq1);
            }
            P_ref[t * CH + s] = (pq0 + pq1) * dec;
            P_hip[t * CH + s] = (hpq0 + hpq1) * dec;
            if (s < t) {
                float pk0 = 0.0f, pk1 = 0.0f, hpk0 = 0.0f, hpk1 = 0.0f;
                for (int i = 0; i < S; i += 2) {
                    pk0  = std::fma(ks_ref[t * SP_REF + i],     ks_ref[s * SP_REF + i],     pk0);
                    pk1  = std::fma(ks_ref[t * SP_REF + i + 1], ks_ref[s * SP_REF + i + 1], pk1);
                    hpk0 = std::fma(ks_hip[t * S + kkt_swizzle(t, i)],     ks_hip[s * S + kkt_swizzle(s, i)],     hpk0);
                    hpk1 = std::fma(ks_hip[t * S + kkt_swizzle(t, i + 1)], ks_hip[s * S + kkt_swizzle(s, i + 1)], hpk1);
                }
                A_ref[t * CH + s] = (pk0 + pk1) * dec * beta[t];
                A_hip[t * CH + s] = (hpk0 + hpk1) * dec * beta[t];
            }
        }
    }
    CHECK(std::memcmp(A_ref.data(), A_hip.data(), A_ref.size() * sizeof(float)) == 0, "A matrix bitwise mismatch");
    CHECK(std::memcmp(P_ref.data(), P_hip.data(), P_ref.size() * sizeof(float)) == 0, "P matrix bitwise mismatch");
    std::printf("[PASS] 3. Gram matrices A and P are bitwise-identical (memcmp == 0, Delta-KLD == 0)\n");
    std::printf("ALL RX7800XT GDN XOR-SWIZZLE TESTS PASSED.\n");
    return 0;
}
