#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include "strata/kernels/octave_kv_gfx1101.hpp"
#include "strata/kernels/ngq2_ple_avx512.hpp"

int main() {
    using namespace strata::kernels;

    assert(!octave_gfx1101::octave_kv_gfx1101_enabled());
    assert(octave_gfx1101::is_octave_rdna3_arch_supported("gfx1100"));
    assert(octave_gfx1101::is_octave_rdna3_arch_supported("gfx1101"));
    assert(!octave_gfx1101::is_octave_rdna3_arch_supported("gfx1030"));
    assert(octave_gfx1101::kGfx1101WmmaSplits == 120);

    std::vector<float> v(64);
    for (int i = 0; i < 64; ++i) v[i] = std::sin(static_cast<float>(i) * 0.37f);
    std::vector<float> orig = v;
    octave_gfx1101::fwht_inplace(v.data(), 64);
    octave_gfx1101::fwht_inplace(v.data(), 64);
    for (int i = 0; i < 64; ++i) {
        assert(std::fabs(v[i] - orig[i]) < 1e-5f);
    }

    for (int bits : {3, 4}) {
        std::vector<float> x = orig;
        octave_gfx1101::fwht_inplace(x.data(), 64);
        std::vector<uint8_t> codes(64);
        float scale = octave_gfx1101::quantize_block_norm_preserving(x.data(), 64, bits, codes.data());
        std::vector<float> x_hat(64);
        octave_gfx1101::dequantize_block(codes.data(), 64, bits, scale, x_hat.data());

        double norm2 = 0.0, dot = 0.0;
        for (int i = 0; i < 64; ++i) {
            norm2 += static_cast<double>(x[i]) * x[i];
            dot   += static_cast<double>(x[i]) * x_hat[i];
        }
        assert(std::fabs(dot - norm2) < 1e-4);
    }

    assert(!ngq2_ple::ngq2_ple_avx512_enabled());
    assert(ngq2_ple::kQwen4RowBytes == 512);

    alignas(64) float tlut[512][2];
    for (int i = 0; i < 512; ++i) {
        tlut[i][0] = (static_cast<float>(i % 17) - 8.0f) * 0.125f;
        tlut[i][1] = (static_cast<float>((i * 3) % 19) - 9.0f) * 0.125f;
    }

    for (int dim : {160, 2048}) {
        const int n_bytes = dim / 4;
        std::vector<uint8_t> sym(n_bytes);
        for (int i = 0; i < n_bytes; ++i) sym[i] = static_cast<uint8_t>((i * 73 + 19) & 0xFF);

        const uint16_t gain_bf16 = 0x3FC0u;
        std::vector<float> out_ref(dim), out_fast(dim);
        ngq2_ple::decode_ngq2_row_scalar(sym.data(), dim, gain_bf16, tlut, out_ref.data());
        ngq2_ple::decode_ngq2_row(sym.data(), dim, gain_bf16, tlut, out_fast.data());
        for (int i = 0; i < dim; ++i) {
            assert(std::fabs(out_ref[i] - out_fast[i]) < 1e-6f);
        }
    }

    std::cout << "v9_kernels_test: ALL PASSED\n";
    return 0;
}
