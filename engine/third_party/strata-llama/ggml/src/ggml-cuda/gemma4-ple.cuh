#pragma once

// Opt-in Gemma 4 E4B/E2B PLE fusion guard (STRATA_GEMMA4_PLE_FUSE=1, default OFF).
// Enables GELU+MUL fusion for prefill & decode and PLE >= Q5_K / BF16 weight floor checks.

#include "common.cuh"

#include <cstdlib>

static inline bool ggml_cuda_gemma4_ple_fuse_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
#if defined(_WIN32) && defined(_MSC_VER)
        char* buf = nullptr;
        size_t len = 0;
        if (_dupenv_s(&buf, &len, "STRATA_GEMMA4_PLE_FUSE") != 0 || buf == nullptr) {
            return false;
        }
        const bool on = (buf[0] == '1' && buf[1] == '\0');
        std::free(buf);
        return on;
#else
        const char* env = std::getenv("STRATA_GEMMA4_PLE_FUSE");
        return env != nullptr && env[0] == '1' && env[1] == '\0';
#endif
    }();
    return enabled;
}

static inline bool ggml_cuda_gemma4_ple_weight_meets_floor(ggml_type t) noexcept {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 ||
           t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q5_K;
}
