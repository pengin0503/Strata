#pragma once

// Opt-in Gemma 4 E4B/E2B PLE fusion guard (STRATA_GEMMA4_PLE_FUSE=1, default OFF).
// Enables GELU+MUL fusion for prefill & decode and PLE >= Q5_K / BF16 weight floor checks.

#include "common.cuh"

static inline bool ggml_cuda_gemma4_ple_fuse_enabled() noexcept {
    static const bool enabled = strata_gemma4_env_flag_is_one("STRATA_GEMMA4_PLE_FUSE");
    return enabled;
}

static inline bool ggml_cuda_gemma4_ple_weight_meets_floor(ggml_type t) noexcept {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 ||
           t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q5_K;
}
