// include/strata/core/geometries/q4_27b_dense.hpp
// Day-0 Ready compiled geometry for Qwen4-27B Dense (opt-in via -DSTRATA_GEOMETRY=q4_27b_dense).
// Supports 64 layers (48 GDN + 16 QSA/Full 3:1), hidden 5120, GQA 24:4 (head_dim 256), vocab 248320.
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "q4_27b_dense";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g;
    g.n_embd = 5120;
    g.n_layers = 64;
    g.qsa_interval = 4;               // 48 GDN + 16 QSA/Full (3:1)
    g.n_vocab = 248320;
    g.n_head = 24;
    g.n_head_kv = 4;                  // GQA 6:1
    g.head_dim = 256;
    g.n_rot = 64;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 48;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_state_size * g.ssm_v_heads;  // 10240
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;  // 6144
    g.hc = 4;                         // Gated Residual (runtime override to 0 for Qwen3.8-27B proxy)
    g.hc_lr = 320;                    // 5120 / 16 = 320 (multiple of 64)
    g.n_expert = 0;                   // Dense SwiGLU
    g.n_expert_used = 0;
    g.n_ff = 14336;                   // Runtime supports 14336 / 17408 dynamically
    g.n_ff_shexp = 14336;
    g.n_mtp_layers = 1;               // blk.64 MTP (falls back to 0 when absent)
    return g;
}();

}  // namespace strata::core
