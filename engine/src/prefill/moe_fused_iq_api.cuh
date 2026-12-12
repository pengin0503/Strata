// Modular fragment of src/prefill/moe_fused_iq.cu: public API (native_supported, quantize_act_native, experts_native).
// RX 7800 XT (gfx1101, Wave32, 60 CUs, 64 MiB Infinity Cache, ROCm 10.2 / HIP) exclusive.

// HIP builds have no CUDA staging-fallback kernels; always 0.
int staged_blob_fallbacks() {
    return 0;
}

bool gfx12_iq2s_default() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_IQ2S");
        const char* all = std::getenv("STRATA_PF_FUSED");
        return strata::core::kGfx12PromptDefaultsOn && !(v != nullptr && v[0] == '0') && !(all != nullptr && all[0] == '0');
    }();
    return on;
}

static bool gfx12_iq2x_default() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_IQ2X");
        const char* all = std::getenv("STRATA_PF_FUSED");
        return strata::core::kGfx12PromptDefaultsOn && !(v != nullptr && v[0] == '0') && !(all != nullptr && all[0] == '0');
    }();
    return on;
}

bool native_supported(int gu_type, int d_type) {
    static const bool off = [] {   // STRATA_PF_FUSED_NATIVE=0: the native packs keep MMQ under STRATA_PF_FUSED=1 (A/B)
        const char* v = std::getenv("STRATA_PF_FUSED_NATIVE");
        return v != nullptr && v[0] == '0';
    }();
    static const int env_set = [] {
        const char* v = std::getenv("STRATA_PF_FUSED");
        return v == nullptr || v[0] == '\0' ? -1 : (v[0] == '1' ? 1 : 0);
    }();
    // the small-card prompt path (pf_fused_override.hpp) reads an unset STRATA_PF_FUSED as 1
    const int env = strata::prefill::pf_fused_env_effective(env_set, strata::prefill::pf_fused_override().load(std::memory_order_relaxed));
    if (off || env == 0 || !gu_covered(gu_type)) return false;
    if (strata::prefill::pf_fused_override().load(std::memory_order_relaxed) == 0) return false;

    // Trellis pairs (opt-in STRATA_PF_FUSED_TQ=1 / STRATA_PF_TQ_G1151): whole 128-value blocks along both K.
    if (is_tq(gu_type) || is_tq(d_type)) {
        constexpr bool geo_ok = D_ROWS_K <= D_ROWS_N && D_ROWS_K % 128 == 0 && GU_ROWS_K % 128 == 0;
        const DevInfo& d = dev_info();
        return geo_ok && d.ok && tq_hip_pair(d, gu_type == T_TQK6 && d_type == T_TQK7, gu_type == T_TQ2_T && d_type == T_TQ2_T);
    }
    // Q8_0 gate/up (opt-in STRATA_PF_FUSED_Q8GU=1): with a Q8_0 down only.
    if (gu_type == T_Q8_0) {
        const DevInfo& d = dev_info();
        return d_type == T_Q8_0 && d.ok && d.w12 && q8gu_hip_requested();
    }
    // Q6_K gate/up (opt-in STRATA_PF_FUSED_Q6K=1): with a Q8_0 down only.
    if (gu_type == T_Q6_K) {
        const DevInfo& d = dev_info();
        return d_type == T_Q8_0 && d.ok && d.w12 && q6k_hip_requested();
    }
    // STRATA_PF_MOE_FUSED_DEQUANT=1 (opt-in, default OFF, gfx11 WMMA): fused on-the-fly dequant+WMMA GEMM
    // (native_h11p_kernel) for both gate/up and 256-value super-block down formats when D_ROWS_K % 256 == 0.
    if constexpr (D_ROWS_K % 256 == 0) {
        static const bool pf_fd = [] {
            const char* v = std::getenv("STRATA_PF_MOE_FUSED_DEQUANT");
            return v != nullptr && v[0] == '1';
        }();
        if (pf_fd) {
            const DevInfo& d = dev_info();
            if (d.ok && d.g11_wmma && !d.w12 && h11p_takes_pair(gu_type, d_type)) return true;
        }
    }
    // NVFP4 / NVFP4 pair on gfx11 WMMA (STRATA_PF_F16=2): native_h11p_kernel<T_NVFP4>.
    if (gu_type == T_NVFP4 || d_type == T_NVFP4) {
        static const bool mode_ok = [] {
            const char* v = std::getenv("STRATA_PREFILL_NVFP4");
            return v == nullptr || v[0] == '\0' || std::strcmp(v, "w4a8") == 0;
        }();
        const DevInfo& d = dev_info();
        return gu_type == T_NVFP4 && d_type == T_NVFP4 && mode_ok && d.ok && d.g11_wmma && !d.w12 && h11p_wanted();
    }
    if (env < 0 && gu_type != T_IQ3_S && gu_type != T_IQ3_XXS && !(gu_type == T_Q2_0 && strata::core::kGfx12PromptDefaultsOn) &&
        !(gfx12_iq2s_default() && (gu_type == T_IQ2_S || gu_type == T_IQ4_XS)) &&
        !(gfx12_iq2x_default() && (gu_type == T_IQ2_XXS || gu_type == T_IQ2_XS))) {
        return false;
    }
    const DevInfo& d = dev_info();
    if (d.w12 && gu_type == T_Q2_0 && d_type == T_Q8_0 && !kq_on()) return false;
    if (d.w12 && d_type == T_Q8_0 && !kq_on() && !q8d_hip_requested()) return false;
    if (!d.ok || !d_covered_on(d_type, d)) return false;
    if (env < 0) return d.w12;
    return requested() || d.w12;
}

void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    if (rows <= 0) return;
    const int64_t nblk = rows * (cols / 64);
    quant_act_nat_kernel<<<blocks(nblk, 8), 256, 0, (hipStream_t) stream>>>(x, nblk, (uint8_t*) xa);
    ck(hipGetLastError(), "quantize_act_native");
}

// Per-host-thread flags for FP16 down rows (STRATA_PF_DM16) and P1A / h11p FP16 inputs.
static thread_local bool g_dm16_want = false, g_dm16_used = false;
void want_dm_f16(bool on) { g_dm16_want = on; }
bool dm_f16_used() { return g_dm16_used; }

static thread_local const void* g_p1a_x16 = nullptr;
static thread_local size_t g_p1a_h_bytes = 0;
static thread_local bool g_p1a_used = false;

bool p1a_wanted() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_P1A");
        return v != nullptr && v[0] == '1' && v[1] == '\0' && dev_info().g11_wmma;
    }();
    return on;
}

[[maybe_unused]] static bool p1a_l2() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_P1A_L2");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

bool h11p_wanted() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_F16");
        const char* fd = std::getenv("STRATA_PF_MOE_FUSED_DEQUANT");
        const bool fd_on = (D_ROWS_K % 256 == 0) && fd != nullptr && fd[0] == '1';
        return ((v != nullptr && v[0] == '2') || fd_on) && dev_info().g11_wmma && !dev_info().w12;
    }();
    return on;
}

bool h11p_takes_pair(int gu_type, int d_type) {
    if (!h11p_wanted()) return false;
    if (gu_type == T_NVFP4 && d_type == T_NVFP4) return true;
    const bool gu_ok = gu_type == T_IQ2_XXS || gu_type == T_IQ2_XS || gu_type == T_IQ2_S ||
                       gu_type == T_IQ3_XXS || gu_type == T_IQ3_S || gu_type == T_IQ4_XS ||
                       gu_type == T_Q2_0 || gu_type == T_Q4_K || gu_type == T_Q5_K;
    bool d_ok = d_type == T_Q2_0 || d_type == T_IQ4_NL || d_type == T_Q5_0 || d_type == T_Q5_1 || d_type == T_Q8_0;
    if constexpr (D_ROWS_K % 256 == 0) {
        static const bool fd_on = [] {
            const char* v = std::getenv("STRATA_PF_MOE_FUSED_DEQUANT");
            return v != nullptr && v[0] == '1';
        }();
        if (fd_on) {
            d_ok = d_ok || d_type == T_IQ2_XXS || d_type == T_IQ2_XS || d_type == T_IQ2_S ||
                   d_type == T_IQ3_XXS || d_type == T_IQ3_S || d_type == T_IQ4_XS ||
                   d_type == T_Q4_K || d_type == T_Q5_K;
        }
    }
    return gu_ok && d_ok;
}

void p1a_input(const void* x16, size_t h_bytes) {
    g_p1a_x16 = (p1a_wanted() || h11p_wanted()) ? x16 : nullptr;
    g_p1a_h_bytes = g_p1a_x16 != nullptr ? h_bytes : 0;
}

bool p1a_used() { return g_p1a_used; }

bool p1a_takes_pair(int gu_type, int d_type) { return p1a_wanted() && p1a::takes(gu_type, d_type, p1a_l2()); }

// Per-host-thread Hadamard-folded down rotation sign vector.
static thread_local const float* g_rot_signs = nullptr;
static thread_local bool g_rot_on = false;
void set_down_rotation(bool on, const float* signs) { g_rot_on = on; g_rot_signs = on ? signs : nullptr; }

void hadamard128_rows(float* x, int64_t rows, int64_t cols, const float* signs, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) { std::fprintf(stderr, "hadamard128_rows: %lld columns are not whole 128-value blocks\n", (long long) cols); std::exit(1); }
    const int64_t nblk = rows * (cols / 128);
    hadamard128_kernel<<<blocks(nblk, 8), 256, 0, (hipStream_t) stream>>>(x, nblk, (int) cols, signs);
    ck(hipGetLastError(), "hadamard128_rows");
}

void experts_native(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream) {
    g_dm16_used = false;
    g_p1a_used = false;
    if (b.e1 <= b.e0 || n <= 0) return;
    const DevInfo& d = dev_info();
    if (!d.ok || !gu_covered(g.gu_type) || !d_covered_on(g.d_type, d)) {
        std::fprintf(stderr, "prefill fused experts (native): types %d / %d are not covered here\n", g.gu_type, g.d_type);
        std::exit(1);
    }
    const hipStream_t s = (hipStream_t) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);

    // STRATA_PF_P1A=1 (gfx11 WMMA): gate/up and down on moe_p1a.cu's kernels, H as FP16 in `ha`, down rows as FP16 in `dm`.
    if (g_p1a_x16 != nullptr && g_dm16_want && !g_rot_on && d.g11_wmma && p1a::takes(g.gu_type, g.d_type, p1a_l2()) && tiles <= 65535 &&
        (size_t) n * kMoeFF * 2 <= g_p1a_h_bytes) {
        p1a::gate_up(b, g, tb.ts, tb.tiles, tb.off, tiles, g_p1a_x16, src, ha, s);
        p1a::down(b, g, tb.ts, tb.tiles, tb.off, tiles, ha, dm, s);
        g_dm16_used = true;
        g_p1a_used = true;
        ck(hipGetLastError(), "experts_native (P1A)");
        return;
    }

    // STRATA_PF_F16=2 / STRATA_PF_MOE_FUSED_DEQUANT=1 (gfx11 WMMA): 128-token pair FP16 WMMA kernel (native_h11p_kernel).
    if (h11p_wanted() && g_p1a_x16 != nullptr && !g_rot_on && d.g11_wmma && h11p_takes_pair(g.gu_type, g.d_type) &&
        (size_t) n * kMoeFF * 2 <= g_p1a_h_bytes) {
        const int64_t gp_gu_items = (tiles / 2 + (b.e1 - b.e0)) * (GU_ROWS_N / NW_ROWS);
        const int64_t gp_d_items = (tiles / 2 + (b.e1 - b.e0)) * (D_ROWS_N / NW_ROWS);
        const _Float16* x16 = (const _Float16*) g_p1a_x16;
        _Float16* h16 = (_Float16*) ha;
        const bool d16_h = g_dm16_want;
        g_dm16_used = d16_h;
#define STRATA_NH_GU(T) native_h11p_kernel<T, true, false><<<(unsigned) std::min<int64_t>(gp_gu_items, (int64_t) d.sms * nh_blocks_wgp<T, true, false>()), NW_THREADS, 0, s>>>(b, g, tb, x16, src, h16, nullptr)
        switch (g.gu_type) {
            case T_IQ2_XXS: STRATA_NH_GU(T_IQ2_XXS); break;
            case T_IQ2_XS: STRATA_NH_GU(T_IQ2_XS); break;
            case T_IQ2_S: STRATA_NH_GU(T_IQ2_S); break;
            case T_IQ3_XXS: STRATA_NH_GU(T_IQ3_XXS); break;
            case T_IQ3_S: STRATA_NH_GU(T_IQ3_S); break;
            case T_Q2_0: STRATA_NH_GU(T_Q2_0); break;
            case T_Q4_K: STRATA_NH_GU(T_Q4_K); break;
            case T_Q5_K: STRATA_NH_GU(T_Q5_K); break;
            case T_NVFP4: STRATA_NH_GU(T_NVFP4); break;
            default: STRATA_NH_GU(T_IQ4_XS); break;
        }
#undef STRATA_NH_GU
#define STRATA_NH_D(T) do { \
    if (d16_h) native_h11p_kernel<T, false, true><<<(unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh_blocks_wgp<T, false, true>()), NW_THREADS, 0, s>>>(b, g, tb, h16, src, nullptr, dm); \
    else native_h11p_kernel<T, false, false><<<(unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh_blocks_wgp<T, false, false>()), NW_THREADS, 0, s>>>(b, g, tb, h16, src, nullptr, dm); \
} while (0)
        if (g.d_type == T_Q2_0) STRATA_NH_D(T_Q2_0);
        else if (g.d_type == T_Q5_0) STRATA_NH_D(T_Q5_0);
        else if (g.d_type == T_Q5_1) STRATA_NH_D(T_Q5_1);
        else if (g.d_type == T_Q8_0) STRATA_NH_D(T_Q8_0);
        else if (g.d_type == T_NVFP4) STRATA_NH_D(T_NVFP4);
        else if constexpr (D_ROWS_K % 256 == 0) {
            if (g.d_type == T_IQ2_XXS) STRATA_NH_D(T_IQ2_XXS);
            else if (g.d_type == T_IQ2_XS) STRATA_NH_D(T_IQ2_XS);
            else if (g.d_type == T_IQ2_S) STRATA_NH_D(T_IQ2_S);
            else if (g.d_type == T_IQ3_XXS) STRATA_NH_D(T_IQ3_XXS);
            else if (g.d_type == T_IQ3_S) STRATA_NH_D(T_IQ3_S);
            else if (g.d_type == T_IQ4_XS) STRATA_NH_D(T_IQ4_XS);
            else if (g.d_type == T_Q4_K) STRATA_NH_D(T_Q4_K);
            else if (g.d_type == T_Q5_K) STRATA_NH_D(T_Q5_K);
            else STRATA_NH_D(T_IQ4_NL);
        } else STRATA_NH_D(T_IQ4_NL);
#undef STRATA_NH_D
        ck(hipGetLastError(), "experts_native (h11p)");
        return;
    }

    // W (X1): LDS alias of H tile + occupancy launch for non-spilling formats (STRATA_PF_KQ_OCC=1 extends to K-quants).
#ifdef STRATA_W_NO_OCC
    const bool occ_gu = false, occ_d = false;
#else
    static const bool kq_occ = [] { const char* v = std::getenv("STRATA_PF_KQ_OCC"); return v != nullptr && v[0] == '1'; }();
    const bool occ_gu = g.gu_type == T_IQ2_XXS || g.gu_type == T_IQ2_XS || g.gu_type == T_IQ2_S ||
                        g.gu_type == T_IQ3_XXS || g.gu_type == T_IQ3_S || g.gu_type == T_IQ4_XS || g.gu_type == T_Q2_0 ||
                        (kq_occ && (g.gu_type == T_Q4_K || g.gu_type == T_Q5_K || g.gu_type == T_Q6_K));
    const bool occ_d = g.d_type == T_Q2_0 || g.d_type == T_Q8_0 || g.d_type == T_IQ4_NL ||
                       (kq_occ && (g.d_type == T_Q5_1 || g.d_type == T_Q5_K || g.d_type == T_Q6_K || g.d_type == T_Q4_K));
#endif
    if (d.w12 && (reinterpret_cast<uintptr_t>(dm) & 15) != 0) {
        std::fprintf(stderr, "prefill fused experts (native): the down rows (%p) must be 16-byte aligned\n", (void*) dm);
        std::exit(1);
    }
    const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / NW_ROWS),
                                                       (int64_t) d.sms * (occ_gu ? occ_blocks(d.w12, g.gu_type, true) : wgp_blocks(d.occ)));
    const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / NW_ROWS),
                                                      (int64_t) d.sms * (occ_d ? occ_blocks(d.w12, g.d_type, false) : wgp_blocks(d.occ)));
    const uint8_t* xa8 = (const uint8_t*) xa;
    uint8_t* ha8 = (uint8_t*) ha;
#define STRATA_NW_GU(T) do { if (occ_gu) native_w11_kernel<T, true, true, NW_LB><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); else native_w11_kernel<T, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); } while (0)
    // STRATA_PF_F16=1: gfx11 FP16 matrix cores (moe_f16_kq.cu + native_f16_kernel).
    const bool f16 = !d.w12 && f16::requested();
    const bool f16_q8d = !f16 && g.d_type == T_Q8_0 && q8d_f16_default(d);
    const bool f16_wide = f16::pick_bn(n, n_expert) == 2 * kTileRows;
    const bool d16 = g_dm16_want && ((f16 && (f16kq::covers_down(g.d_type) || f16_d(g.d_type))) || f16_q8d);
    g_dm16_used = d16;
#define STRATA_F16_LAUNCH(T, GU, NFB, ACT, OUT, DM) do { \
    const unsigned grid_f = (unsigned) std::max<int64_t>(1, tiles * (NFB)); \
    if (d16 && !(GU)) { \
        if (f16_wide) native_f16_kernel<T, GU, 2 * kTileRows, !(GU)><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
        else native_f16_kernel<T, GU, kTileRows, !(GU)><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
    } else if (f16_wide) native_f16_kernel<T, GU, 2 * kTileRows><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
    else native_f16_kernel<T, GU, kTileRows><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
} while (0)
    if (f16 && f16kq::covers(g.gu_type)) f16kq::gate_up(b, g, tb.ts, tb.tiles, tb.off, n, n_expert, tiles, xa8, src, ha8, s);
    else if (f16 && f16_gu(g.gu_type)) {
#define STRATA_F16_GU(T) STRATA_F16_LAUNCH(T, true, f16::GU_NFB, xa8, ha8, nullptr)
        switch (g.gu_type) {
            case T_IQ2_XXS: STRATA_F16_GU(T_IQ2_XXS); break;
            case T_IQ2_XS: STRATA_F16_GU(T_IQ2_XS); break;
            case T_IQ2_S: STRATA_F16_GU(T_IQ2_S); break;
            case T_IQ3_XXS: STRATA_F16_GU(T_IQ3_XXS); break;
            case T_IQ3_S: STRATA_F16_GU(T_IQ3_S); break;
            default: STRATA_F16_GU(T_IQ4_XS); break;
        }
#undef STRATA_F16_GU
    } else switch (g.gu_type) {
        case T_IQ2_XXS: STRATA_NW_GU(T_IQ2_XXS); break;
        case T_IQ2_XS: STRATA_NW_GU(T_IQ2_XS); break;
        case T_IQ2_S: STRATA_NW_GU(T_IQ2_S); break;
        case T_IQ3_XXS: STRATA_NW_GU(T_IQ3_XXS); break;
        case T_IQ3_S: STRATA_NW_GU(T_IQ3_S); break;
        case T_Q2_0: STRATA_NW_GU(T_Q2_0); break;
        case T_Q4_K: STRATA_NW_GU(T_Q4_K); break;
        case T_Q5_K: STRATA_NW_GU(T_Q5_K); break;
        case T_Q8_0: native_w11_kernel<T_Q8_0, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); break;
        case T_Q6_K: native_w11_kernel<T_Q6_K, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); break;
        case T_TQK6: native_w11_kernel<T_TQK6, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, g_rot_on ? dm : nullptr); break;
        case T_TQ2_T: native_w11_kernel<T_TQ2_T, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, g_rot_on ? dm : nullptr); break;
        default: STRATA_NW_GU(T_IQ4_XS); break;
    }
#undef STRATA_NW_GU
#define STRATA_NW_D(T) do { if (occ_d) native_w11_kernel<T, false, true, NW_LB><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm); else native_w11_kernel<T, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm); } while (0)
    if (f16 && f16kq::covers_down(g.d_type)) f16kq::down(b, g, tb.ts, tb.tiles, tb.off, n, n_expert, tiles, ha8, dm, s, d16);
    else if ((f16 && f16_d(g.d_type)) || f16_q8d) {
        if (g.d_type == T_Q2_0) STRATA_F16_LAUNCH(T_Q2_0, false, f16::D_NFB, ha8, nullptr, dm);
        else if (g.d_type == T_Q8_0) STRATA_F16_LAUNCH(T_Q8_0, false, f16::D_NFB, ha8, nullptr, dm);
        else if (g.d_type == T_Q5_0) STRATA_F16_LAUNCH(T_Q5_0, false, f16::D_NFB, ha8, nullptr, dm);
        else STRATA_F16_LAUNCH(T_IQ4_NL, false, f16::D_NFB, ha8, nullptr, dm);
    } else if (g.d_type == T_TQK7 || g.d_type == T_TQ2_T) {
        if (g_rot_on) {
            const int64_t nw = n * (D_ROWS_K / 128);
            rot_quant_h_kernel<<<blocks(nw, 8), 256, 0, s>>>(dm, tb.off, b.e0, b.e1, n, g_rot_signs, ha8);
        }
        if (g.d_type == T_TQK7) native_w11_kernel<T_TQK7, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
        else native_w11_kernel<T_TQ2_T, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
    }
    else if (g.d_type == T_Q2_0) STRATA_NW_D(T_Q2_0);
    else if (g.d_type == T_Q5_0) STRATA_NW_D(T_Q5_0);
    else if (g.d_type == T_Q5_1) STRATA_NW_D(T_Q5_1);
    else if (g.d_type == T_Q8_0) STRATA_NW_D(T_Q8_0);
    else if (g.d_type == T_IQ4_NL) STRATA_NW_D(T_IQ4_NL);
    else {
        std::fprintf(stderr, "prefill fused experts (native): unsupported down type %d on fallback path (refusing silent IQ4_NL decode)\n", g.d_type);
        std::exit(1);
    }
#undef STRATA_NW_D
#undef STRATA_F16_LAUNCH
    ck(hipGetLastError(), "experts_native");
}

bool native_wide() { return false; }

void experts_native(const WideBatch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream) {
    (void) b; (void) n_expert; (void) n; (void) scratch; (void) xa; (void) src; (void) ha; (void) dm; (void) stream;
    std::fprintf(stderr, "prefill fused experts (native, WideBatch): unsupported on gfx1101 HIP builds (types %d / %d)\n",
                 g.gu_type, g.d_type);
    std::exit(1);
}
