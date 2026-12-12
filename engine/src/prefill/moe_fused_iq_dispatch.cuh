// Modular fragment of src/prefill/moe_fused_iq.cu: RX 7800 XT (gfx1101) HIP format coverage, env switches, and launch dispatch.
// Opt-in on top of STRATA_PF_FUSED=1: STRATA_PF_FUSED_KQ=1 takes UD-Q4_K_XL's formats (KL-gated).
bool kq_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_KQ");
        if (v != nullptr && v[0] != '\0') return v[0] == '1';
#if defined(_WIN32)
        const char* off = std::getenv("STRATA_GFX1151_DEFAULTS");
        if (off != nullptr && off[0] == '0') return false;
        int dev = 0;
        cudaDeviceProp prop;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            return strata::kernels::gfx_arch_is_gfx1151(prop.gcnArchName);
        cudaGetLastError();
#endif
        return false;
    }();
    return on;
}

// STRATA_PF_F16=1 (gfx1101): the formats native_f16_kernel takes (the K-quants are moe_f16_kq.cu's).
bool f16_gu(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS;
}
bool f16_d(int t) { return t == T_Q2_0 || t == T_IQ4_NL || t == T_Q8_0 || t == T_Q5_0; }

bool tq_hip_requested();
bool tq_hip_device(const DevInfo& d);
bool q8gu_hip_requested();
bool q6k_hip_requested();

bool gu_covered(int t) {
    const DevInfo& d = dev_info();
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS
           || (t == T_Q2_0 && d.w12)
           || ((t == T_Q4_K || t == T_Q5_K) && kq_on())
           || ((t == T_TQK6 || t == T_TQ2_T) && tq_hip_device(d))
           || (t == T_Q8_0 && d.w12 && q8gu_hip_requested())
           || (t == T_Q6_K && d.w12 && q6k_hip_requested())
           || ((t == T_NVFP4 || t == T_Q2_0 || t == T_Q4_K || t == T_Q5_K || t == T_Q6_K) &&
               d.g11_wmma && !d.w12 && h11p_wanted());
}

bool d_covered(int t) {
    return t == T_Q2_0 || t == T_IQ4_NL || ((t == T_Q5_1 || t == T_Q8_0) && kq_on());
}

// Q8_0 down on gfx1101 (RX 7800 XT) takes the F16 matrix-core kernel by default (STRATA_GFX11_DEFAULTS=0 or STRATA_PF_Q8D_F16=0 turns it off).
bool q8d_f16_default(const DevInfo& d) {
    if (d.w12 || !(d.g1151 || d.g11)) return false;
    if (d.g11) {
        static const bool off11 = [] { const char* v = std::getenv("STRATA_GFX11_DEFAULTS"); return v != nullptr && v[0] == '0'; }();
        if (off11) return false;
    }
    static const bool off = [] { const char* v = std::getenv("STRATA_PF_Q8D_F16"); return v != nullptr && v[0] == '0'; }();
    return !off;
}

// Q5_0 down on gfx1101 (RX 7800 XT): enabled by default unless STRATA_PF_FUSED_Q50=0 or STRATA_GFX11_DEFAULTS=0.
bool q50_on(const DevInfo& d) {
    if (!d.w12 && !d.g1151 && !d.g11) return false;
    static const int env = [] { const char* v = std::getenv("STRATA_PF_FUSED_Q50"); return v == nullptr || v[0] == '\0' ? -1 : (v[0] == '1' ? 1 : 0); }();
    if (env >= 0) return env == 1;
    if (d.w12) return strata::core::kGfx12PromptDefaultsOn;
    if (d.g11) {
        static const bool off11 = [] { const char* v = std::getenv("STRATA_GFX11_DEFAULTS"); return v != nullptr && v[0] == '0'; }();
        return !off11;
    }
#if defined(_WIN32)
    static const bool off1151 = [] { const char* v = std::getenv("STRATA_GFX1151_DEFAULTS"); return v != nullptr && v[0] == '0'; }();
    return !off1151;
#else
    return false;
#endif
}

bool q8d_hip_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_Q8D"); return v != nullptr && v[0] == '1'; }();
    return on;
}

bool tq_hip_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_TQ"); return v != nullptr && v[0] == '1'; }();
    return on;
}

static int tq_g1151_switch() {
    static const int v = strata::prefill::fused_tq_hip::parse_switch(std::getenv("STRATA_PF_TQ_G1151"));
    return v;
}
static bool tq_g1151_defaults_off() {
    static const bool off = [] { const char* v = std::getenv("STRATA_GFX1151_DEFAULTS"); return v != nullptr && v[0] == '0'; }();
    return off;
}
#if defined(_WIN32)
constexpr bool kTqWin = true;
#else
constexpr bool kTqWin = false;
#endif

static int tq_g11_switch() {
    static const int v = strata::prefill::fused_tq_hip::parse_switch(std::getenv("STRATA_PF_TQ_G11"));
    return v;
}
static bool tq_g11(const DevInfo& d) {
    return strata::prefill::fused_tq_hip::g11_on(d.g11, tq_hip_requested(), tq_g11_switch(), strata::prefill::fused_tq_hip::kG11DefaultOn) ||
           strata::prefill::fused_tq_hip::g1103_on(d.g1103, tq_hip_requested(), tq_g11_switch());
}
bool tq_hip_device(const DevInfo& d) {
    return strata::prefill::fused_tq_hip::device_on(d.w12, d.g1151, kTqWin, tq_hip_requested(), tq_g1151_switch(), tq_g1151_defaults_off(),
                                                   strata::prefill::fused_tq_hip::kG1151DefaultOn) || tq_g11(d);
}
static bool tq_hip_pair(const DevInfo& d, bool gyro_s, bool gyro_m) {
    return strata::prefill::fused_tq_hip::pair_on(d.w12, d.g1151, kTqWin, tq_hip_requested(), tq_g1151_switch(), tq_g1151_defaults_off(),
                                                 strata::prefill::fused_tq_hip::kG1151DefaultOn, gyro_s, gyro_m) || (tq_g11(d) && (gyro_s || gyro_m));
}

bool q8gu_hip_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_Q8GU"); return v != nullptr && v[0] == '1'; }();
    return on;
}

bool q6k_hip_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_Q6K"); return v != nullptr && v[0] == '1'; }();
    return on;
}

bool d_covered_on(int t, const DevInfo& d) {
    if (t == T_Q5_0) return d.w12 ? q50_on(d) : q50_on(d) && f16::requested();
    if (t == T_Q8_0 && !d.w12 && (f16::requested() || q8d_f16_default(d))) return true;
    if (t == T_Q8_0 && d.w12 && (q8d_hip_requested() || q8gu_hip_requested() || q6k_hip_requested())) return true;
    if (t == T_TQK7 || t == T_TQ2_T) return tq_hip_device(d);
    if (t == T_NVFP4) return d.g11_wmma && !d.w12 && h11p_wanted();
    if constexpr (D_ROWS_K % 256 == 0) {
        static const bool fd_on = [] {
            const char* v = std::getenv("STRATA_PF_MOE_FUSED_DEQUANT");
            return v != nullptr && v[0] == '1';
        }();
        if (fd_on && d.g11_wmma && !d.w12 &&
            (t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS ||
             t == T_IQ3_S || t == T_IQ4_XS || t == T_Q4_K || t == T_Q5_K)) {
            return true;
        }
    }
    return d_covered(t);
}

int host_astages() { return ASTAGES; }

template <int T, bool GU>
void launch(int ww, unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, cudaStream_t s) {
    const uint8_t* a = (const uint8_t*) act;
    uint8_t* o = (uint8_t*) out;
    if (ww == 4) native_kernel<T, GU, 4><<<grid, THREADS, smem_bytes(T, 4, host_astages(), THREADS, false, GU), s>>>(b, g, tb, a, src, o, dm);
    else native_kernel<T, GU, 2><<<grid, THREADS, smem_bytes(T, 2, host_astages(), THREADS, false, GU), s>>>(b, g, tb, a, src, o, dm);
}

template <int T, bool GU>
void launch(bool ws, unsigned grid, const WideBatch& b, const NativeGeom& g, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, cudaStream_t s) {
    (void) ws;
    const uint8_t* a = (const uint8_t*) act;
    uint8_t* o = (uint8_t*) out;
    native_kernel<T, GU, 2, 256><<<grid, 256, smem_bytes(T, 2, host_astages(), 256, false, GU), s>>>(b, g, tb, a, src, o, dm);
}

// STRATA_PF_FUSED_TILE=64|128 forces work item width (4 / 2), 0 when unset.
int forced_ww() {
    static const int forced = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_TILE");
        const int t = v ? std::atoi(v) : 0;
        return t == 64 ? 4 : t == 128 ? 2 : 0;
    }();
    return forced;
}

int pick_ww(int64_t n, int n_expert, bool staged, bool wide, int kq) {
    const int forced = forced_ww();
    if (forced) return forced;
    const DevInfo& d = dev_info();
    const strata::prefill::fused_tile::Pick pk = strata::prefill::fused_tile::pick({d.s120, d.s121, d.sms, d.s86}, n, n_expert, staged, wide, kq);
    using strata::prefill::fused_tile::Why;
    if (pk.why != Why::kBand) {
        static const bool dbg = [] { const char* v = std::getenv("STRATA_PF_TILE_DEBUG"); return v != nullptr && v[0] == '1'; }();
        if (dbg) {
            const double avg = (double) n / std::max(n_expert, 1);
            const char* cls = pk.why == Why::kS121 ? "s121" : pk.why == Why::kS120Small ? "s120 small" : pk.why == Why::kStaged ? "staged" : pk.why == Why::kS86Wide ? "s86 wide" : pk.why == Why::kS86Kq ? "s86 kq" : pk.why == Why::kS120Kq ? "s120 kq" : "s120";
            std::fprintf(stderr, "strata: fused tile: rows %lld experts %d avg %.1f %s yes -> ww %d\n", (long long) n, n_expert, avg, cls, pk.ww);
        }
    }
    return pk.ww;
}

int launch_ww(const Batch& b, const NativeGeom& g, int64_t n, int n_expert, bool staged, bool wide, int kq = 0) {
    (void) b;
    (void) g;
    return pick_ww(n, n_expert, staged, wide, kq);
}
