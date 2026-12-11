// Modular fragment of src/prefill/moe_fused_iq.cu: format coverage, cached env switches, staging guard, and kernel launch dispatch.
// opt-in on top of STRATA_PF_FUSED=1: STRATA_PF_FUSED_KQ=1 takes UD-Q4_K_XL's formats (the output differs from the FP16
// expert path's at rounding level; KL-gated, see aurora_s23.md)
bool kq_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_KQ");
        if (v != nullptr && v[0] != '\0') return v[0] == '1';
#if defined(__HIPCC__) && defined(_WIN32)
        // Round 0215 (STRIX-FIT): on a Strix Halo (gfx1151) under Windows the K-quant experts of UD-Q4_K_XL (Q4_K / Q5_K gate/up, Q5_1 / Q8_0 down)
        // take the fused matrix-core kernels (the F16 ones with STRATA_PF_F16=1, which the gfx1151 prompt set turns on) by default.
        // STRATA_PF_FUSED_KQ=0 or STRATA_GFX1151_DEFAULTS=0 keeps the earlier route.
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
// STRATA_PF_F16=1 (gfx11): the formats native_f16_kernel takes (the K-quants are moe_f16_kq.cu's)
bool f16_gu(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS;
}
bool f16_d(int t) { return t == T_Q2_0 || t == T_IQ4_NL || t == T_Q8_0 || t == T_Q5_0; }
#if defined(__HIPCC__)
bool tq_hip_requested();   // (STRATA_PF_FUSED_TQ on HIP: below)
bool tq_hip_device(const DevInfo& d);   // (the trellis instances on this device: gfx12, gfx1151 by its own rule; below)
bool q8gu_hip_requested();   // (STRATA_PF_FUSED_Q8GU on HIP: below)
bool q6k_hip_requested();    // (STRATA_PF_FUSED_Q6K on HIP: below)
#endif
bool gu_covered(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS
#if !defined(__HIPCC__)
           || (t == T_Q2_0 && (dev_info().t75 || dev_info().q2n))   // Q2_0 gate/up: the Turing opt-in, or STRATA_PF_FUSED_Q2N=1 on sm_80+
           || ((t == T_Q4_K || t == T_Q5_K) && dev_info().kq)       // STRATA_PF_FUSED_KQ=1 and its kernels set up
           || (t == T_Q8_0 && dev_info().q8gu)                      // STRATA_PF_FUSED_Q8GU=1 and its kernels set up
           || (t == T_Q6_K && dev_info().q6k)                       // STRATA_PF_FUSED_Q6K=1 and its kernels set up
           || ((t == T_TQK6 || t == T_TQ2_T) && dev_info().tq)      // the trellis kernels set up (default on sm_86 with 80+ SMs, or STRATA_PF_FUSED_TQ=1)
           || (t == T_NVFP4 && dev_info().nvfp4)                    // the NVFP4 kernels set up (native_supported: the NVFP4 / NVFP4 pair, its switches)
#endif
#if defined(__HIPCC__)
           || (t == T_Q2_0 && dev_info().w12)   // gfx12: the native Q2_0 pack's gate/up on native_w11_kernel (64-value blocks)
           || ((t == T_Q4_K || t == T_Q5_K) && kq_on())   // the gfx11 kernels only
           || ((t == T_TQK6 || t == T_TQ2_T) && tq_hip_device(dev_info()))   // STRATA_PF_FUSED_TQ=1 on gfx12; gfx1151 by fused_tq_hip.hpp
           || (t == T_Q8_0 && dev_info().w12 && q8gu_hip_requested())   // STRATA_PF_FUSED_Q8GU=1 on gfx12
           || (t == T_Q6_K && dev_info().w12 && q6k_hip_requested())    // STRATA_PF_FUSED_Q6K=1 on gfx12
           || ((t == T_NVFP4 || t == T_Q2_0 || t == T_Q4_K || t == T_Q5_K || t == T_Q6_K) &&
               dev_info().g11_wmma && !dev_info().w12 && h11p_wanted())   // gfx11 WMMA (STRATA_PF_F16=2 / STRATA_PF_MOE_FUSED_DEQUANT=1)
#endif
        ;
}
bool d_covered(int t) {
    return t == T_Q2_0 || t == T_IQ4_NL
#if defined(__HIPCC__)
           || ((t == T_Q5_1 || t == T_Q8_0) && kq_on())
#endif
        ;
}
// d_covered on this device: STRATA_PF_F16=1 also takes Q8_0 down on gfx11 without STRATA_PF_FUSED_KQ - the F16 kernel
// has no minimum term, and its output already differs from the int8 kernels' (UD-IQ4_XS: the five Q8_0-down layers
// would otherwise leave the fused path for MMQ).
// gfx1151: a Q8_0 down (UD-IQ4_XS and UD-Q4_K_XL keep five layers of it) takes the F16 matrix-core kernel without STRATA_PF_F16,
// whose output differs from the int8 kernels' only for that layer; every other format keeps the bits it has.  Without it those
// layers leave the fused path for MMQ: UD-IQ4_XS 4K / 8K prompts 1,057 / 1,128 against 1,192 / 1,257 tok/s with it (Windows
// gfx1151, eng034 with STRATA_PF_F16=1, which also covers these layers; A/B in phaseA-tests/strix-u).  STRATA_PF_Q8D_F16=0 turns it off.
bool q8d_f16_default(const DevInfo& d) {
#if defined(__HIPCC__)
    if (d.w12 || !(d.g1151 || d.g11)) return false;
    if (d.g11) {
        static const bool off11 = [] { const char* v = std::getenv("STRATA_GFX11_DEFAULTS"); return v != nullptr && v[0] == '0'; }();
        if (off11) return false;
    }
    static const bool off = [] { const char* v = std::getenv("STRATA_PF_Q8D_F16"); return v != nullptr && v[0] == '0'; }();
    return !off;
#else
    (void) d;
    return false;
#endif
}
// Q5_0 down (UD-IQ4_XS-v31: 33 of 48 layers, with IQ3_XXS or IQ4_XS gate/up).  Round 0217 (Strix Halo): on gfx1151 under Windows these layers take the F16
// matrix-core kernel (native_f16_kernel, the K-quant experts' route: int8 codes q - 16 times the block scale, F16 products, FP16 down rows for the combine) instead
// of leaving the fused path for gather + FP16 dequantize + hipBLASLt (RESULTS-STRIX2.md: 24-29% of the prompt).  It needs the F16 prompt set (STRATA_PF_F16, on by
// default there), so with STRATA_PF_F16=0 the layers keep the earlier route.  STRATA_PF_FUSED_Q50=0 (or STRATA_GFX1151_DEFAULTS=0) turns it off; =1 turns it on
// for any gfx1151 build (Linux: opt-in).  gfx12 (RDNA4) keeps its int8 kernel (native_w11_kernel, int8 codes q - 16: its WMMA layout), reached through the same
// switch.  gfx12 under Linux: ON by default since 0.2.15 (owner 11-10; R9700, UD-IQ4_XS-v31: prompt x1.31 / x1.47 / x1.16 at 4K / 8K / 20K, first-token KL
// against the FP16 path level with the default's, the neutral-writer forced-token gate PASS, first-8K reads PASS in 64 starts); gfx12 under Windows: opt-in
// (not measured there).  STRATA_PF_FUSED_Q50=0 keeps the layers on gather + FP16 dequantize + hipBLASLt (the earlier route, kept two releases).
// The switch means the same everywhere: 1 on, 0 off, unset = the platform's default.
bool q50_on(const DevInfo& d) {
#if defined(__HIPCC__)
    if (!d.w12 && !d.g1151 && !d.g11) return false;
    static const int env = [] { const char* v = std::getenv("STRATA_PF_FUSED_Q50"); return v == nullptr || v[0] == '\0' ? -1 : (v[0] == '1' ? 1 : 0); }();
    if (env >= 0) return env == 1;
    if (d.w12) return strata::core::kGfx12PromptDefaultsOn;   // gfx12: on by default under Linux, opt-in under Windows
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
#else
    (void) d;
    return false;
#endif
}
#if defined(__HIPCC__)
// STRATA_PF_FUSED_Q8D on HIP (phase 4, opt-in, gfx12 only): "1" lets a Q8_0 down behind an i-quant gate/up (the pinned UD-IQ4_XS's five Q8_0-down layers:
// IQ3_S / Q8_0 4, IQ4_XS / Q8_0 1) take native_w11_kernel's Q8_0 down instead of MMQ, without STRATA_PF_FUSED_KQ (whose meaning is the K-quant experts).
// The same switch as CUDA's.  No new kernel: the gfx12 int8 Q8_0 down instances exist for the K-quant route.  gfx11 keeps its own rules (q8d_f16_default,
// STRATA_PF_F16): not measured with this switch.
bool q8d_hip_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_Q8D"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// STRATA_PF_FUSED_TQ on HIP (phase 4, opt-in, gfx12 only): "1" lets Gyro-S's TQK6 / TQK7 and Gyro-M's TQ2_T / TQ2_T layers take native_w11_kernel's
// trellis instances instead of MMQ (the decode is CUDA's: 15-bit states, MMQ's int8 codebook tq_lut_i8, one scale a 128-value block; Hadamard-folded
// downs through the FP32-H epilogue and rot_quant_h_kernel, as on CUDA).  The same switch as CUDA's.  gfx1151: STRATA_PF_TQ_G1151 (below); other gfx11: keeps its path.
bool tq_hip_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_TQ"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// STRATA_PF_TQ_G1151 (internal): gfx1151 (Strix Halo) takes the trellis instances too, with STRATA_PF_FUSED_TQ=1 (a build without MMQ sets it): 1 on, any other value
// off, unset = fused_tq_hip::kG1151DefaultOn under Windows (STRATA_GFX1151_DEFAULTS=0 off).  The rule: include/strata/prefill/fused_tq_hip.hpp, pinned by
// tests/prefill/fused_tq_hip_test.cpp.  gfx12 is unchanged (STRATA_PF_FUSED_TQ=1 alone); every other HIP device keeps its path.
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
// STRATA_PF_TQ_G11 (internal, #6067): gfx1100 / gfx1101 / gfx1102 take both trellis pairs with STRATA_PF_FUSED_TQ=1 (a build without MMQ sets it): 1 on, any other
// value off, unset = fused_tq_hip::kG11DefaultOn.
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
// STRATA_PF_FUSED_Q8GU on HIP (phase 4, opt-in, gfx12 only): "1" lets a Q8_0 gate/up with a Q8_0 down (the Q8_0 set's 48 layers, UD-Q6_K_XL's one Q8_0
// layer) take native_w11_kernel's Q8_0 gate/up instance instead of MMQ (32-value blocks, two a stage, like the Q8_0 down; the same decode as CUDA's).  The
// same switch as CUDA's.  gfx11: not measured, keeps MMQ.
bool q8gu_hip_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_Q8GU"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// STRATA_PF_FUSED_Q6K on HIP (phase 4, opt-in, gfx12 only): "1" lets a Q6_K gate/up with a Q8_0 down (UD-Q6_K_XL's 47 layers, UD-Q5_K_XL's one) take
// native_w11_kernel's Q6_K gate/up instance instead of MMQ (the K-quant library, STRATA_MMQ_KQ=1, on gfx12).  256-value superblocks, an int8 scale per
// 16 values (native_w11's per-16 path), the same decode as CUDA's.  The same switch as CUDA's.  gfx11: not measured, keeps its route.
bool q6k_hip_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_Q6K"); return v != nullptr && v[0] == '1'; }();
    return on;
}
#endif
bool d_covered_on(int t, const DevInfo& d) {
#if defined(__HIPCC__)
    if (t == T_Q5_0) return d.w12 ? q50_on(d) : q50_on(d) && f16::requested();   // gfx1151 has no int8 kernel for Q5_0 down (the F16 prompt set must be on); gfx12 has only the int8 one
    if (t == T_Q8_0 && !d.w12 && (f16::requested() || q8d_f16_default(d))) return true;
    if (t == T_Q8_0 && d.w12 && (q8d_hip_requested() || q8gu_hip_requested() || q6k_hip_requested())) return true;   // (behind an i-quant gate/up with Q8D, a Q8_0 one with Q8GU, a Q6_K one with Q6K: native_supported)
    if (t == T_TQK7 || t == T_TQ2_T) return tq_hip_device(d);   // STRATA_PF_FUSED_TQ=1 on gfx12, gfx1151 by fused_tq_hip.hpp (behind a trellis gate/up only: native_supported)
    if (t == T_NVFP4) return d.g11_wmma && !d.w12 && h11p_wanted();   // gfx11 WMMA (STRATA_PF_F16=2): behind an NVFP4 gate/up only (native_supported)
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
#else
    if (t == T_Q5_0) return d.q50;   // STRATA_PF_FUSED_Q50=1 and its kernels set up (dev_info)
    if (t == T_Q5_1) return d.kq;    // STRATA_PF_FUSED_KQ=1 (behind a K-quant gate/up only: native_supported)
    if (t == T_TQK7 || t == T_TQ2_T) return d.tq;   // STRATA_PF_FUSED_TQ=1 (behind a trellis gate/up only: native_supported)
    if (t == T_NVFP4) return d.nvfp4;               // (behind an NVFP4 gate/up only: native_supported)
    if (t == T_Q8_0) return d.kq8 || d.q8d || d.q8gu || d.q6k;   // STRATA_PF_FUSED_KQ=1, A2 (behind a K-quant gate/up), STRATA_PF_FUSED_Q8D=1 (behind an i-quant one), _Q8GU=1 (behind a Q8_0 one) or _Q6K=1 (behind a Q6_K one): native_supported
#endif
    (void) d;
    return d_covered(t);
}

#if !defined(__HIPCC__)
// Turing: whether the pair has set-up kernels here - the canonical Q2_0 pair, or an i-quant gate/up of kT75Formats (t75_set) with an IQ4_NL (t75_set) or Q2_0 down
// (TUNE-0216: and the K-quant / Q8_0 families dev_info set up on Turing: Q4_K / Q5_K with Q5_1 or Q8_0, Q6_K / Q8_0 gate/up with Q8_0, an i-quant gate/up with Q8_0)
bool t75_pair_ok(const DevInfo& d, int gu_type, int d_type) {
    if (gu_type == T_Q2_0) return d_type == T_Q2_0;
    if (gu_type == T_Q4_K || gu_type == T_Q5_K) return d.kq && (d_type == T_Q5_1 || (d_type == T_Q8_0 && d.kq8));
    if (gu_type == T_Q6_K) return d.q6k && d_type == T_Q8_0;
    if (gu_type == T_Q8_0) return d.q8gu && d_type == T_Q8_0;
    if (t75_bit(gu_type, true) == 0 || (d.t75_set & t75_bit(gu_type, true)) == 0) return false;
    return d_type == T_Q2_0 || (d_type == T_Q8_0 && d.q8d) || (t75_bit(d_type, false) != 0 && (d.t75_set & t75_bit(d_type, false)) != 0);
}
// Turing: the instances a launch can run.  The 64-row (WW 4) instance of a format that did not fit 64 KB does not exist, so such a launch takes the 128-row one
int t75_ww(const DevInfo& d, const NativeGeom& g, int ww) {
    if (ww != 4) return ww;
    const bool gu4 = g.gu_type == T_Q2_0 || (d.t75_w4 & t75_bit(g.gu_type, true)) != 0;
    const bool d4 = g.d_type == T_Q2_0 || (d.t75_w4 & t75_bit(g.d_type, false)) != 0;
    return gu4 && d4 ? 4 : 2;
}
#endif
#if defined(__HIPCC__)
int host_astages() { return ASTAGES; }   // (#2145 defines it for CUDA above; HIP keeps the one depth)
#endif
template <int T, bool GU>
void launch(int ww, unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, cudaStream_t s) {
    const uint8_t* a = (const uint8_t*) act;
    uint8_t* o = (uint8_t*) out;
    if (ww == 4) native_kernel<T, GU, 4><<<grid, THREADS, smem_bytes(T, 4, host_astages(), THREADS, false, GU), s>>>(b, g, tb, a, src, o, dm);
    else native_kernel<T, GU, 2><<<grid, THREADS, smem_bytes(T, 2, host_astages(), THREADS, false, GU), s>>>(b, g, tb, a, src, o, dm);
}
// the NT = 256 kernels (WW 2), their F16 form (STRATA_PF_FUSED_F16) or the warp-specialized kernel (ws:
// STRATA_PF_FUSED_WS)
template <int T, bool GU>
void launch(bool ws, unsigned grid, const WideBatch& b, const NativeGeom& g, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, cudaStream_t s) {
    const uint8_t* a = (const uint8_t*) act;
    uint8_t* o = (uint8_t*) out;
#if STRATA_PF_WIDE_PARAMS
#if !defined(__HIPCC__)   // (native_ws_kernel and the F16 path are CUDA only; d.ws is never set on HIP)
    if (ws)
        native_ws_kernel<T, GU><<<grid, WS_THREADS, ws_smem_bytes(T), s>>>(b, g, tb, a, src, o, dm);
    else if (f16c_requested())
        native_kernel<T, GU, 2, 256, true><<<grid, 256, smem_bytes(T, 2, host_astages(), 256, true, GU), s>>>(b, g, tb, a, src, o, dm);
    else
#else
    (void) ws;
#endif
    native_kernel<T, GU, 2, 256><<<grid, 256, smem_bytes(T, 2, host_astages(), 256, false, GU), s>>>(b, g, tb, a, src, o, dm);
#else   // (never reached: setup_nt / setup_ws report the wide kernels unavailable)
    (void) ws; (void) grid; (void) b; (void) g; (void) tb; (void) a; (void) src; (void) o; (void) dm; (void) s;
#endif
}

// The work item's shape for a layer of `n` routed rows over `n_expert` experts: 128 routed rows when an expert has
// about one such tile (56 to 112 rows on average), else 64.  Measured on the RTX 5070 (tests/cuda/prefill_fused_iq_test,
// a layer of 2048 / 3584 / 8192 tokens, ms, 64 -> 128): IQ2_S 5.2 -> 6.7, 9.5 -> 9.3, 17.5 -> 19.5; IQ2_XXS 4.2 ->
// 5.8, 7.4 -> 7.6, 13.6 -> 16.5; IQ3_S 5.6 -> 6.6, 10.2 -> 8.8, 18.4 -> 19.0; IQ3_XXS 5.1 -> 6.3, 9.1 -> 8.3, 16.5 ->
// 17.5 (256 rows was slower still).  STRATA_PF_FUSED_TILE=64|128 forces one.
#if !defined(__HIPCC__)
// (staging) what the weight copies assume of a launch: the expert blobs are device memory (the prompt path's expert cache slots and its stage ring), not a host-mapped
// pointer, and every row and offset is 2-byte aligned (the decode reads 16-bit words at the same offsets inside the shared-memory window).  A launch that breaks it
// does not end the process: it takes the unstaged 64-row kernel of the same formats (same output bits), whatever STRATA_PF_FUSED_TILE says, and the first such launch of a
// process logs one line.  Checked on the first 256 launches of a process only (a pointer query is a driver call); once one launch failed, every later launch of the process
// takes the unstaged kernel without asking (fused_tile::StagedGuard: the decision is a pure function, tests/prefill/fused_tile_rule_test.cpp).
std::mutex g_staged_mu;
std::atomic<bool> g_staged_trusted{false};
strata::prefill::fused_tile::StagedGuard g_staged_guard;
int g_staged_fallbacks = 0;   // launches that took the unstaged kernel for this reason (the GPU test reads it)

bool staged_blobs_ok(const Batch& b, const NativeGeom& g) {
    if (g_staged_trusted.load(std::memory_order_acquire)) return true;
    namespace ft = strata::prefill::fused_tile;
    {
        std::lock_guard<std::mutex> lk(g_staged_mu);
        const ft::StagedGuard::Step st = g_staged_guard.next();
        if (st == ft::StagedGuard::Step::kTrust) {
            g_staged_trusted.store(true, std::memory_order_release);
            return true;
        }
        if (st == ft::StagedGuard::Step::kUnstaged) { ++g_staged_fallbacks; return false; }
    }
    char why[256];
    why[0] = 0;
    bool ok = ft::staged_geometry_ok(g.gu_row, g.d_row, g.up_off, g.down_off);
    if (!ok) {
        std::snprintf(why, sizeof why, "rows and offsets must be 2-byte aligned (gu_row %zu d_row %zu up_off %zu down_off %zu)", g.gu_row, g.d_row, g.up_off, g.down_off);
    } else {
        for (int e = b.e0; e < b.e1; ++e) {
            const uint8_t* p = b.blob[e - b.e0];
            cudaPointerAttributes pa{};
            ft::BlobMem m = ft::BlobMem::kUnknown;
            if (cudaPointerGetAttributes(&pa, p) != cudaSuccess) cudaGetLastError();   // (not a pointer the driver knows: the launch's own error says so)
            else m = pa.type == cudaMemoryTypeDevice ? ft::BlobMem::kDevice : pa.type == cudaMemoryTypeManaged ? ft::BlobMem::kManaged : pa.type == cudaMemoryTypeHost ? ft::BlobMem::kHost : ft::BlobMem::kUnregistered;
            if (!ft::staged_blob_ok(m, reinterpret_cast<uintptr_t>(p))) {
                std::snprintf(why, sizeof why, "expert blobs must be in device memory at 2-byte aligned addresses (expert %d: %p, memory type %d)", e, (const void*) p, (int) pa.type);
                ok = false;
                break;
            }
        }
    }
    std::lock_guard<std::mutex> lk(g_staged_mu);
    if (g_staged_guard.report(ok))
        std::fprintf(stderr, "prefill fused experts (native): %s; this launch and every later one in this process take the unstaged kernel (same results, slower)\n", why);
    if (!ok) ++g_staged_fallbacks;
    return ok;
}
#endif
// `staged`: the launch's gate/up kernel is a weight-staging instance (sw_on); the rule then takes 128 rows from every size on the sm_86 / sm_120 cards under 80 SMs.
// `wide`: the launch's gate/up is Q6_K or Q8_0: on sm_86 cards with 40+ SMs the rule takes 128 rows above 112 rows an expert (fused_tile_rule.hpp).
// `kq`: 0, or the launch's pair is one of Flash-Next's K-quant pairs (fused_tile::kq_flash_kind: 1 a Q5_1 down, 2 a Q8_0 down): on sm_86-class cards with 80-99 SMs the rule takes 128 rows from 5.8 rows an expert up.
// STRATA_PF_FUSED_TILE=64|128 as a work item (4 / 2), 0 when the variable does not force one.  Read once.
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
    // the rule itself (the card classes, the thresholds and the measurements behind them) is include/strata/prefill/fused_tile_rule.hpp, a pure function the unit test
    // tests/prefill/fused_tile_rule_test.cpp pins for every measured card class.  STRATA_PF_TILE_DEBUG=1 prints the choice of every launch of a class that has its own rule.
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

// The work item of one launch of the native kernels: pick_ww's, unless the launch has a weight-staging kernel (`staged`: its gate/up kernel is one; the down's is looked at here) and
// the staging check fails (staged_blobs_ok), in which case the unstaged 64-row instances run (fused_tile::kUnstagedWw), also when STRATA_PF_FUSED_TILE=128 forces the 128-row tile.
// Every call site that launches `launch<...>` with a ww from pick_ww on a batch of blobs takes its ww from here.
int launch_ww(const Batch& b, const NativeGeom& g, int64_t n, int n_expert, bool staged, bool wide, int kq = 0) {
#if !defined(__HIPCC__)
    {   // Turing has no staging kernels (no cp.async: ASTAGES_DEV 2), so the blob check does not apply; only the instances that fit 64 KB exist.  Its own tile rule
        // (fused_tile::t75_pick: an i-quant gate/up takes 128 rows from above 56 rows an expert, a Q2_0 gate/up keeps the band); STRATA_PF_FUSED_TILE still forces one.
        const DevInfo& dv = dev_info();
        if (dv.t75) {
            const int f = forced_ww();
            return t75_ww(dv, g, f != 0 ? f : strata::prefill::fused_tile::t75_pick(n, n_expert, g.gu_type == T_Q2_0));
        }
    }
    if ((staged || sw_on(g.d_type, false)) && !staged_blobs_ok(b, g)) return strata::prefill::fused_tile::kUnstagedWw;
#else
    (void) b;
    (void) g;
#endif
    return pick_ww(n, n_expert, staged, wide, kq);
}
