// Modular fragment of src/prefill/moe_fused_iq.cu: RX 7800 XT (gfx1101) per-device capability/occupancy setup.
// Hardware profile: 60 CUs / 30 WGPs, Wave32, 64 KiB LDS/CU (128 KiB LDS/WGP), 64 MiB Infinity Cache (MALL), ROCm 10.2.
unsigned blocks(int64_t n, int per) { return (unsigned) ((n + per - 1) / per); }

// Per-device capability and occupancy snapshot (fields preserved for moe_fused_iq_api.cuh & moe_fused_iq_q36.cu).
struct DevInfo {
    bool done = false, ok = false;
    bool g1151 = false;    // gfx1151 (Strix Halo)
    bool g11_wmma = false; // gfx1101 (RX 7800 XT) RDNA3 WMMA target
    bool w12 = false;      // gfx12 (RDNA4) — always false on RX 7800 XT
    bool g11 = false;      // discrete RDNA3 (gfx1101)
    bool g1103 = false;    // gfx1103 — always false on RX 7800 XT
    bool t75 = false;      // CUDA Turing legacy field (unused on HIP)
    unsigned t75_set = 0, t75_w4 = 0;
    bool q2n = false;
    bool s120 = false;     // CUDA sm_120 legacy field (unused on HIP; kept for fused_tile::pick compatibility)
    bool s121 = false;
    bool s86 = false;
    int sms = 0, occ = 1;
    int occ_nt = 0;
    bool ws = false;
};
std::mutex g_mu;
DevInfo g_dev[32];
std::atomic<bool> g_dev_done[32]{};

#define STRATA_PF_WIDE_PARAMS 1

// Resident blocks per WGP for gfx1101 WMMA prompt-expert persistent grids (30 WGPs, 128 KiB LDS/WGP).
// HIP counts a gfx11 WGP (two CUs) as one multiprocessor; 2 blocks/WGP fills both halves of the WGP.
// STRATA_PF_OCC=N overrides blocks per WGP.
static int wgp_blocks(int occ) {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_OCC");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    return env > 0 ? env : 2 * std::max(occ, 1);
}

// Occupancy variants' (W, X1) blocks per WGP on RX 7800 XT (gfx1101: 128 KiB LDS/WGP, 1536 VGPRs/SIMD).
// IQ2_S/IQ2_XS gate/up and K-quants use 3 blocks/WGP to avoid a lopsided second wave; others use 4 blocks/WGP.
// STRATA_PF_OCC_W=N overrides blocks per WGP.
static int occ_blocks(bool w12, int type, bool gu) {
    (void) w12;
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_OCC_W");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    if (env > 0) return env;
    if (type == T_Q4_K || type == T_Q5_K || type == T_Q6_K || type == T_Q5_1) return 3;
    return gu && (type == T_IQ2_S || type == T_IQ2_XS) ? 3 : 4;
}

void init_dev_info(int dev, DevInfo& d) {
    cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceProp prop;
    hipFuncAttributes fa{};
    const bool props = cudaGetDeviceProperties(&prop, dev) == cudaSuccess;
    d.w12 = props && strata::kernels::gfx_arch_is_gfx12_wmma(prop.gcnArchName);
    d.g1151 = props && strata::kernels::gfx_arch_is_gfx1151(prop.gcnArchName);
    d.g11_wmma = props && strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName);
    d.g11 = props && strata::kernels::gfx_arch_is_discrete_rdna3(prop.gcnArchName);
    d.g1103 = props && strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1103");
    if (!props || !(d.g11_wmma || d.w12) ||
        hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(native_w11_kernel<T_IQ3_XXS, true>)) != hipSuccess ||
        fa.sharedSizeBytes < (size_t) 2 * NW_ROWS * WLD) {
        cudaGetLastError();
        return;
    }
    int o = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_w11_kernel<T_IQ2_S, true>, NW_THREADS, 0) != hipSuccess)
        o = 0;
    d.ok = o >= 1;
    d.occ = d.ok ? o : 1;
    cudaGetLastError();
}

const DevInfo& dev_info() {
    int dev = 0;
    cudaGetDevice(&dev);
    const int idx = dev & 31;
    DevInfo& d = g_dev[idx];
    if (g_dev_done[idx].load(std::memory_order_acquire)) return d;
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_dev_done[idx].load(std::memory_order_relaxed)) return d;
    init_dev_info(dev, d);
    d.done = true;
    g_dev_done[idx].store(true, std::memory_order_release);
    return d;
}
