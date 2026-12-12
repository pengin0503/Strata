// Split from engine/src/kernels/cuda/fused_gr.cu (RX 7800 XT / gfx1101 Wave32 exclusive).
// gfx1101 has no s_memrealtime instruction (RDNA2-only persistent barrier clock) and uses the
// RDNA3 fused/split HC path instead. Dead CUDA/sm_60/gfx1030 persistent kernel and sync-probe
// code stripped while preserving the exported entry points and STRATA_HC_Q8=0 fallback contract.

void fused_gr_persist_init() {
    const char* v = std::getenv("STRATA_HC_PERSIST");
    if (v == nullptr || std::atoi(v) == 0) return;
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "strata hc: STRATA_HC_PERSIST is off on gfx1101 (no s_memrealtime; default RDNA3 read active)\n");
    }
}

bool fused_gr_read_persist(const FusedGrArgs*, int, void*) {
    return false;
}
