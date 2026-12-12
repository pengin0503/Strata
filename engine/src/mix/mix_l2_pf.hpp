#pragma once

// Wave 18 (Muse #12 L2_PF): Opt-in next-layer dense-weight L2 / Infinity Cache prefetch
// planner for strata-mix. Populates strata::kernels::L2PrefetchSet per layer up to a
// configurable MiB cap (STRATA_L2_PF_MIB, default 4 MiB/layer) so read-only prefetch
// warms the RX 7800 XT 64 MiB Infinity Cache without thrashing active working sets.

#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata {
namespace mix {

struct MixL2PfConfig {
    int mode = 0;          // STRATA_MIX_L2_PF: 0=OFF (default), 1=strided, 2=coalesced 128B
    uint64_t cap_bytes = 4ull << 20;  // STRATA_L2_PF_MIB (default 4 MiB/layer)

    static MixL2PfConfig from_env() {
        MixL2PfConfig c;
        if (const char* v = std::getenv("STRATA_MIX_L2_PF")) {
            c.mode = std::atoi(v);
        }
        if (const char* v = std::getenv("STRATA_L2_PF_MIB")) {
            const long mib = std::atol(v);
            if (mib > 0) c.cap_bytes = static_cast<uint64_t>(mib) << 20;
        }
        return c;
    }

    bool enabled() const noexcept { return mode > 0; }
};

struct MixL2PfRange {
    const void* ptr = nullptr;
    uint64_t bytes = 0;
};

// Populate an L2PrefetchSet from an ordered list of dense weight ranges, respecting cap_bytes.
inline strata::kernels::L2PrefetchSet build_mix_l2_prefetch_set(
    const MixL2PfRange* ranges,
    int count,
    uint64_t cap_bytes) {
    strata::kernels::L2PrefetchSet out{};
    if (!ranges || count <= 0) return out;
    uint64_t kept = 0;
    for (int i = 0; i < count; ++i) {
        if (!ranges[i].ptr || ranges[i].bytes < 16) continue;
        if (cap_bytes > 0 && kept >= cap_bytes) break;
        uint64_t b = ranges[i].bytes;
        if (cap_bytes > 0 && kept + b > cap_bytes) {
            b = cap_bytes - kept;
        }
        if (b < 16) break;
        out.add(ranges[i].ptr, b);
        kept += b;
    }
    return out;
}

}  // namespace mix
}  // namespace strata
