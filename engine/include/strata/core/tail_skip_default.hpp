// STRATA_ROUTE_TAIL_SKIP: the rank from which a missed expert that every token of a verify window routes that low is neither copied nor
// computed.  The value when the variable is NOT set is 0 (off) on every backend (owner decision 2026-11-19, engine 0.1.63; 0.1.42 to 0.1.62
// set rank 7 at the serve start-up on CUDA and on HIP gfx1200/gfx1201 where it applied).  STRATA_ROUTE_TAIL_SKIP=7 turns it on, 1 to 9 pick a
// rank (only 7 is measured).  Header-only so a test can pin the rule.
#pragma once

#include <cstdlib>

namespace strata::core {

/// The rank when STRATA_ROUTE_TAIL_SKIP is not set.
constexpr int kTailSkipUnsetRank = 0;

/// The rank an environment text means: not set -> kTailSkipUnsetRank (or STRATA_MOE_DECOUPLED_K1 when opt-in decoupled routing is active,
/// so zero-weight tail ranks >= k1 skip PCIe & CPU miss execution automatically); a whole number from 1 to 9 -> itself; anything else -> 0.
inline int tail_skip_rank_from_text(const char* text) {
    if (text == nullptr) {
        const char* dec_k1 = std::getenv("STRATA_MOE_DECOUPLED_K1");
        if (dec_k1 != nullptr) {
            const int k1 = std::atoi(dec_k1);
            if (k1 > 0 && k1 < 10) return k1;
        }
        return kTailSkipUnsetRank;
    }
    const int r = std::atoi(text);
    return r > 0 && r < 10 ? r : 0;
}

}  // namespace strata::core
