// src/spec/draft_source.cpp - see include/strata/spec/draft_source.hpp.
#include "strata/spec/draft_source.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

namespace strata::spec {

std::vector<std::unique_ptr<DraftSource>>& extra_draft_sources() {
    static std::vector<std::unique_ptr<DraftSource>> sources;
    return sources;
}

int propose_from_sources(DraftSource& own, const int32_t* tail, int n_tail, int n_pending, int max_k, int min_match,
                         int32_t* out, int* match, int* source) {
    if (match) *match = 0;
    if (source) *source = -1;
    if (max_k <= 0 || !out) return 0;

    const int safe_tail = (tail && n_tail > 0) ? n_tail : 0;
    const int safe_pending = std::clamp(n_pending, 0, safe_tail);

    int best = 0;
    int best_match = 0;
    int best_source = -1;

    // Fast path: write `own` directly into `out` (zero scratch allocation and zero copy).
    {
        int m = 0;
        const int k = own.propose(safe_tail > 0 ? tail : nullptr, safe_tail, safe_pending, max_k, out, &m);
        if (k > 0 && m >= min_match && m > best_match) {
            best = std::min(k, max_k);
            best_match = m;
            best_source = 0;
        }
    }

    auto& extras = extra_draft_sources();
    if (!extras.empty()) {
        constexpr int kStackCap = 64;
        int32_t stack_buf[kStackCap];
        std::vector<int32_t> heap_buf;
        int32_t* scratch = stack_buf;
        if (max_k > kStackCap) {
            heap_buf.resize(static_cast<size_t>(max_k));
            scratch = heap_buf.data();
        }
        int index = 1;
        for (auto& s : extras) {
            if (!s) continue;
            int m = 0;
            const int k = s->propose(safe_tail > 0 ? tail : nullptr, safe_tail, safe_pending, max_k, scratch, &m);
            const int cur_idx = index++;
            if (k <= 0 || m < min_match || m <= best_match) continue;
            best = std::min(k, max_k);
            std::memcpy(out, scratch, static_cast<size_t>(best) * sizeof(int32_t));
            best_match = m;
            best_source = cur_idx;
        }
    }

    if (match) *match = best_match;
    if (source) *source = best_source;
    return best;
}

}  // namespace strata::spec
