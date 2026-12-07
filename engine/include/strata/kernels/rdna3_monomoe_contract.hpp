#ifndef STRATA_KERNELS_RDNA3_MONOMOE_CONTRACT_HPP
#define STRATA_KERNELS_RDNA3_MONOMOE_CONTRACT_HPP

// Wave AA (AA-9): RDNA3 MonoMoE 60-CU Persistent Grid + Self-Reset Parity Counter
// and FR-Spec / llama.cpp Lossless Draft Vocab d2t Compaction Contract.
//
// References:
//   - MonoMoE (arXiv:2609.04244) & FlashInfer #10112 (persistent MoE grid cap + parity sync)
//   - FR-Spec (arXiv:2502.14856) & llama.cpp #25187 (frequency-ranked d2t draft vocab compaction)
//
// All environment flags default OFF; ΔKLD = 0.0 when disabled or enabled (target verifies full vocab).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_MONOMOE_HD __host__ __device__
#else
#define STRATA_MONOMOE_HD
#endif

namespace strata::kernels {

// ---- Opt-in environment toggles (default OFF, ΔKLD = 0.0) ----

inline bool rdna3_monomoe_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_RDNA3_MONOMOE");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}

inline bool draft_vocab_d2t_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DRAFT_VOCAB_D2T");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}

// ============================================================================
// 1. STRATA_RDNA3_MONOMOE=1 Contract
// ============================================================================

// Caps persistent MoE megakernel grid launch to RX 7800 XT's 60 CUs
// (max_ctas <= cu_count * wg_per_cu) to guarantee forward progress and prevent
// persistent-kernel deadlock under producer-consumer barriers.
struct Rdna3PersistentGridPlan {
    static constexpr int kRx7800XtCuCount = 60;
    static constexpr int kWave32Size = 32;
    static constexpr int kDefaultWgPerCu = 2;

    int cu_count = kRx7800XtCuCount;
    int wg_per_cu = kDefaultWgPerCu;
    int max_ctas = kRx7800XtCuCount * kDefaultWgPerCu;
    int total_tiles = 0;
    int launched_ctas = 0;
    int tiles_per_cta_ceil = 0;

    STRATA_MONOMOE_HD static constexpr Rdna3PersistentGridPlan build(
        int total_tiles_in,
        int wg_per_cu_in = kDefaultWgPerCu,
        int cu_count_in = kRx7800XtCuCount) {
        Rdna3PersistentGridPlan plan{};
        const int safe_cu = cu_count_in > 0
            ? (cu_count_in > kRx7800XtCuCount ? kRx7800XtCuCount : cu_count_in)
            : kRx7800XtCuCount;
        const int safe_wg = wg_per_cu_in > 0 ? wg_per_cu_in : 1;
        plan.cu_count = safe_cu;
        plan.wg_per_cu = safe_wg;
        plan.max_ctas = safe_cu * safe_wg;
        plan.total_tiles = total_tiles_in > 0 ? total_tiles_in : 0;
        if (plan.total_tiles == 0) {
            plan.launched_ctas = 0;
            plan.tiles_per_cta_ceil = 0;
        } else {
            plan.launched_ctas = plan.total_tiles < plan.max_ctas ? plan.total_tiles : plan.max_ctas;
            plan.tiles_per_cta_ceil = (plan.total_tiles + plan.launched_ctas - 1) / plan.launched_ctas;
        }
        return plan;
    }

    STRATA_MONOMOE_HD constexpr bool is_deadlock_safe() const {
        return cu_count > 0 &&
               cu_count <= kRx7800XtCuCount &&
               wg_per_cu > 0 &&
               max_ctas <= cu_count * wg_per_cu &&
               launched_ctas >= 0 &&
               launched_ctas <= max_ctas &&
               (total_tiles == 0 || launched_ctas > 0);
    }

    STRATA_MONOMOE_HD constexpr int next_tile(int cta_id, int iter) const {
        return cta_id + iter * launched_ctas;
    }

    STRATA_MONOMOE_HD constexpr bool valid_tile(int tile) const {
        return tile >= 0 && tile < total_tiles;
    }
};

// Two-parity tile completion counter (`done[2 * tile + parity]`) that
// self-resets the opposite parity slot to 0 on final arrival, eliminating
// per-launch hipMemsetAsync / cudaMemsetAsync (CUDA/HIP graph safe).
struct SelfResetParityCounter {
    static constexpr size_t storage_elements(size_t num_tiles) {
        return num_tiles * 2u;
    }

    STRATA_MONOMOE_HD static constexpr size_t slot_index(size_t tile, uint32_t parity) {
        return (tile << 1) | static_cast<size_t>(parity & 1u);
    }

    STRATA_MONOMOE_HD static constexpr size_t opposite_slot_index(size_t tile, uint32_t parity) {
        return (tile << 1) | static_cast<size_t>((parity ^ 1u) & 1u);
    }

    static inline void init_zero(uint32_t* done, size_t num_tiles) {
        if (!done) return;
        const size_t n = storage_elements(num_tiles);
        for (size_t i = 0; i < n; ++i) done[i] = 0u;
    }

    // Producer arrival for `tile` in phase `parity` (0 or 1).
    // Returns true for the last arriving producer (arrivals == expected_producers)
    // and clears the opposite parity slot to 0 for the next launch without memset.
    STRATA_MONOMOE_HD static inline bool arrive(
        uint32_t* done,
        size_t tile,
        uint32_t expected_producers,
        uint32_t parity) {
        if (!done || expected_producers == 0u) return false;
        const size_t cur = slot_index(tile, parity);
        const size_t opp = opposite_slot_index(tile, parity);
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
        __threadfence();
        const uint32_t prev = atomicAdd(&done[cur], 1u);
        const bool is_last = (prev + 1u == expected_producers);
        if (is_last) {
            done[opp] = 0u;
            __threadfence();
        }
        return is_last;
#else
        const uint32_t prev = done[cur];
        done[cur] = prev + 1u;
        const bool is_last = (prev + 1u == expected_producers);
        if (is_last) {
            done[opp] = 0u;
        }
        return is_last;
#endif
    }

    STRATA_MONOMOE_HD static inline bool is_ready(
        const uint32_t* done,
        size_t tile,
        uint32_t expected_producers,
        uint32_t parity) {
        if (!done) return false;
        return done[slot_index(tile, parity)] >= expected_producers;
    }
};

// ============================================================================
// 2. STRATA_DRAFT_VOCAB_D2T=1 Contract
// ============================================================================

// Lossless draft vocabulary compaction mapper (e.g. 248,320 -> 32,768 / 49,152)
// with UTF-8 multibyte lead-byte preservation check and top-K draft-to-target
// index translation. ΔKLD = 0.0 because the target model verifies full vocab.
struct DraftVocabD2TMap {
    static constexpr int32_t kDefaultTargetVocab = 248320;
    static constexpr int32_t kCompactVocab32K = 32768;
    static constexpr int32_t kCompactVocab48K = 49152;
    static constexpr int32_t kInvalidId = -1;

    int32_t target_vocab = 0;
    int32_t draft_vocab = 0;
    std::vector<int32_t> d2t;   // [draft_vocab] -> target token id
    std::vector<int32_t> t2d;   // [target_vocab] -> draft token id or kInvalidId

    // RFC 3629 valid UTF-8 multibyte lead bytes: 0xC2..0xF4.
    STRATA_MONOMOE_HD static constexpr bool is_utf8_lead_byte(uint8_t byte) {
        return byte >= 0xC2u && byte <= 0xF4u;
    }

    bool build(int32_t target_vocab_in, const std::vector<int32_t>& draft_to_target_in) {
        target_vocab = 0;
        draft_vocab = 0;
        d2t.clear();
        t2d.clear();
        if (target_vocab_in <= 0 || draft_to_target_in.empty()) return false;
        if (static_cast<int64_t>(draft_to_target_in.size()) > static_cast<int64_t>(target_vocab_in)) return false;

        std::vector<int32_t> inv(static_cast<size_t>(target_vocab_in), kInvalidId);
        for (size_t d = 0; d < draft_to_target_in.size(); ++d) {
            const int32_t t = draft_to_target_in[d];
            if (t < 0 || t >= target_vocab_in) return false;
            if (inv[static_cast<size_t>(t)] != kInvalidId) return false;   // duplicate target id
            inv[static_cast<size_t>(t)] = static_cast<int32_t>(d);
        }

        target_vocab = target_vocab_in;
        draft_vocab = static_cast<int32_t>(draft_to_target_in.size());
        d2t = draft_to_target_in;
        t2d = std::move(inv);
        return true;
    }

    bool valid() const {
        return target_vocab > 0 &&
               draft_vocab > 0 &&
               draft_vocab <= target_vocab &&
               static_cast<int32_t>(d2t.size()) == draft_vocab &&
               static_cast<int32_t>(t2d.size()) == target_vocab;
    }

    // Verifies that all required UTF-8 lead-byte token IDs are retained in the
    // compact draft vocabulary so multibyte CJK/UTF-8 sequences never deadlock.
    bool is_utf8_lead_preserved(const std::vector<int32_t>& utf8_lead_token_ids) const {
        if (!valid()) return false;
        for (int32_t tid : utf8_lead_token_ids) {
            if (tid < 0 || tid >= target_vocab) return false;
            if (t2d[static_cast<size_t>(tid)] == kInvalidId) return false;
        }
        return true;
    }

    int32_t draft_to_target(int32_t draft_id) const {
        if (draft_id < 0 || draft_id >= draft_vocab) return kInvalidId;
        return d2t[static_cast<size_t>(draft_id)];
    }

    int32_t target_to_draft(int32_t target_id) const {
        if (target_id < 0 || target_id >= target_vocab) return kInvalidId;
        return t2d[static_cast<size_t>(target_id)];
    }

    // Translates top-K draft indices to target vocabulary indices in O(K).
    // Returns number of successfully translated entries.
    int32_t translate_topk_draft_to_target(
        const int32_t* draft_ids,
        int32_t* target_ids,
        int32_t k) const {
        if (!valid() || !draft_ids || !target_ids || k <= 0) return 0;
        int32_t ok = 0;
        for (int32_t i = 0; i < k; ++i) {
            const int32_t tid = draft_to_target(draft_ids[i]);
            target_ids[i] = tid;
            if (tid != kInvalidId) ++ok;
        }
        return ok;
    }

    // Gathers compact draft LM-head rows [draft_vocab, row_elems] from full [target_vocab, row_elems].
    template <typename T>
    bool gather_rows(const T* target_matrix, T* draft_matrix, size_t row_elems) const {
        if (!valid() || !target_matrix || !draft_matrix || row_elems == 0) return false;
        for (int32_t d = 0; d < draft_vocab; ++d) {
            const int32_t t = d2t[static_cast<size_t>(d)];
            const T* src = target_matrix + static_cast<size_t>(t) * row_elems;
            T* dst = draft_matrix + static_cast<size_t>(d) * row_elems;
            std::copy_n(src, row_elems, dst);
        }
        return true;
    }

    // Scatters compact draft logits [draft_vocab] into full target logits [target_vocab],
    // filling unmapped positions with -infinity.
    bool scatter_logits(const float* draft_logits, float* target_logits) const {
        if (!valid() || !draft_logits || !target_logits) return false;
        const float neg_inf = -std::numeric_limits<float>::infinity();
        std::fill_n(target_logits, static_cast<size_t>(target_vocab), neg_inf);
        for (int32_t d = 0; d < draft_vocab; ++d) {
            target_logits[static_cast<size_t>(d2t[static_cast<size_t>(d)])] = draft_logits[d];
        }
        return true;
    }

    double lm_head_speedup_ratio() const {
        if (!valid()) return 1.0;
        return static_cast<double>(target_vocab) / static_cast<double>(draft_vocab);
    }
};

}  // namespace strata::kernels

#endif  // STRATA_KERNELS_RDNA3_MONOMOE_CONTRACT_HPP
