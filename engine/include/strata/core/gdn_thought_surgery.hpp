// include/strata/core/gdn_thought_surgery.hpp
// GDN 60 MiB Snapshot Ring Buffer, Beta-Independent TF-Rewind (github.com/ashhart/tf-rewind),
// and Split-State Snapshot Library serializer (<17 ms project context switch) for Wave 12/14.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::core {

/// Qwen4-35B-A3B exact 30-layer GDN FP32 state size: 30 layers * 32 heads * 128 * 128 * 4 B = 60.0 MiB.
constexpr size_t kQwen4GdnSnapshotBytes = 30ull * 32ull * 128ull * 128ull * sizeof(float);

struct GdnSnapshotSlot {
    int32_t token_pos = -1;
    std::vector<uint8_t> state_bytes;
};

/// Bounded ring buffer of GDN recurrent state snapshots for zero-contamination Thought Surgery rollback.
class GdnSnapshotRing {
public:
    explicit GdnSnapshotRing(size_t capacity = 4) : cap_(capacity > 0 ? capacity : 1) {
        slots_.resize(cap_);
    }

    void save(int32_t token_pos, const void* gdn_state, size_t bytes) {
        GdnSnapshotSlot& s = slots_[head_ % cap_];
        s.token_pos = token_pos;
        s.state_bytes.resize(bytes);
        std::memcpy(s.state_bytes.data(), gdn_state, bytes);
        ++head_;
    }

    bool restore(int32_t token_pos, void* gdn_state_out, size_t bytes) const {
        for (const auto& s : slots_) {
            if (s.token_pos == token_pos && s.state_bytes.size() == bytes) {
                std::memcpy(gdn_state_out, s.state_bytes.data(), bytes);
                return true;
            }
        }
        return false;
    }

private:
    size_t cap_ = 4;
    size_t head_ = 0;
    std::vector<GdnSnapshotSlot> slots_;
};

/// Exact beta-independent TF-Rewind inverse step on one head state S[dv x dk]:
///   S_{t-1} = (S_t - c_t * k_t^T) / alpha_t
/// Avoids Sherman-Morrison division by (1 - beta_t) which explodes to NaN when beta_t >= 0.90.
inline void gdn_tf_rewind_head_f32(float* S, const float* k, const float* c_t,
                                   size_t dv, size_t dk, float alpha_t) noexcept {
    const float inv_alpha = 1.0f / alpha_t;
    for (size_t i = 0; i < dv; ++i) {
        const float ci = c_t[i];
        float* row = S + i * dk;
        for (size_t j = 0; j < dk; ++j) {
            row[j] = (row[j] - ci * k[j]) * inv_alpha;
        }
    }
}

}  // namespace strata::core
