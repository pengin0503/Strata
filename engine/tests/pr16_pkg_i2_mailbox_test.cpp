#include "strata/core/zero_copy_moe_mailbox.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>

namespace {

using strata::core::OverlapLatencyConfig;
using strata::core::OverlapLatencyEstimate;
using strata::core::ZeroCopyMoeMailboxSlot;
using strata::core::estimate_dual_stream_overlap_latency;
using strata::core::is_zero_copy_moe_mailbox_enabled;
using strata::core::kMailboxCacheLineBytes;
using strata::core::kQwen4HiddenDim;
using strata::core::kQwen4NumLayers;
using strata::core::kQwen4TopK;
using strata::core::kZeroCopyMoeMailboxEnvVar;
using strata::core::merge_shared_and_routed_deterministic;

void set_env_var(const char* name, const char* value) {
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
}

uint64_t fnv1a_update_float(uint64_t hash, float v) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    hash ^= static_cast<uint64_t>(bits);
    hash *= 1099511628211ULL;
    return hash;
}

float make_hidden_value(uint32_t token, uint32_t layer, std::size_t dim) noexcept {
    const uint32_t mix = (token * 131u + layer * 17u + static_cast<uint32_t>(dim) * 3u) & 0xFFu;
    return static_cast<float>(static_cast<int32_t>(mix) - 128) * 0.015625f +
           static_cast<float>(layer + 1u) * 0.001f +
           static_cast<float>(token + 1u) * 0.00025f;
}

void compute_cold_experts_canonical(
    uint32_t layer_id,
    uint32_t n_cold,
    const int32_t* expert_ids,
    const float* expert_weights,
    const float* hidden_in,
    float* cold_out,
    std::size_t n_embd) noexcept {
    for (std::size_t d = 0; d < n_embd; ++d) {
        float acc = 0.0f;
        const float x = hidden_in[d];
        for (uint32_t k = 0; k < n_cold; ++k) {
            const float gain = 0.5f + static_cast<float>((expert_ids[k] + static_cast<int32_t>(layer_id)) % 13) * 0.0625f;
            const float expert_val = x * gain + static_cast<float>(expert_ids[k] % 7) * 0.00390625f;
            const float weighted = expert_val * expert_weights[k];
            acc = acc + weighted;
        }
        cold_out[d] = acc;
    }
}

bool test_env_gating() {
    std::cout << "[TEST 1] Default OFF env gating (" << kZeroCopyMoeMailboxEnvVar << ")...\n";

    set_env_var(kZeroCopyMoeMailboxEnvVar, nullptr);
    const bool when_unset = is_zero_copy_moe_mailbox_enabled();

    set_env_var(kZeroCopyMoeMailboxEnvVar, "0");
    const bool when_zero = is_zero_copy_moe_mailbox_enabled();

    set_env_var(kZeroCopyMoeMailboxEnvVar, "true");
    const bool when_true_str = is_zero_copy_moe_mailbox_enabled();

    set_env_var(kZeroCopyMoeMailboxEnvVar, "10");
    const bool when_ten = is_zero_copy_moe_mailbox_enabled();

    set_env_var(kZeroCopyMoeMailboxEnvVar, "1");
    const bool when_one = is_zero_copy_moe_mailbox_enabled();

    set_env_var(kZeroCopyMoeMailboxEnvVar, nullptr);

    const bool ok = (!when_unset) && (!when_zero) && (!when_true_str) && (!when_ten) && when_one;
    std::cout << "  unset=" << when_unset
              << " \"0\"=" << when_zero
              << " \"true\"=" << when_true_str
              << " \"10\"=" << when_ten
              << " \"1\"=" << when_one
              << " (disabled Delta-KLD=0.0) -> " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

bool test_alignment_and_2thread_stress() {
    std::cout << "[TEST 2] Alignment (64B) & 2-thread SPSC stress test (40 layers x 16 tokens = 640 dispatches)...\n";

    static_assert(alignof(ZeroCopyMoeMailboxSlot) == 64, "ZeroCopyMoeMailboxSlot must be 64-byte aligned");

    ZeroCopyMoeMailboxSlot slot{};
    slot.reset();

    const std::uintptr_t base_addr = reinterpret_cast<std::uintptr_t>(&slot);
    const std::uintptr_t req_addr = reinterpret_cast<std::uintptr_t>(&slot.gpu_req_seq);
    const std::uintptr_t done_addr = reinterpret_cast<std::uintptr_t>(&slot.cpu_done_seq);
    const std::uintptr_t in_addr = reinterpret_cast<std::uintptr_t>(&slot.hidden_in[0]);
    const std::uintptr_t out_addr = reinterpret_cast<std::uintptr_t>(&slot.cold_out[0]);

    const bool align_ok =
        (alignof(ZeroCopyMoeMailboxSlot) == kMailboxCacheLineBytes) &&
        (base_addr % kMailboxCacheLineBytes == 0) &&
        (req_addr % kMailboxCacheLineBytes == 0) &&
        (done_addr % kMailboxCacheLineBytes == 0) &&
        ((done_addr - req_addr) >= kMailboxCacheLineBytes) &&
        (in_addr % kMailboxCacheLineBytes == 0) &&
        (out_addr % kMailboxCacheLineBytes == 0);

    constexpr uint32_t kNumTokens = 16;
    constexpr uint32_t kNumLayers = kQwen4NumLayers;
    constexpr uint64_t kTotalDispatches = static_cast<uint64_t>(kNumTokens) * static_cast<uint64_t>(kNumLayers);

    std::atomic<uint64_t> consumer_torn_reads{0};
    std::atomic<uint64_t> consumer_dispatches{0};

    std::thread consumer([&]() {
        uint64_t last_seq = 0;
        for (uint64_t step = 0; step < kTotalDispatches; ++step) {
            const uint64_t seq = slot.wait_request(last_seq);
            if (seq != last_seq + 1ULL) {
                consumer_torn_reads.fetch_add(1, std::memory_order_relaxed);
            }
            const uint32_t expected_token = static_cast<uint32_t>(step / kNumLayers);
            const uint32_t expected_layer = static_cast<uint32_t>(step % kNumLayers);

            if (slot.layer_id != expected_layer || slot.n_cold_experts == 0 || slot.n_cold_experts > kQwen4TopK) {
                consumer_torn_reads.fetch_add(1, std::memory_order_relaxed);
            } else {
                const float expected_h0 = make_hidden_value(expected_token, expected_layer, 0);
                const float expected_hlast = make_hidden_value(expected_token, expected_layer, kQwen4HiddenDim - 1);
                if (std::memcmp(&slot.hidden_in[0], &expected_h0, sizeof(float)) != 0 ||
                    std::memcmp(&slot.hidden_in[kQwen4HiddenDim - 1], &expected_hlast, sizeof(float)) != 0) {
                    consumer_torn_reads.fetch_add(1, std::memory_order_relaxed);
                }
            }

            compute_cold_experts_canonical(
                slot.layer_id,
                slot.n_cold_experts,
                slot.cold_expert_ids,
                slot.cold_expert_weights,
                slot.hidden_in,
                slot.cold_out,
                kQwen4HiddenDim);

            slot.publish_completion(seq);
            last_seq = seq;
            consumer_dispatches.fetch_add(1, std::memory_order_relaxed);
        }
    });

    std::vector<float> hidden_buf(kQwen4HiddenDim);
    std::vector<float> ref_cold_out(kQwen4HiddenDim);
    int32_t cold_ids[kQwen4TopK]{};
    float cold_weights[kQwen4TopK]{};

    uint64_t producer_torn_reads = 0;
    uint64_t actual_checksum = 14695981039346656037ULL;
    uint64_t expected_checksum = 14695981039346656037ULL;
    uint64_t completed_dispatches = 0;

    for (uint32_t token = 0; token < kNumTokens; ++token) {
        for (uint32_t layer = 0; layer < kNumLayers; ++layer) {
            const uint32_t dispatch_idx = token * kNumLayers + layer;
            const uint32_t n_cold = 1u + (dispatch_idx % 4u);

            float weight_sum = 0.0f;
            for (uint32_t k = 0; k < n_cold; ++k) {
                cold_ids[k] = static_cast<int32_t>((layer * 7u + token * 3u + k * 19u) % 256u);
                cold_weights[k] = 0.1f + 0.05f * static_cast<float>(k);
                weight_sum += cold_weights[k];
            }
            for (uint32_t k = 0; k < n_cold; ++k) {
                cold_weights[k] /= weight_sum;
            }

            for (std::size_t d = 0; d < kQwen4HiddenDim; ++d) {
                hidden_buf[d] = make_hidden_value(token, layer, d);
            }

            const uint64_t seq = slot.publish_request(
                layer, n_cold, cold_ids, cold_weights, hidden_buf.data(), kQwen4HiddenDim);

            compute_cold_experts_canonical(
                layer, n_cold, cold_ids, cold_weights, hidden_buf.data(), ref_cold_out.data(), kQwen4HiddenDim);

            slot.wait_completion(seq);
            ++completed_dispatches;

            for (std::size_t d = 0; d < kQwen4HiddenDim; ++d) {
                if (std::memcmp(&slot.cold_out[d], &ref_cold_out[d], sizeof(float)) != 0) {
                    ++producer_torn_reads;
                }
                actual_checksum = fnv1a_update_float(actual_checksum, slot.cold_out[d]);
                expected_checksum = fnv1a_update_float(expected_checksum, ref_cold_out[d]);
            }
        }
    }

    consumer.join();

    const uint64_t total_torn = producer_torn_reads + consumer_torn_reads.load(std::memory_order_relaxed);
    const bool ok = align_ok &&
                    (completed_dispatches == kTotalDispatches) &&
                    (consumer_dispatches.load(std::memory_order_relaxed) == kTotalDispatches) &&
                    (total_torn == 0) &&
                    (actual_checksum == expected_checksum);

    std::cout << "  alignof(ZeroCopyMoeMailboxSlot)=" << alignof(ZeroCopyMoeMailboxSlot)
              << " sizeof=" << sizeof(ZeroCopyMoeMailboxSlot)
              << " dispatches=" << completed_dispatches << "/" << kTotalDispatches
              << " torn_reads=" << total_torn
              << " checksum=0x" << std::hex << actual_checksum
              << " expected=0x" << expected_checksum << std::dec
              << " -> " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

bool test_deterministic_merge_and_latency_estimator() {
    std::cout << "[TEST 3] Bit-exact deterministic merge & 40-layer WDDM vs Zero-Copy Mailbox latency savings...\n";

    constexpr std::size_t kNumHotExperts = 5;
    std::vector<float> shared_out(kQwen4HiddenDim);
    std::vector<std::vector<float>> hot_outs(kNumHotExperts, std::vector<float>(kQwen4HiddenDim));
    std::vector<const float*> hot_ptrs(kNumHotExperts);
    float hot_weights[kNumHotExperts] = {0.22f, 0.18f, 0.14f, 0.11f, 0.09f};
    std::vector<float> cold_out(kQwen4HiddenDim);
    std::vector<float> merged_out(kQwen4HiddenDim);
    std::vector<float> ref_out(kQwen4HiddenDim);

    float max_abs_err = 0.0f;
    uint64_t bit_mismatches = 0;

    for (uint32_t layer = 0; layer < kQwen4NumLayers; ++layer) {
        for (std::size_t d = 0; d < kQwen4HiddenDim; ++d) {
            shared_out[d] = std::sin(static_cast<float>(layer * 31u + d) * 0.01f) * 0.75f;
            cold_out[d] = std::cos(static_cast<float>(layer * 17u + d) * 0.013f) * 0.25f;
        }
        for (std::size_t h = 0; h < kNumHotExperts; ++h) {
            hot_ptrs[h] = hot_outs[h].data();
            for (std::size_t d = 0; d < kQwen4HiddenDim; ++d) {
                hot_outs[h][d] = std::sin(static_cast<float>((layer + h + 1u) * 23u + d) * 0.007f);
            }
        }

        for (std::size_t d = 0; d < kQwen4HiddenDim; ++d) {
            float acc = shared_out[d];
            for (std::size_t h = 0; h < kNumHotExperts; ++h) {
                const float scaled = hot_outs[h][d] * hot_weights[h];
                acc = acc + scaled;
            }
            acc = acc + cold_out[d];
            ref_out[d] = acc;
        }

        merge_shared_and_routed_deterministic(
            shared_out.data(),
            hot_ptrs.data(),
            hot_weights,
            kNumHotExperts,
            cold_out.data(),
            merged_out.data(),
            kQwen4HiddenDim);

        for (std::size_t d = 0; d < kQwen4HiddenDim; ++d) {
            const float diff = std::fabs(merged_out[d] - ref_out[d]);
            if (diff > max_abs_err) {
                max_abs_err = diff;
            }
            if (std::memcmp(&merged_out[d], &ref_out[d], sizeof(float)) != 0) {
                ++bit_mismatches;
            }
        }
    }

    std::vector<float> hot_sum(kQwen4HiddenDim, 0.0f);
    std::vector<float> merged_prereduced(kQwen4HiddenDim, 0.0f);
    std::vector<float> ref_prereduced(kQwen4HiddenDim, 0.0f);
    for (std::size_t d = 0; d < kQwen4HiddenDim; ++d) {
        hot_sum[d] = hot_outs[0][d] * hot_weights[0];
        ref_prereduced[d] = (shared_out[d] + hot_sum[d]) + cold_out[d];
    }
    merge_shared_and_routed_deterministic(
        shared_out.data(), hot_sum.data(), cold_out.data(), merged_prereduced.data(), kQwen4HiddenDim);
    for (std::size_t d = 0; d < kQwen4HiddenDim; ++d) {
        const float diff = std::fabs(merged_prereduced[d] - ref_prereduced[d]);
        if (diff > max_abs_err) {
            max_abs_err = diff;
        }
        if (std::memcmp(&merged_prereduced[d], &ref_prereduced[d], sizeof(float)) != 0) {
            ++bit_mismatches;
        }
    }

    OverlapLatencyConfig cfg{};
    const OverlapLatencyEstimate est = estimate_dual_stream_overlap_latency(cfg);

    const bool merge_ok = (max_abs_err == 0.0f) && (bit_mismatches == 0);
    const bool est_ok = (est.num_layers == kQwen4NumLayers) &&
                        (est.wddm_per_layer_us > est.mailbox_overlap_per_layer_us) &&
                        (est.wddm_sync_only_saved_ms > 1.0) &&
                        (est.saved_total_ms > 0.0) &&
                        (est.speedup_ratio > 1.0);

    std::cout << std::fixed << std::setprecision(6)
              << "  merge max_abs_err=" << max_abs_err
              << " bit_mismatches=" << bit_mismatches
              << " (Delta-KLD=0.0)\n"
              << std::setprecision(3)
              << "  latency (40 layers, WDDM sync=" << cfg.wddm_sync_overhead_us << " us/layer):\n"
              << "    WDDM serialized:      " << est.wddm_per_layer_us << " us/layer (" << est.wddm_total_ms << " ms/tok)\n"
              << "    Zero-Copy + Overlap:  " << est.mailbox_overlap_per_layer_us << " us/layer (" << est.mailbox_overlap_total_ms << " ms/tok)\n"
              << "    WDDM sync-only saved: " << est.wddm_sync_only_saved_ms << " ms/tok\n"
              << "    CPU hidden/layer:     " << est.overlap_hidden_cpu_us_per_layer << " us/layer"
              << " (residual_wait=" << est.residual_cpu_wait_us_per_layer << " us/layer)\n"
              << "    Total saved:          " << est.saved_per_layer_us << " us/layer (" << est.saved_total_ms << " ms/tok, "
              << est.speedup_ratio << "x)\n"
              << "  -> " << ((merge_ok && est_ok) ? "PASS" : "FAIL") << "\n";

    return merge_ok && est_ok;
}

}  // namespace

int main() {
    std::cout << "=== PR #16 Wave 2 Package I2: Zero-Copy MoE Mailbox Verification ===\n";
    const bool t1 = test_env_gating();
    const bool t2 = test_alignment_and_2thread_stress();
    const bool t3 = test_deterministic_merge_and_latency_estimator();

    if (t1 && t2 && t3) {
        std::cout << "ALL TESTS PASSED (3/3)\n";
        return 0;
    }
    std::cerr << "TEST FAILURE\n";
    return 1;
}
