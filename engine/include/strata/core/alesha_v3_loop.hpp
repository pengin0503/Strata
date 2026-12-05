#pragma once

// ============================================================================
// Jason Titus Looped-Qwen4-35B-A3B (alesha-v3) Recurrent-Depth Loop Engine
// ============================================================================
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::loop::alesha_v3 {

inline constexpr int kNumLayers       = 40;
inline constexpr int kCoreStartLayer  = 12;
inline constexpr int kCoreEndLayer    = 28;  // exclusive: L12..L27 (16 layers)
inline constexpr int kCoreNumLayers   = kCoreEndLayer - kCoreStartLayer;
inline constexpr int kNumStreams      = 4;
inline constexpr int kHiddenDim       = 2048;
inline constexpr int kStateDim        = kNumStreams * kHiddenDim;  // 8192
inline constexpr int kEntryInDim      = 2 * kStateDim;             // 16384
inline constexpr int kRank            = 128;
inline constexpr int kMaxExtraPasses  = 7;                         // T up to 8
inline constexpr int kNumMixers       = 4;
inline constexpr float kRmsEps        = 1e-6f;

inline constexpr std::array<int, kNumMixers> kMixerLocalSteps   = {3, 7, 11, 15};
inline constexpr std::array<int, kNumMixers> kMixerGlobalLayers = {15, 19, 23, 27};

enum class SHatMode {
    RmsMatch,
    MulRefRms,
};

struct AdapterSidecarConfig {
    SHatMode s_hat_mode      = SHatMode::RmsMatch;
    bool delta_rms_match     = true;
    int max_trained_passes   = 3;
    double loop_cd_omega     = 0.0;
    std::string mixer_source = "core_exit";
    std::string format       = "alesha-v3";

    int max_trained_slot() const noexcept {
        const int s = max_trained_passes - 2;
        if (s < 0) return 0;
        if (s >= kMaxExtraPasses) return kMaxExtraPasses - 1;
        return s;
    }
};

struct RuntimeSwitches {
    bool enabled             = false;
    int loop_passes          = 1;
    std::string adapter_path;
    std::string config_path;
    int delta_rms_override   = -1;
    int s_hat_mode_override  = -1;

    static RuntimeSwitches from_env();
};

struct WorkspaceEntryWeights {
    std::vector<float> entry_a;
    std::vector<float> entry_b;
    std::vector<float> g_mix_base;
    std::vector<float> g_mix_pass;
    std::vector<float> g_mix_rem;
    std::vector<float> g_state_base;
    std::vector<float> g_state_pass;
    std::vector<float> g_state_rem;
    std::vector<float> norm_a_weight;
    std::vector<float> norm_s_weight;
};

struct CrossPassMixerWeights {
    int global_layer = -1;
    int local_step   = -1;
    std::vector<float> delta_kappa;
    std::vector<float> dkappa_pass;
    std::vector<float> dkappa_rem;
    std::vector<float> gamma;
    std::vector<float> gamma_pass;
    std::vector<float> gamma_rem;
    std::vector<float> mix_a;
    std::vector<float> mix_b;
    std::vector<float> norm_weight;
};

struct LoadReport {
    size_t total_tensors_in_file = 0;
    size_t active_tensors_loaded = 0;
    size_t zero_lora_b_verified  = 0;
    std::string header_format;
};

struct PassSlot {
    int p_eff = 0;
    int r_eff = 0;
};

PassSlot compute_pass_slot(int pass_idx, int total_passes, int max_trained_slot) noexcept;
int state_slot_for(int global_layer, int pass_idx) noexcept;

struct AleshaV3StateLayout {
    int max_passes      = 1;
    int total_gdn_slots = 30;
    int total_qsa_pools = 10;

    static AleshaV3StateLayout for_max_passes(int max_passes) noexcept;
    static bool is_qsa_layer(int global_layer) noexcept;
    int gdn_slot(int global_layer, int pass_idx) const noexcept;
    int qsa_pool(int global_layer, int pass_idx) const noexcept;
};

bool parse_cli_args(int argc, const char* const* argv, RuntimeSwitches& sw, bool& mtp_requested, std::string& err);
int mixer_index_for_layer(int global_layer) noexcept;
void grouped_rms_norm_f32(const float* x, const float* weight, float* out, float eps = kRmsEps) noexcept;

class AleshaV3Adapter {
public:
    bool load(const std::string& safetensors_path,
              const std::string& sidecar_json_path,
              std::string& err,
              LoadReport* report = nullptr);

    bool is_loaded() const noexcept { return loaded_; }
    const AdapterSidecarConfig& config() const noexcept { return cfg_; }
    AdapterSidecarConfig& mutable_config() noexcept { return cfg_; }
    const WorkspaceEntryWeights& entry() const noexcept { return entry_; }
    const CrossPassMixerWeights& mixer(int idx) const noexcept { return mixers_[idx]; }

    void apply_workspace_entry(const float* s_prev,
                               const float* a,
                               int pass_idx,
                               int total_passes,
                               float* out) const;

    void apply_cross_pass_mixer(int mixer_idx,
                                const float* x,
                                const float* m_prev,
                                int pass_idx,
                                int total_passes,
                                float* out) const;

private:
    bool loaded_ = false;
    AdapterSidecarConfig cfg_;
    WorkspaceEntryWeights entry_;
    std::array<CrossPassMixerWeights, kNumMixers> mixers_;
};

struct FiringCounters {
    uint64_t tokens_fired      = 0;
    uint64_t entry_calls       = 0;
    uint64_t mixer_calls       = 0;
    uint64_t extra_core_layers = 0;
};

class AleshaV3LoopRuntime {
public:
    using LayerStepFn = std::function<bool(int global_layer, int pass_idx, int state_slot, float* R_8192, std::string& err)>;
    using BatchedLayerStepFn =
        std::function<bool(int global_layer, int pass_idx, int state_slot, int n_tokens, float* R_batch_Tx8192, std::string& err)>;

    bool init(const RuntimeSwitches& sw, bool mtp_enabled, std::string& err, LoadReport* report = nullptr);
    bool set_passes(int total_passes, bool mtp_enabled, std::string& err);
    static bool check_mtp_exclusivity(bool loop_enabled, int total_passes, bool mtp_enabled, std::string& err);

    bool is_enabled() const noexcept { return switches_.enabled; }
    int passes() const noexcept { return switches_.loop_passes; }
    bool is_active() const noexcept {
        return switches_.enabled && adapter_.is_loaded() && switches_.loop_passes > 1;
    }

    const AleshaV3Adapter& adapter() const noexcept { return adapter_; }
    AleshaV3Adapter& mutable_adapter() noexcept { return adapter_; }

    bool execute_40_layers(float* R_8192, const LayerStepFn& step_fn, std::string& err) const;
    bool execute_40_layers_batched(int n_tokens,
                                   float* R_batch_Tx8192,
                                   const BatchedLayerStepFn& step_fn,
                                   std::string& err) const;

    void record_firing(int n_tokens = 1) const noexcept;
    FiringCounters firing_counters() const noexcept;
    void reset_firing_counters() const noexcept;
    std::string format_firing_log() const;

private:
    RuntimeSwitches switches_;
    AleshaV3Adapter adapter_;
    mutable std::atomic<uint64_t> tokens_fired_{0};
    mutable std::atomic<uint64_t> entry_calls_{0};
    mutable std::atomic<uint64_t> mixer_calls_{0};
    mutable std::atomic<uint64_t> extra_core_layers_{0};
};

}  // namespace strata::loop::alesha_v3
