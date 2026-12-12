#pragma once
// engine/include/strata/core/overlap_async_scheduler.hpp
//
// Pack 20 Lane 7 (Track B: SOTA Harvest Wave 2):
// SGLang v0.5+ Zero-Overhead Overlap CPU/GPU Pipeline Scheduler.
//
// Pipelines CPU-side batch preparation for step (t+1) concurrently while the
// GPU (RX 7800 XT gfx1101 / RTX 3060 sm_86) executes step (t), eliminating
// CPU-scheduling GPU idle bubbles via:
//   1. Dynamic runtime opt-in toggle STRATA_OVERLAP_SCHEDULER (never
//      static-const cached; default OFF).
//   2. Double-buffered 2-slot ring (OverlapStepSlot, kNumSlots = 2) with
//      explicit lifecycle states:
//      Empty -> CpuPreparing -> ReadyForGpu -> GpuRunning -> AwaitingResolve -> Empty.
//   3. Speculative Future-Token Placeholder Resolution (kFutureTokenPlaceholder = -1):
//      step (t+1) is prepared on CPU before step (t)'s sampled tokens arrive D2H;
//      resolve_future_tokens() patches placeholders and prunes EOS/stop-token
//      requests (including full-batch cancellation) in O(batch_size).
//   4. OverlapPipelineTelemetry tracking cpu_prep_us, gpu_exec_us,
//      exposed_cpu_stall_us = max(0, cpu_prep_us - gpu_exec_us), and
//      overlap_efficiency() in [0, 1] with NaN/Inf/negative timing guards.
//   5. Thread-safe, reentrant SPSC state transitions with strict edge-case guards.
//
// Self-contained C++20 header-only in namespace strata::core.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr std::size_t kOverlapNumSlots = 2u;
inline constexpr std::int32_t kFutureTokenPlaceholder = -1;
inline constexpr std::int32_t kDefaultOverlapEosTokenId = 2;

namespace detail {

inline const char* overlap_sched_getenv(const char* name) noexcept {
    if (name == nullptr || name[0] == '\0') {
        return nullptr;
    }
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* val = std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return val;
}

inline bool overlap_sched_env_truthy(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    auto is_ws = [](unsigned char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    const char* p = v;
    while (*p != '\0' && is_ws(static_cast<unsigned char>(*p))) {
        ++p;
    }
    char buf[8]{};
    std::size_t n = 0u;
    while (*p != '\0' && !is_ws(static_cast<unsigned char>(*p))) {
        if (n >= 7u) {
            return false;
        }
        const auto c = static_cast<unsigned char>(*p);
        buf[n++] = (c >= 'A' && c <= 'Z')
                       ? static_cast<char>(c - 'A' + 'a')
                       : static_cast<char>(c);
        ++p;
    }
    while (*p != '\0') {
        if (!is_ws(static_cast<unsigned char>(*p))) {
            return false;
        }
        ++p;
    }
    buf[n] = '\0';
    return (n == 1u && buf[0] == '1') ||
           (n == 2u && buf[0] == 'o' && buf[1] == 'n') ||
           (n == 3u && buf[0] == 'y' && buf[1] == 'e' && buf[2] == 's') ||
           (n == 4u && buf[0] == 't' && buf[1] == 'r' && buf[2] == 'u' && buf[3] == 'e');
}

inline bool overlap_vec_contains_i32(const std::vector<std::int32_t>& vec,
                                     std::int32_t target) noexcept {
    for (std::int32_t v : vec) {
        if (v == target) {
            return true;
        }
    }
    return false;
}

}  // namespace detail

/// Dynamic runtime env toggle for the zero-overhead overlap CPU/GPU scheduler.
/// Reads STRATA_OVERLAP_SCHEDULER dynamically on every call (never static-cached; default OFF).
inline bool overlap_scheduler_enabled() noexcept {
    return detail::overlap_sched_env_truthy(
        detail::overlap_sched_getenv("STRATA_OVERLAP_SCHEDULER"));
}

/// Explicit lifecycle states for each double-buffered overlap ring slot.
enum class OverlapSlotState : std::uint8_t {
    Empty = 0,
    CpuPreparing = 1,
    ReadyForGpu = 2,
    GpuRunning = 3,
    AwaitingResolve = 4,
};

inline constexpr const char* overlap_slot_state_name(OverlapSlotState state) noexcept {
    switch (state) {
        case OverlapSlotState::Empty:
            return "Empty";
        case OverlapSlotState::CpuPreparing:
            return "CpuPreparing";
        case OverlapSlotState::ReadyForGpu:
            return "ReadyForGpu";
        case OverlapSlotState::GpuRunning:
            return "GpuRunning";
        case OverlapSlotState::AwaitingResolve:
            return "AwaitingResolve";
    }
    return "Unknown";
}

/// Result status codes for overlap scheduler state transitions.
enum class OverlapStatus : std::uint8_t {
    Ok = 0,
    EmptyBatch = 1,
    NoFreeSlot = 2,
    InvalidState = 3,
    UnknownStep = 4,
    GpuBusy = 5,
    UnresolvedPlaceholders = 6,
    AlreadyCompleted = 7,
    TokenCountMismatch = 8,
    BatchCancelledByEos = 9,
};

/// Single request entry inside an overlap step batch.
struct OverlapBatchEntry {
    std::uint64_t request_id = 0u;
    std::int32_t input_token_id = 0;
    std::uint32_t position = 0u;
    std::int32_t eos_token_id = kDefaultOverlapEosTokenId;
    std::vector<std::int32_t> stop_token_ids{};
    bool is_speculative_placeholder = false;
    bool cancelled_by_eos = false;

    bool is_stop_token(std::int32_t token_id,
                       const std::vector<std::int32_t>& global_stop_tokens = {}) const noexcept {
        if (token_id == eos_token_id) {
            return true;
        }
        if (detail::overlap_vec_contains_i32(stop_token_ids, token_id)) {
            return true;
        }
        return detail::overlap_vec_contains_i32(global_stop_tokens, token_id);
    }
};

/// Explicit request-keyed sampled token for out-of-order or sparse resolution.
struct OverlapSampledToken {
    std::uint64_t request_id = 0u;
    std::int32_t token_id = 0;
};

/// Double-buffered pipeline slot representing one step in flight.
struct OverlapStepSlot {
    std::size_t slot_index = 0u;
    std::uint64_t step_id = 0u;
    std::uint64_t depends_on_step_id = 0u;
    bool has_dependency = false;
    bool overlapped_with_gpu = false;
    OverlapSlotState state = OverlapSlotState::Empty;
    std::vector<OverlapBatchEntry> entries{};
    std::size_t unresolved_placeholder_count = 0u;
    bool cancelled = false;
    double cpu_prep_us = 0.0;
    double gpu_exec_us = 0.0;
    double resolve_us = 0.0;

    std::size_t batch_size() const noexcept {
        return entries.size();
    }

    bool has_unresolved_placeholders() const noexcept {
        return unresolved_placeholder_count > 0u;
    }

    void reset(std::size_t idx) noexcept {
        slot_index = idx;
        step_id = 0u;
        depends_on_step_id = 0u;
        has_dependency = false;
        overlapped_with_gpu = false;
        state = OverlapSlotState::Empty;
        entries.clear();
        unresolved_placeholder_count = 0u;
        cancelled = false;
        cpu_prep_us = 0.0;
        gpu_exec_us = 0.0;
        resolve_us = 0.0;
    }
};

/// Outcome of resolving future-token placeholders after a GPU step completes.
struct OverlapResolveResult {
    OverlapStatus status = OverlapStatus::Ok;
    std::uint64_t completed_step_id = 0u;
    std::uint64_t resolved_next_step_id = 0u;
    bool had_speculative_next_batch = false;
    std::size_t placeholders_patched = 0u;
    std::size_t eos_cancelled_count = 0u;
    std::size_t surviving_next_batch_size = 0u;
    bool next_batch_fully_cancelled = false;
    std::vector<std::uint64_t> cancelled_request_ids{};
};

/// Telemetry tracking CPU/GPU overlap efficiency and exposed CPU stall bubbles.
struct OverlapPipelineTelemetry {
    double cpu_prep_us = 0.0;
    double gpu_exec_us = 0.0;
    double exposed_cpu_stall_us = 0.0;
    double hidden_cpu_us = 0.0;
    double resolve_us = 0.0;
    std::uint64_t steps_completed = 0u;
    std::uint64_t overlapped_steps = 0u;
    std::uint64_t placeholders_patched_total = 0u;
    std::uint64_t eos_cancelled_entries_total = 0u;
    std::uint64_t eos_cancelled_batches_total = 0u;
    std::uint64_t invalid_timing_samples_guarded = 0u;

    /// Guards against NaN, +/-Inf, and negative durations.
    static double sanitize_timing_us(double us, std::uint64_t* guarded_counter = nullptr) noexcept {
        if (!std::isfinite(us) || us < 0.0) {
            if (guarded_counter != nullptr) {
                ++(*guarded_counter);
            }
            return 0.0;
        }
        return us;
    }

    /// Records one completed step's CPU prep and GPU execution durations.
    void record_step(double step_cpu_prep_us,
                     double step_gpu_exec_us,
                     bool was_overlapped = true) noexcept {
        const double c = sanitize_timing_us(step_cpu_prep_us, &invalid_timing_samples_guarded);
        const double g = sanitize_timing_us(step_gpu_exec_us, &invalid_timing_samples_guarded);
        const double stall = std::max(0.0, c - g);
        const double hidden = std::min(c, g);

        cpu_prep_us += c;
        gpu_exec_us += g;
        exposed_cpu_stall_us += stall;
        hidden_cpu_us += hidden;
        ++steps_completed;
        if (was_overlapped) {
            ++overlapped_steps;
        }
    }

    /// Fraction of CPU preparation time hidden behind GPU execution, in [0.0, 1.0].
    double overlap_efficiency() const noexcept {
        if (!std::isfinite(cpu_prep_us) || cpu_prep_us <= 0.0) {
            return 0.0;
        }
        if (!std::isfinite(exposed_cpu_stall_us) || exposed_cpu_stall_us < 0.0) {
            return 1.0;
        }
        const double eff = 1.0 - (exposed_cpu_stall_us / cpu_prep_us);
        if (!std::isfinite(eff)) {
            return 0.0;
        }
        return std::clamp(eff, 0.0, 1.0);
    }

    void reset() noexcept {
        *this = OverlapPipelineTelemetry{};
    }
};

/// Configuration for OverlapAsyncScheduler.
struct OverlapSchedulerConfig {
    std::int32_t default_eos_token_id = kDefaultOverlapEosTokenId;
    std::vector<std::int32_t> global_stop_token_ids{};
};

/// SGLang v0.5+ Zero-Overhead Overlap CPU/GPU Pipeline Scheduler.
///
/// Double-buffered 2-slot SPSC ring that overlaps CPU preparation of step (t+1)
/// with GPU execution of step (t). All state transitions are guarded by a
/// reentrant mutex so producer (CPU prep) and consumer (GPU launch/complete/resolve)
/// threads can operate safely without deadlocks or torn slot states.
class OverlapAsyncScheduler {
public:
    static constexpr std::size_t kNumSlots = kOverlapNumSlots;

    explicit OverlapAsyncScheduler(OverlapSchedulerConfig config = {})
        : config_(std::move(config)) {
        for (std::size_t i = 0u; i < kNumSlots; ++i) {
            slots_[i].reset(i);
        }
    }

    /// Begins CPU-side preparation of `step_id` in a free ring slot.
    /// Entries with `input_token_id == kFutureTokenPlaceholder` are marked as
    /// speculative placeholders to be patched once `depends_on_step_id` resolves.
    OverlapStatus begin_cpu_prepare(std::uint64_t step_id,
                                    std::vector<OverlapBatchEntry> entries,
                                    std::uint64_t depends_on_step_id = 0u,
                                    bool has_dependency = false) {
        std::lock_guard<std::recursive_mutex> lock(mu_);

        if (entries.empty()) {
            return OverlapStatus::EmptyBatch;
        }

        // Reject duplicate active step IDs currently in the ring.
        if (find_slot_by_step_locked(step_id) != kInvalidSlot) {
            return OverlapStatus::InvalidState;
        }

        const std::size_t free_idx = pick_empty_slot_locked(step_id);
        if (free_idx == kInvalidSlot) {
            return OverlapStatus::NoFreeSlot;
        }

        const bool gpu_busy_now = (find_slot_by_state_locked(OverlapSlotState::GpuRunning) != kInvalidSlot);

        auto& slot = slots_[free_idx];
        slot.reset(free_idx);
        slot.step_id = step_id;
        slot.depends_on_step_id = depends_on_step_id;
        slot.has_dependency = has_dependency;
        slot.overlapped_with_gpu = gpu_busy_now;
        slot.state = OverlapSlotState::CpuPreparing;

        std::size_t placeholders = 0u;
        for (auto& entry : entries) {
            entry.cancelled_by_eos = false;
            if (config_.default_eos_token_id != kDefaultOverlapEosTokenId &&
                entry.eos_token_id == kDefaultOverlapEosTokenId) {
                entry.eos_token_id = config_.default_eos_token_id;
            }
            if (entry.input_token_id == kFutureTokenPlaceholder) {
                entry.is_speculative_placeholder = true;
                ++placeholders;
            } else {
                entry.is_speculative_placeholder = false;
            }
        }
        slot.entries = std::move(entries);
        slot.unresolved_placeholder_count = placeholders;

        return OverlapStatus::Ok;
    }

    /// Completes CPU-side preparation for `step_id` and records its prep latency.
    /// Transitions CpuPreparing -> ReadyForGpu (or Empty if cancelled by EOS while preparing).
    OverlapStatus finish_cpu_prepare(std::uint64_t step_id, double cpu_prep_us) {
        std::lock_guard<std::recursive_mutex> lock(mu_);

        const std::size_t idx = find_slot_by_step_locked(step_id);
        if (idx == kInvalidSlot) {
            return OverlapStatus::UnknownStep;
        }

        auto& slot = slots_[idx];
        if (slot.state != OverlapSlotState::CpuPreparing) {
            return OverlapStatus::InvalidState;
        }

        slot.cpu_prep_us = OverlapPipelineTelemetry::sanitize_timing_us(
            cpu_prep_us, &telemetry_.invalid_timing_samples_guarded);
        if (find_slot_by_state_locked(OverlapSlotState::GpuRunning) != kInvalidSlot) {
            slot.overlapped_with_gpu = true;
        }

        if (slot.cancelled || slot.entries.empty()) {
            slot.reset(idx);
            return OverlapStatus::BatchCancelledByEos;
        }

        slot.state = OverlapSlotState::ReadyForGpu;
        return OverlapStatus::Ok;
    }

    /// Atomic convenience wrapper combining begin_cpu_prepare + finish_cpu_prepare.
    OverlapStatus prepare_cpu_step(std::uint64_t step_id,
                                   std::vector<OverlapBatchEntry> entries,
                                   double cpu_prep_us,
                                   std::uint64_t depends_on_step_id = 0u,
                                   bool has_dependency = false) {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        const OverlapStatus st = begin_cpu_prepare(
            step_id, std::move(entries), depends_on_step_id, has_dependency);
        if (st != OverlapStatus::Ok) {
            return st;
        }
        return finish_cpu_prepare(step_id, cpu_prep_us);
    }

    /// Launches a prepared, fully resolved slot onto the GPU (ReadyForGpu -> GpuRunning).
    OverlapStatus launch_gpu_step(std::uint64_t step_id) {
        std::lock_guard<std::recursive_mutex> lock(mu_);

        if (find_slot_by_state_locked(OverlapSlotState::GpuRunning) != kInvalidSlot) {
            return OverlapStatus::GpuBusy;
        }

        const std::size_t idx = find_slot_by_step_locked(step_id);
        if (idx == kInvalidSlot) {
            return OverlapStatus::UnknownStep;
        }

        auto& slot = slots_[idx];
        if (slot.state != OverlapSlotState::ReadyForGpu) {
            return OverlapStatus::InvalidState;
        }
        if (slot.cancelled || slot.entries.empty()) {
            return OverlapStatus::EmptyBatch;
        }
        if (slot.has_unresolved_placeholders()) {
            return OverlapStatus::UnresolvedPlaceholders;
        }

        slot.state = OverlapSlotState::GpuRunning;
        return OverlapStatus::Ok;
    }

    /// Marks GPU execution of `step_id` complete (GpuRunning -> AwaitingResolve)
    /// and updates OverlapPipelineTelemetry. Rejects double-complete calls cleanly.
    OverlapStatus complete_gpu_step(std::uint64_t step_id, double gpu_exec_us) {
        std::lock_guard<std::recursive_mutex> lock(mu_);

        const std::size_t idx = find_slot_by_step_locked(step_id);
        if (idx == kInvalidSlot) {
            if (has_completed_any_step_ && step_id == last_completed_step_id_) {
                return OverlapStatus::AlreadyCompleted;
            }
            return OverlapStatus::UnknownStep;
        }

        auto& slot = slots_[idx];
        if (slot.state == OverlapSlotState::AwaitingResolve) {
            return OverlapStatus::AlreadyCompleted;
        }
        if (slot.state != OverlapSlotState::GpuRunning) {
            return OverlapStatus::InvalidState;
        }

        const double clean_gpu_us = OverlapPipelineTelemetry::sanitize_timing_us(
            gpu_exec_us, &telemetry_.invalid_timing_samples_guarded);
        slot.gpu_exec_us = clean_gpu_us;
        slot.state = OverlapSlotState::AwaitingResolve;

        telemetry_.record_step(slot.cpu_prep_us, clean_gpu_us, slot.overlapped_with_gpu);
        return OverlapStatus::Ok;
    }

    /// Resolves speculative future-token placeholders in step (t+1) using the
    /// positional D2H `sampled_tokens` array from `completed_step` (step t) in O(batch_size).
    /// Also checks EOS/stop-token cancellation and releases `completed_step`'s slot to Empty.
    OverlapResolveResult resolve_future_tokens(std::uint64_t completed_step,
                                               const std::vector<std::int32_t>& sampled_tokens,
                                               double resolve_us = 0.0) {
        std::lock_guard<std::recursive_mutex> lock(mu_);

        OverlapResolveResult result{};
        result.completed_step_id = completed_step;

        const std::size_t comp_idx = find_slot_by_step_locked(completed_step);
        if (comp_idx == kInvalidSlot) {
            result.status = (has_completed_any_step_ && completed_step == last_completed_step_id_)
                                ? OverlapStatus::AlreadyCompleted
                                : OverlapStatus::UnknownStep;
            return result;
        }

        auto& comp_slot = slots_[comp_idx];
        if (comp_slot.state != OverlapSlotState::AwaitingResolve) {
            result.status = OverlapStatus::InvalidState;
            return result;
        }

        if (sampled_tokens.size() != comp_slot.entries.size()) {
            result.status = OverlapStatus::TokenCountMismatch;
            return result;
        }
        for (std::int32_t tok : sampled_tokens) {
            if (tok == kFutureTokenPlaceholder) {
                result.status = OverlapStatus::UnresolvedPlaceholders;
                return result;
            }
        }

        const double clean_resolve_us = OverlapPipelineTelemetry::sanitize_timing_us(
            resolve_us, &telemetry_.invalid_timing_samples_guarded);
        telemetry_.resolve_us += clean_resolve_us;

        // Build O(batch_size) request_id -> sampled_token lookup map.
        std::unordered_map<std::uint64_t, std::int32_t> token_by_req;
        token_by_req.reserve(comp_slot.entries.size() * 2u + 1u);
        for (std::size_t i = 0u; i < comp_slot.entries.size(); ++i) {
            token_by_req[comp_slot.entries[i].request_id] = sampled_tokens[i];
        }

        resolve_speculative_partner_locked(comp_idx, completed_step, token_by_req, result);

        // Release completed step slot back to Empty.
        last_completed_step_id_ = completed_step;
        has_completed_any_step_ = true;
        comp_slot.reset(comp_idx);
        return result;
    }

    /// Request-ID-keyed overload of resolve_future_tokens in O(batch_size).
    OverlapResolveResult resolve_future_tokens(
        std::uint64_t completed_step,
        const std::vector<OverlapSampledToken>& sampled_tokens,
        double resolve_us = 0.0) {
        std::lock_guard<std::recursive_mutex> lock(mu_);

        OverlapResolveResult result{};
        result.completed_step_id = completed_step;

        const std::size_t comp_idx = find_slot_by_step_locked(completed_step);
        if (comp_idx == kInvalidSlot) {
            result.status = (has_completed_any_step_ && completed_step == last_completed_step_id_)
                                ? OverlapStatus::AlreadyCompleted
                                : OverlapStatus::UnknownStep;
            return result;
        }

        auto& comp_slot = slots_[comp_idx];
        if (comp_slot.state != OverlapSlotState::AwaitingResolve) {
            result.status = OverlapStatus::InvalidState;
            return result;
        }

        if (sampled_tokens.empty()) {
            result.status = OverlapStatus::TokenCountMismatch;
            return result;
        }
        for (const auto& st : sampled_tokens) {
            if (st.token_id == kFutureTokenPlaceholder) {
                result.status = OverlapStatus::UnresolvedPlaceholders;
                return result;
            }
        }

        const double clean_resolve_us = OverlapPipelineTelemetry::sanitize_timing_us(
            resolve_us, &telemetry_.invalid_timing_samples_guarded);
        telemetry_.resolve_us += clean_resolve_us;

        std::unordered_map<std::uint64_t, std::int32_t> token_by_req;
        token_by_req.reserve(sampled_tokens.size() * 2u + 1u);
        for (const auto& st : sampled_tokens) {
            token_by_req[st.request_id] = st.token_id;
        }

        resolve_speculative_partner_locked(comp_idx, completed_step, token_by_req, result);

        last_completed_step_id_ = completed_step;
        has_completed_any_step_ = true;
        comp_slot.reset(comp_idx);
        return result;
    }

    /// Returns the lifecycle state of a ring slot (Empty if out of range).
    OverlapSlotState slot_state(std::size_t slot_index) const {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        if (slot_index >= kNumSlots) {
            return OverlapSlotState::Empty;
        }
        return slots_[slot_index].state;
    }

    /// Copies a thread-safe snapshot of a ring slot by index.
    bool get_slot_snapshot(std::size_t slot_index, OverlapStepSlot& out) const {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        if (slot_index >= kNumSlots) {
            return false;
        }
        out = slots_[slot_index];
        return true;
    }

    /// Copies a thread-safe snapshot of the active slot holding `step_id`.
    bool get_step_snapshot(std::uint64_t step_id, OverlapStepSlot& out) const {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        const std::size_t idx = find_slot_by_step_locked(step_id);
        if (idx == kInvalidSlot) {
            return false;
        }
        out = slots_[idx];
        return true;
    }

    /// Returns a snapshot of accumulated pipeline telemetry.
    OverlapPipelineTelemetry telemetry() const {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        return telemetry_;
    }

    /// Returns true if any slot is currently executing on the GPU.
    bool has_running_gpu_step() const {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        return find_slot_by_state_locked(OverlapSlotState::GpuRunning) != kInvalidSlot;
    }

    /// Returns the number of currently Empty slots in the 2-slot ring.
    std::size_t free_slot_count() const {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        std::size_t count = 0u;
        for (const auto& s : slots_) {
            if (s.state == OverlapSlotState::Empty) {
                ++count;
            }
        }
        return count;
    }

    /// Resets both ring slots (and optionally telemetry) to initial Empty state.
    void reset(bool reset_telemetry = true) {
        std::lock_guard<std::recursive_mutex> lock(mu_);
        for (std::size_t i = 0u; i < kNumSlots; ++i) {
            slots_[i].reset(i);
        }
        has_completed_any_step_ = false;
        last_completed_step_id_ = 0u;
        if (reset_telemetry) {
            telemetry_.reset();
        }
    }

private:
    static constexpr std::size_t kInvalidSlot = std::numeric_limits<std::size_t>::max();

    std::size_t find_slot_by_step_locked(std::uint64_t step_id) const noexcept {
        for (std::size_t i = 0u; i < kNumSlots; ++i) {
            if (slots_[i].state != OverlapSlotState::Empty && slots_[i].step_id == step_id) {
                return i;
            }
        }
        return kInvalidSlot;
    }

    std::size_t find_slot_by_state_locked(OverlapSlotState state) const noexcept {
        for (std::size_t i = 0u; i < kNumSlots; ++i) {
            if (slots_[i].state == state) {
                return i;
            }
        }
        return kInvalidSlot;
    }

    std::size_t pick_empty_slot_locked(std::uint64_t step_id) const noexcept {
        const std::size_t preferred = static_cast<std::size_t>(step_id % kNumSlots);
        if (slots_[preferred].state == OverlapSlotState::Empty) {
            return preferred;
        }
        for (std::size_t i = 0u; i < kNumSlots; ++i) {
            if (slots_[i].state == OverlapSlotState::Empty) {
                return i;
            }
        }
        return kInvalidSlot;
    }

    void resolve_speculative_partner_locked(
        std::size_t comp_idx,
        std::uint64_t completed_step,
        const std::unordered_map<std::uint64_t, std::int32_t>& token_by_req,
        OverlapResolveResult& result) {
        const std::size_t partner_idx = (comp_idx + 1u) % kNumSlots;
        auto& next_slot = slots_[partner_idx];

        const bool partner_active =
            (next_slot.state == OverlapSlotState::ReadyForGpu ||
             next_slot.state == OverlapSlotState::CpuPreparing);
        const bool partner_depends =
            partner_active &&
            (next_slot.has_dependency
                 ? (next_slot.depends_on_step_id == completed_step)
                 : next_slot.has_unresolved_placeholders());

        if (!partner_depends) {
            return;
        }

        result.had_speculative_next_batch = true;
        result.resolved_next_step_id = next_slot.step_id;

        // Single O(batch_size) pass: patch placeholders and compact out EOS/stop entries.
        std::size_t write_pos = 0u;
        std::size_t remaining_placeholders = 0u;
        for (std::size_t i = 0u; i < next_slot.entries.size(); ++i) {
            auto& entry = next_slot.entries[i];
            const auto it = token_by_req.find(entry.request_id);
            if (it != token_by_req.end()) {
                const std::int32_t sampled = it->second;
                if (entry.input_token_id == kFutureTokenPlaceholder) {
                    entry.input_token_id = sampled;
                    entry.is_speculative_placeholder = false;
                    ++result.placeholders_patched;
                }
                if (entry.is_stop_token(sampled, config_.global_stop_token_ids)) {
                    entry.cancelled_by_eos = true;
                    ++result.eos_cancelled_count;
                    result.cancelled_request_ids.push_back(entry.request_id);
                    continue;  // Prune EOS-finished request from speculative next batch.
                }
            } else if (entry.input_token_id == kFutureTokenPlaceholder) {
                ++remaining_placeholders;
            }

            if (write_pos != i) {
                next_slot.entries[write_pos] = std::move(entry);
            }
            ++write_pos;
        }
        next_slot.entries.resize(write_pos);
        next_slot.unresolved_placeholder_count = remaining_placeholders;
        result.surviving_next_batch_size = next_slot.entries.size();

        telemetry_.placeholders_patched_total += result.placeholders_patched;
        telemetry_.eos_cancelled_entries_total += result.eos_cancelled_count;

        if (next_slot.entries.empty()) {
            result.next_batch_fully_cancelled = true;
            ++telemetry_.eos_cancelled_batches_total;
            if (next_slot.state == OverlapSlotState::CpuPreparing) {
                // Keep CpuPreparing state until finish_cpu_prepare observes cancellation.
                next_slot.cancelled = true;
            } else {
                next_slot.reset(partner_idx);
            }
        }
    }

    OverlapSchedulerConfig config_{};
    mutable std::recursive_mutex mu_{};
    std::array<OverlapStepSlot, kNumSlots> slots_{};
    OverlapPipelineTelemetry telemetry_{};
    bool has_completed_any_step_ = false;
    std::uint64_t last_completed_step_id_ = 0u;
};

}  // namespace strata::core
