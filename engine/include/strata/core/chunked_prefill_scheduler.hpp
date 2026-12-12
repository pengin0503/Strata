#pragma once
// engine/include/strata/core/chunked_prefill_scheduler.hpp
//
// Pack 19 Lane 8 (Track B: SOTA Inference Harvest):
// vLLM V1 + Sarathi-Serve (OSDI 2024) + SplitFuse Stall-Free Chunked-Prefill
// and Continuous Batching Token-Budget Scheduler for local serving (strata-mix / strata).
//
// Key design invariants:
//   1. Strictly opt-in via dynamic env var STRATA_CHUNKED_PREFILL_SCHED (never static-cached; default OFF).
//   2. Unified per-step token budget aligned to Wave32/WMMA tile multiples (64/128/256/512/2048).
//   3. Decode-first, stall-free piggybacking: schedules all runnable decode tokens (1 + spec_k)
//      first, then fills remaining token budget with chunked prefill slices so 32K-256K prefills
//      never freeze interactive decode ITL.
//   4. Anti-starvation prefill progress quanta + VRAM headroom throttling & clean preemption
//      (SwapToHostRam or Recompute; strictly 0-SSD PASS).
//
// Self-contained C++20 header-only in namespace strata::core.

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

// Hardware & tile alignment constants.
inline constexpr std::uint32_t kChunkedPrefillWave32Tile = 32u;
inline constexpr std::uint32_t kChunkedPrefillWmmaTile = 64u;
inline constexpr std::uint32_t kChunkedPrefillDefaultBudget = 512u;
inline constexpr std::uint32_t kChunkedPrefillRx7800XtDisplayCapMiB = 15360u;  // RX 7800 XT Linux display cap
inline constexpr std::uint32_t kChunkedPrefillRx7800XtSafeHipCapMiB = 14848u;  // RX 7800 XT safe HIP cap
inline constexpr std::uint32_t kChunkedPrefillDualGpuCapMiB = 28672u;          // Dual-GPU 28 GiB cap
inline constexpr bool kChunkedPrefillZeroSsdPass = true;                       // Strictly 0-SSD preemption invariant

namespace detail {

inline const char* chunked_prefill_getenv(const char* name) noexcept {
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

inline bool chunked_prefill_env_truthy(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    char buf[8]{};
    std::size_t n = 0u;
    for (const char* p = v; *p != '\0'; ++p) {
        const auto c = static_cast<unsigned char>(*p);
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            continue;
        }
        if (n >= 7u) {
            return false;
        }
        buf[n++] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
    }
    buf[n] = '\0';
    return (n == 1u && buf[0] == '1') ||
           (n == 2u && buf[0] == 'o' && buf[1] == 'n') ||
           (n == 3u && buf[0] == 'y' && buf[1] == 'e' && buf[2] == 's') ||
           (n == 4u && buf[0] == 't' && buf[1] == 'r' && buf[2] == 'u' && buf[3] == 'e');
}

inline std::uint32_t chunked_prefill_env_u32(const char* name, std::uint32_t fallback) noexcept {
    const char* v = chunked_prefill_getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return fallback;
    }
    while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') {
        ++v;
    }
    // Strictly reject negative signs, plus signs, or non-digit prefixes (strtoull accepts '-').
    if (*v < '0' || *v > '9') {
        return fallback;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(v, &end, 10);
    if (errno == ERANGE || end == v) {
        return fallback;
    }
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') {
        ++end;
    }
    if (*end != '\0' || parsed > static_cast<unsigned long long>(std::numeric_limits<std::uint32_t>::max())) {
        return fallback;
    }
    return static_cast<std::uint32_t>(parsed);
}

inline std::uint32_t double_ceil_to_u32_sat(double x) noexcept {
    if (!std::isfinite(x)) {
        return (std::isnan(x) || x <= 0.0) ? 0u : std::numeric_limits<std::uint32_t>::max();
    }
    if (x <= 0.0) {
        return 0u;
    }
    const double c = std::ceil(x);
    if (c >= static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
        return std::numeric_limits<std::uint32_t>::max();
    }
    return static_cast<std::uint32_t>(c);
}

inline std::uint32_t saturating_add_u32(std::uint32_t a, std::uint32_t b) noexcept {
    const std::uint32_t max_v = std::numeric_limits<std::uint32_t>::max();
    return (a > max_v - b) ? max_v : (a + b);
}

inline std::uint32_t saturating_sub_u32(std::uint32_t a, std::uint32_t b) noexcept {
    return (a > b) ? (a - b) : 0u;
}

}  // namespace detail

/// Dynamic runtime env toggle for the chunked-prefill scheduler.
/// Reads STRATA_CHUNKED_PREFILL_SCHED on every invocation (never static-cached; default OFF).
inline bool chunked_prefill_sched_enabled() noexcept {
    return detail::chunked_prefill_env_truthy(detail::chunked_prefill_getenv("STRATA_CHUNKED_PREFILL_SCHED"));
}

/// Aligns a token budget down to a Wave32/WMMA tile multiple (returns 0 if budget == 0).
inline constexpr std::uint32_t align_token_budget_to_tile(
    std::uint32_t budget,
    std::uint32_t tile = kChunkedPrefillWmmaTile) noexcept {
    if (budget == 0u) {
        return 0u;
    }
    if (tile <= 1u) {
        return budget;
    }
    const std::uint32_t aligned = (budget / tile) * tile;
    return (aligned > 0u) ? aligned : budget;
}

/// Lifecycle phase of a request managed by ChunkedPrefillScheduler.
enum class RequestPhase : std::uint8_t {
    WaitingPrefill = 0,
    RunningPrefill = 1,
    RunningDecode = 2,
    Preempted = 3,
    Completed = 4,
    Cancelled = 5,
};

/// Preemption policy when VRAM headroom drops below the safety floor.
/// Strictly 0-SSD PASS: only host-RAM KV swap or stateless recomputation are permitted.
enum class PreemptionMode : std::uint8_t {
    None = 0,
    SwapToHostRam = 1,
    Recompute = 2,
};

/// Configuration for ChunkedPrefillScheduler.
struct ChunkedPrefillConfig {
    /// Unified per-step token budget (Wave32/WMMA tile multiples: e.g., 64, 128, 256, 512, 2048).
    std::uint32_t token_budget = kChunkedPrefillDefaultBudget;

    /// Wave32/WMMA tile quantum (32 or 64).
    std::uint32_t tile_alignment = kChunkedPrefillWmmaTile;

    /// Minimum prefill progress quantum granted when anti-starvation triggers.
    std::uint32_t min_prefill_chunk = kChunkedPrefillWmmaTile;

    /// Consecutive steps a runnable prefill may receive 0 tokens before anti-starvation reserves a quantum.
    std::uint32_t max_prefill_starvation_steps = 4u;

    /// Total VRAM cap in MiB (15360 MiB RX 7800 XT Linux display cap or 28672 MiB dual-GPU 28 GiB).
    std::uint32_t vram_cap_mib = kChunkedPrefillRx7800XtDisplayCapMiB;

    /// Hard minimum free VRAM headroom in MiB; falling below triggers preemption and admission block.
    std::uint32_t vram_safety_floor_mib = 512u;

    /// Soft VRAM headroom threshold in MiB; below this, prefill chunk sizes are throttled smoothly.
    std::uint32_t vram_throttle_headroom_mib = 1024u;

    /// Estimated incremental KV cache footprint in MiB per newly processed token (0.0 disables estimation).
    double kv_mib_per_token = 0.0625;

    /// Preemption strategy (strictly 0-SSD PASS: SwapToHostRam or Recompute).
    PreemptionMode default_preemption_mode = PreemptionMode::SwapToHostRam;

    /// If true, individual non-final prefill chunks are also aligned down to tile_alignment.
    /// Default false: unified batch (decode + prefill) fills exact Wave32/WMMA-aligned token_budget (Sarathi-Serve).
    bool align_prefill_chunks_to_tile = false;

    /// Maximum concurrent non-terminal requests admitted to the scheduler.
    std::uint32_t max_active_requests = 128u;

    static ChunkedPrefillConfig rx7800xt_default() noexcept {
        ChunkedPrefillConfig cfg;
        cfg.token_budget = 512u;
        cfg.tile_alignment = kChunkedPrefillWmmaTile;
        cfg.min_prefill_chunk = 64u;
        cfg.vram_cap_mib = kChunkedPrefillRx7800XtDisplayCapMiB;
        cfg.vram_safety_floor_mib = 512u;
        cfg.vram_throttle_headroom_mib = 1024u;
        return cfg;
    }

    static ChunkedPrefillConfig dual_gpu_28gib_default() noexcept {
        ChunkedPrefillConfig cfg;
        cfg.token_budget = 2048u;
        cfg.tile_alignment = kChunkedPrefillWmmaTile;
        cfg.min_prefill_chunk = 128u;
        cfg.vram_cap_mib = kChunkedPrefillDualGpuCapMiB;
        cfg.vram_safety_floor_mib = 1024u;
        cfg.vram_throttle_headroom_mib = 2048u;
        return cfg;
    }

    static ChunkedPrefillConfig from_env() noexcept {
        ChunkedPrefillConfig cfg = rx7800xt_default();
        const std::uint32_t env_budget = detail::chunked_prefill_env_u32("STRATA_CHUNKED_PREFILL_BUDGET", cfg.token_budget);
        cfg.token_budget = align_token_budget_to_tile(env_budget, cfg.tile_alignment);
        cfg.vram_cap_mib = detail::chunked_prefill_env_u32("STRATA_CHUNKED_PREFILL_VRAM_CAP_MIB", cfg.vram_cap_mib);
        cfg.vram_safety_floor_mib = detail::chunked_prefill_env_u32("STRATA_CHUNKED_PREFILL_VRAM_FLOOR_MIB", cfg.vram_safety_floor_mib);
        if (cfg.vram_throttle_headroom_mib < cfg.vram_safety_floor_mib) {
            cfg.vram_throttle_headroom_mib = cfg.vram_safety_floor_mib;
        }
        return cfg;
    }
};

/// Input specification for admitting a new request.
struct RequestSpec {
    std::uint64_t request_id = 0u;
    std::uint32_t prompt_tokens = 0u;
    std::uint32_t max_new_tokens = 128u;
    std::uint32_t spec_k = 0u;       // Speculative verify width -> decode step consumes (1 + spec_k) tokens
    std::uint32_t priority = 0u;     // Higher = higher priority; ties broken by arrival order (FCFS)
    std::uint32_t initial_kv_vram_mib = 0u;
};

/// Internal tracked state for each request.
struct RequestState {
    std::uint64_t request_id = 0u;
    std::uint64_t arrival_seq = 0u;
    std::uint32_t prompt_tokens = 0u;
    std::uint32_t max_new_tokens = 0u;
    std::uint32_t spec_k = 0u;
    std::uint32_t priority = 0u;

    RequestPhase phase = RequestPhase::WaitingPrefill;
    std::uint32_t prefill_done = 0u;
    std::uint32_t decode_done = 0u;
    std::uint32_t effective_prompt_tokens = 0u;  // Increases on Recompute preemption of a decode request
    std::uint32_t starved_steps = 0u;

    std::uint32_t kv_vram_mib = 0u;
    std::uint32_t host_ram_kv_mib = 0u;          // Non-zero while swapped to host RAM (0-SSD PASS)
    double kv_vram_frac_mib = 0.0;               // Sub-MiB accumulator for accurate KV tracking
    std::uint32_t preemption_count = 0u;
    PreemptionMode last_preemption_mode = PreemptionMode::None;

    std::uint32_t remaining_prefill_tokens() const noexcept {
        return detail::saturating_sub_u32(effective_prompt_tokens, prefill_done);
    }

    std::uint32_t remaining_decode_tokens() const noexcept {
        return detail::saturating_sub_u32(max_new_tokens, decode_done);
    }

    std::uint32_t decode_step_tokens() const noexcept {
        return detail::saturating_add_u32(1u, spec_k);
    }
};

/// A single scheduled decode or chunked-prefill slice within a step batch.
struct ScheduledSlice {
    std::uint64_t request_id = 0u;
    bool is_decode = false;
    std::uint32_t token_offset = 0u;
    std::uint32_t num_tokens = 0u;
    std::uint32_t spec_k = 0u;
    bool finishes_prefill = false;
};

/// Record of a VRAM-pressure preemption executed during a step (strictly 0-SSD PASS).
struct PreemptionAction {
    std::uint64_t request_id = 0u;
    PreemptionMode mode = PreemptionMode::SwapToHostRam;
    std::uint32_t reclaimed_vram_mib = 0u;
    bool zero_ssd_pass = kChunkedPrefillZeroSsdPass;
};

/// Per-step unified continuous-batching schedule produced by ChunkedPrefillScheduler.
struct StepPlan {
    std::uint64_t step_index = 0u;
    std::uint32_t token_budget = 0u;
    std::uint32_t decode_tokens_scheduled = 0u;
    std::uint32_t prefill_tokens_scheduled = 0u;
    std::uint32_t total_tokens_scheduled = 0u;

    std::uint32_t vram_used_mib_before = 0u;
    std::uint32_t vram_headroom_mib_before = 0u;
    std::uint32_t estimated_vram_after_mib = 0u;

    bool vram_throttled = false;
    bool anti_starvation_triggered = false;
    bool decode_stalled = false;

    std::vector<ScheduledSlice> decode_slices;
    std::vector<ScheduledSlice> prefill_slices;
    std::vector<PreemptionAction> preemptions;

    bool empty() const noexcept {
        return decode_slices.empty() && prefill_slices.empty();
    }
};

/// Cumulative scheduler telemetry.
struct SchedulerStats {
    std::uint64_t total_steps = 0u;
    std::uint64_t total_decode_tokens = 0u;
    std::uint64_t total_prefill_tokens = 0u;
    std::uint64_t total_preemptions = 0u;
    std::uint64_t total_resumes = 0u;
    std::uint64_t total_cancellations = 0u;
    std::uint64_t total_completions = 0u;
    std::uint64_t total_anti_starvation_grants = 0u;
    std::uint64_t total_vram_throttled_steps = 0u;
    std::uint64_t total_ssd_spills = 0u;  // Invariant: always 0 (0-SSD PASS)
};

/// Stall-free chunked-prefill & continuous-batching token-budget scheduler.
class ChunkedPrefillScheduler {
public:
    explicit ChunkedPrefillScheduler(ChunkedPrefillConfig cfg = ChunkedPrefillConfig::rx7800xt_default()) noexcept
        : cfg_(sanitize_config(cfg)) {}

    /// Admit a new request. Returns false on invalid/duplicate active ID or capacity exhaustion.
    bool add_request(const RequestSpec& spec) {
        if (spec.request_id == 0u) {
            return false;
        }
        auto it = requests_.find(spec.request_id);
        if (it != requests_.end() &&
            it->second.phase != RequestPhase::Completed &&
            it->second.phase != RequestPhase::Cancelled) {
            return false;
        }
        if (non_terminal_count() >= cfg_.max_active_requests) {
            return false;
        }

        RequestState st;
        st.request_id = spec.request_id;
        st.arrival_seq = ++next_arrival_seq_;
        st.prompt_tokens = spec.prompt_tokens;
        st.effective_prompt_tokens = spec.prompt_tokens;
        st.max_new_tokens = spec.max_new_tokens;
        st.spec_k = spec.spec_k;
        st.priority = spec.priority;
        st.kv_vram_mib = spec.initial_kv_vram_mib;
        st.kv_vram_frac_mib = static_cast<double>(spec.initial_kv_vram_mib);

        if (spec.prompt_tokens == 0u) {
            st.phase = (spec.max_new_tokens > 0u) ? RequestPhase::RunningDecode : RequestPhase::Completed;
            if (st.phase == RequestPhase::Completed) {
                ++stats_.total_completions;
            }
        } else {
            st.phase = RequestPhase::WaitingPrefill;
        }

        requests_[spec.request_id] = st;
        return true;
    }

    /// Cancel an active or preempted request and immediately release its tracked KV footprint.
    bool cancel_request(std::uint64_t request_id) noexcept {
        auto it = requests_.find(request_id);
        if (it == requests_.end()) {
            return false;
        }
        RequestState& st = it->second;
        if (st.phase == RequestPhase::Completed || st.phase == RequestPhase::Cancelled) {
            return false;
        }
        st.phase = RequestPhase::Cancelled;
        st.kv_vram_mib = 0u;
        st.host_ram_kv_mib = 0u;
        st.kv_vram_frac_mib = 0.0;
        ++stats_.total_cancellations;
        return true;
    }

    /// Synchronize exact KV VRAM usage for a request from an external KV allocator.
    bool update_request_vram(std::uint64_t request_id, std::uint32_t kv_vram_mib) noexcept {
        auto it = requests_.find(request_id);
        if (it == requests_.end()) {
            return false;
        }
        it->second.kv_vram_mib = kv_vram_mib;
        it->second.kv_vram_frac_mib = static_cast<double>(kv_vram_mib);
        return true;
    }

    /// Dynamically adjust speculative decoding lookahead width `spec_k` for a request.
    bool update_request_spec_k(std::uint64_t request_id, std::uint32_t spec_k) noexcept {
        auto it = requests_.find(request_id);
        if (it == requests_.end()) {
            return false;
        }
        it->second.spec_k = spec_k;
        return true;
    }

    /// Update per-step token budget at runtime.
    void set_token_budget(std::uint32_t budget) noexcept {
        cfg_.token_budget = budget;
    }

    /// Build the next unified continuous-batching step plan.
    /// Preemptions required to restore VRAM safety floor are applied immediately to request state.
    StepPlan schedule_step(std::uint32_t current_vram_used_mib) {
        StepPlan plan;
        plan.step_index = ++step_counter_;
        plan.token_budget = cfg_.token_budget;
        plan.vram_used_mib_before = current_vram_used_mib;
        plan.vram_headroom_mib_before = detail::saturating_sub_u32(cfg_.vram_cap_mib, current_vram_used_mib);

        std::uint32_t effective_vram_used = current_vram_used_mib;
        std::uint32_t headroom = plan.vram_headroom_mib_before;

        // Phase 1: Hard VRAM safety floor enforcement & preemption (strictly 0-SSD PASS).
        if (headroom < cfg_.vram_safety_floor_mib) {
            plan.vram_throttled = true;
            preempt_for_headroom(effective_vram_used, headroom, plan);
        }

        // Phase 2: Resume preempted requests once VRAM headroom recovers above soft threshold.
        if (headroom >= cfg_.vram_throttle_headroom_mib) {
            resume_preempted_requests(effective_vram_used, headroom);
        }

        // Collect runnable decode and prefill candidates.
        std::vector<RequestState*> decode_candidates;
        std::vector<RequestState*> prefill_candidates;
        decode_candidates.reserve(requests_.size());
        prefill_candidates.reserve(requests_.size());

        for (auto& kv : requests_) {
            RequestState& st = kv.second;
            if (st.phase == RequestPhase::RunningDecode && st.remaining_decode_tokens() > 0u) {
                decode_candidates.push_back(&st);
            } else if ((st.phase == RequestPhase::RunningPrefill || st.phase == RequestPhase::WaitingPrefill) &&
                       st.remaining_prefill_tokens() > 0u) {
                prefill_candidates.push_back(&st);
            }
        }

        // Sort decode candidates: highest priority first, then earliest arrival (FCFS).
        std::sort(decode_candidates.begin(), decode_candidates.end(),
                  [](const RequestState* a, const RequestState* b) {
                      if (a->priority != b->priority) {
                          return a->priority > b->priority;
                      }
                      return a->arrival_seq < b->arrival_seq;
                  });

        // Sort prefill candidates: RunningPrefill before WaitingPrefill (finish in-flight prompt first),
        // then highest priority, then earliest arrival.
        std::sort(prefill_candidates.begin(), prefill_candidates.end(),
                  [](const RequestState* a, const RequestState* b) {
                      const bool a_run = (a->phase == RequestPhase::RunningPrefill);
                      const bool b_run = (b->phase == RequestPhase::RunningPrefill);
                      if (a_run != b_run) {
                          return a_run;
                      }
                      if (a->priority != b->priority) {
                          return a->priority > b->priority;
                      }
                      return a->arrival_seq < b->arrival_seq;
                  });

        // Edge case: zero token budget -> cannot schedule any tokens.
        if (cfg_.token_budget == 0u) {
            plan.decode_stalled = !decode_candidates.empty();
            plan.estimated_vram_after_mib = effective_vram_used;
            if (plan.vram_throttled) {
                ++stats_.total_vram_throttled_steps;
            }
            return plan;
        }

        std::uint32_t remaining_budget = cfg_.token_budget;

        // Soft VRAM headroom throttling check.
        double headroom_above_floor_mib =
            (headroom > cfg_.vram_safety_floor_mib)
                ? static_cast<double>(headroom - cfg_.vram_safety_floor_mib)
                : 0.0;

        std::uint32_t prefill_vram_token_cap = remaining_budget;
        if (headroom < cfg_.vram_throttle_headroom_mib) {
            plan.vram_throttled = true;
            if (headroom <= cfg_.vram_safety_floor_mib) {
                prefill_vram_token_cap = 0u;
            } else {
                const std::uint32_t band =
                    detail::saturating_sub_u32(cfg_.vram_throttle_headroom_mib, cfg_.vram_safety_floor_mib);
                const double ratio = (band > 0u) ? (headroom_above_floor_mib / static_cast<double>(band)) : 0.0;
                const std::uint32_t scaled = static_cast<std::uint32_t>(std::floor(static_cast<double>(remaining_budget) * ratio));
                prefill_vram_token_cap = std::min(remaining_budget, std::max(scaled, std::min(cfg_.min_prefill_chunk, remaining_budget)));
            }
        }

        // Phase 3: Anti-starvation check for waiting/in-progress prefills.
        std::uint32_t prefill_reserve = 0u;
        if (!prefill_candidates.empty() && prefill_vram_token_cap > 0u && cfg_.max_prefill_starvation_steps > 0u) {
            std::uint32_t max_starved = 0u;
            std::uint32_t starved_rem = 0u;
            for (const RequestState* st : prefill_candidates) {
                if (st->starved_steps >= cfg_.max_prefill_starvation_steps && st->starved_steps >= max_starved) {
                    max_starved = st->starved_steps;
                    starved_rem = st->remaining_prefill_tokens();
                }
            }
            if (max_starved >= cfg_.max_prefill_starvation_steps && starved_rem > 0u) {
                // Only reserve if decode would otherwise consume into the minimum prefill quantum.
                std::uint64_t total_decode_demand = 0u;
                for (const RequestState* st : decode_candidates) {
                    total_decode_demand += static_cast<std::uint64_t>(st->decode_step_tokens());
                }
                const std::uint32_t target_quantum = std::min({cfg_.min_prefill_chunk, prefill_vram_token_cap, starved_rem});
                if (total_decode_demand + static_cast<std::uint64_t>(target_quantum) > static_cast<std::uint64_t>(remaining_budget)) {
                    prefill_reserve = target_quantum;
                    plan.anti_starvation_triggered = (prefill_reserve > 0u);
                    if (plan.anti_starvation_triggered) {
                        ++stats_.total_anti_starvation_grants;
                    }
                }
            }
        }

        // Phase 4: Decode-first scheduling (always schedule runnable decode before prefill).
        std::uint32_t decode_budget = detail::saturating_sub_u32(remaining_budget, prefill_reserve);
        double est_vram_added_mib = 0.0;

        for (RequestState* st : decode_candidates) {
            const std::uint32_t req_tokens = st->decode_step_tokens();
            const double req_kv_mib = estimate_kv_mib(req_tokens);

            const bool fits_budget = (req_tokens <= decode_budget);
            // Allow decode to proceed as long as VRAM stays within cap (overflow-safe & UB-free).
            const std::uint32_t projected_vram = detail::saturating_add_u32(
                effective_vram_used,
                detail::double_ceil_to_u32_sat(est_vram_added_mib + req_kv_mib));
            const bool fits_vram = (req_kv_mib <= 0.0) || (projected_vram <= cfg_.vram_cap_mib);

            if (fits_budget && fits_vram) {
                ScheduledSlice slice;
                slice.request_id = st->request_id;
                slice.is_decode = true;
                slice.token_offset = detail::saturating_add_u32(st->effective_prompt_tokens, st->decode_done);
                slice.num_tokens = req_tokens;
                slice.spec_k = st->spec_k;
                slice.finishes_prefill = false;

                plan.decode_slices.push_back(slice);
                plan.decode_tokens_scheduled = detail::saturating_add_u32(plan.decode_tokens_scheduled, req_tokens);
                decode_budget -= req_tokens;
                remaining_budget -= req_tokens;
                est_vram_added_mib += req_kv_mib;
                if (headroom_above_floor_mib > req_kv_mib) {
                    headroom_above_floor_mib -= req_kv_mib;
                } else {
                    headroom_above_floor_mib = 0.0;
                }
            } else {
                plan.decode_stalled = true;
            }
        }

        // Phase 5: Stall-free chunked prefill piggybacking in the remaining token budget.
        // If anti-starvation triggered, prioritize starved prefill requests first so the
        // reserved quantum is guaranteed to relieve starvation rather than going to a non-starved request.
        if (plan.anti_starvation_triggered && prefill_candidates.size() > 1u) {
            const std::uint32_t starve_thresh = cfg_.max_prefill_starvation_steps;
            std::stable_sort(prefill_candidates.begin(), prefill_candidates.end(),
                             [starve_thresh](const RequestState* a, const RequestState* b) {
                                 const bool a_starved = (a->starved_steps >= starve_thresh);
                                 const bool b_starved = (b->starved_steps >= starve_thresh);
                                 if (a_starved != b_starved) {
                                     return a_starved;
                                 }
                                 if (a_starved && a->starved_steps != b->starved_steps) {
                                     return a->starved_steps > b->starved_steps;
                                 }
                                 return false;
                             });
        }
        std::uint32_t prefill_budget = std::min(remaining_budget, prefill_vram_token_cap);

        for (RequestState* st : prefill_candidates) {
            if (prefill_budget == 0u) {
                break;
            }
            const std::uint32_t rem_prompt = st->remaining_prefill_tokens();
            if (rem_prompt == 0u) {
                continue;
            }

            std::uint32_t max_tokens_by_vram = prefill_budget;
            if (cfg_.kv_mib_per_token > 0.0) {
                if (headroom_above_floor_mib <= 0.0) {
                    plan.vram_throttled = true;
                    break;
                }
                const double allowed = std::floor(headroom_above_floor_mib / cfg_.kv_mib_per_token);
                if (allowed < 1.0) {
                    plan.vram_throttled = true;
                    break;
                }
                max_tokens_by_vram = (allowed >= static_cast<double>(prefill_budget))
                                         ? prefill_budget
                                         : static_cast<std::uint32_t>(allowed);
            }

            std::uint32_t chunk = std::min({prefill_budget, rem_prompt, max_tokens_by_vram});
            if (chunk == 0u) {
                continue;
            }

            // Optional per-chunk Wave32/WMMA alignment for non-final chunks.
            if (cfg_.align_prefill_chunks_to_tile && cfg_.tile_alignment > 1u && chunk < rem_prompt) {
                const std::uint32_t aligned = (chunk / cfg_.tile_alignment) * cfg_.tile_alignment;
                if (aligned > 0u) {
                    chunk = aligned;
                } else if (!plan.anti_starvation_triggered) {
                    // Remaining slice smaller than tile_alignment; wait for next step unless anti-starvation active.
                    continue;
                }
            }

            const double chunk_kv_mib = estimate_kv_mib(chunk);

            ScheduledSlice slice;
            slice.request_id = st->request_id;
            slice.is_decode = false;
            slice.token_offset = st->prefill_done;
            slice.num_tokens = chunk;
            slice.spec_k = 0u;
            slice.finishes_prefill = (chunk >= rem_prompt);

            plan.prefill_slices.push_back(slice);
            plan.prefill_tokens_scheduled = detail::saturating_add_u32(plan.prefill_tokens_scheduled, chunk);
            prefill_budget -= chunk;
            remaining_budget -= chunk;
            est_vram_added_mib += chunk_kv_mib;
            if (headroom_above_floor_mib > chunk_kv_mib) {
                headroom_above_floor_mib -= chunk_kv_mib;
            } else {
                headroom_above_floor_mib = 0.0;
            }
        }

        plan.total_tokens_scheduled =
            detail::saturating_add_u32(plan.decode_tokens_scheduled, plan.prefill_tokens_scheduled);
        plan.estimated_vram_after_mib = detail::saturating_add_u32(
            effective_vram_used,
            detail::double_ceil_to_u32_sat(est_vram_added_mib));

        if (plan.vram_throttled) {
            ++stats_.total_vram_throttled_steps;
        }

        return plan;
    }

    /// Commit execution results of a StepPlan back into scheduler state.
    /// `accepted_decode_tokens`: optional map of request_id -> accepted token count (for speculative decode).
    /// `eos_request_ids`: optional list of request IDs that emitted EOS on this step.
    void commit_step(
        const StepPlan& plan,
        const std::unordered_map<std::uint64_t, std::uint32_t>* accepted_decode_tokens = nullptr,
        const std::vector<std::uint64_t>* eos_request_ids = nullptr) {
        ++stats_.total_steps;
        stats_.total_decode_tokens += plan.decode_tokens_scheduled;
        stats_.total_prefill_tokens += plan.prefill_tokens_scheduled;

        std::unordered_map<std::uint64_t, bool> scheduled_prefill_ids;
        scheduled_prefill_ids.reserve(plan.prefill_slices.size());

        // Apply prefill slices.
        for (const ScheduledSlice& slice : plan.prefill_slices) {
            auto it = requests_.find(slice.request_id);
            if (it == requests_.end()) {
                continue;
            }
            RequestState& st = it->second;
            if (st.phase == RequestPhase::Cancelled || st.phase == RequestPhase::Completed) {
                continue;
            }
            scheduled_prefill_ids[st.request_id] = true;
            st.prefill_done = std::min(st.effective_prompt_tokens,
                                       detail::saturating_add_u32(st.prefill_done, slice.num_tokens));
            st.starved_steps = 0u;
            add_estimated_kv_vram(st, slice.num_tokens);

            if (st.prefill_done >= st.effective_prompt_tokens) {
                if (st.remaining_decode_tokens() > 0u) {
                    st.phase = RequestPhase::RunningDecode;
                } else {
                    complete_request_internal(st);
                }
            } else {
                st.phase = RequestPhase::RunningPrefill;
            }
        }

        // Apply decode slices.
        for (const ScheduledSlice& slice : plan.decode_slices) {
            auto it = requests_.find(slice.request_id);
            if (it == requests_.end()) {
                continue;
            }
            RequestState& st = it->second;
            if (st.phase == RequestPhase::Cancelled || st.phase == RequestPhase::Completed) {
                continue;
            }

            std::uint32_t accepted = slice.num_tokens;
            if (accepted_decode_tokens != nullptr) {
                auto acc_it = accepted_decode_tokens->find(st.request_id);
                if (acc_it != accepted_decode_tokens->end()) {
                    accepted = std::min(slice.num_tokens, acc_it->second);
                }
            }

            st.decode_done = std::min(st.max_new_tokens,
                                      detail::saturating_add_u32(st.decode_done, accepted));
            add_estimated_kv_vram(st, accepted);

            bool hit_eos = false;
            if (eos_request_ids != nullptr) {
                hit_eos = std::find(eos_request_ids->begin(), eos_request_ids->end(), st.request_id) != eos_request_ids->end();
            }

            if (hit_eos || st.decode_done >= st.max_new_tokens) {
                complete_request_internal(st);
            }
        }

        // Increment starvation counters for runnable prefill requests that got 0 tokens (when not VRAM-blocked).
        if (!plan.vram_throttled) {
            for (auto& kv : requests_) {
                RequestState& st = kv.second;
                if ((st.phase == RequestPhase::WaitingPrefill || st.phase == RequestPhase::RunningPrefill) &&
                    st.remaining_prefill_tokens() > 0u &&
                    scheduled_prefill_ids.find(st.request_id) == scheduled_prefill_ids.end()) {
                    st.starved_steps = detail::saturating_add_u32(st.starved_steps, 1u);
                }
            }
        }
    }

    /// Convenience helper: schedule and immediately commit a single step with default acceptance.
    StepPlan step_and_commit(std::uint32_t current_vram_used_mib) {
        StepPlan plan = schedule_step(current_vram_used_mib);
        commit_step(plan);
        return plan;
    }

    const RequestState* find_request(std::uint64_t request_id) const noexcept {
        auto it = requests_.find(request_id);
        return (it != requests_.end()) ? &it->second : nullptr;
    }

    std::size_t active_decode_count() const noexcept {
        std::size_t count = 0u;
        for (const auto& kv : requests_) {
            if (kv.second.phase == RequestPhase::RunningDecode) {
                ++count;
            }
        }
        return count;
    }

    std::size_t pending_prefill_count() const noexcept {
        std::size_t count = 0u;
        for (const auto& kv : requests_) {
            if (kv.second.phase == RequestPhase::WaitingPrefill ||
                kv.second.phase == RequestPhase::RunningPrefill) {
                ++count;
            }
        }
        return count;
    }

    std::size_t preempted_count() const noexcept {
        std::size_t count = 0u;
        for (const auto& kv : requests_) {
            if (kv.second.phase == RequestPhase::Preempted) {
                ++count;
            }
        }
        return count;
    }

    std::uint32_t total_tracked_kv_vram_mib() const noexcept {
        std::uint32_t sum = 0u;
        for (const auto& kv : requests_) {
            if (kv.second.phase != RequestPhase::Completed &&
                kv.second.phase != RequestPhase::Cancelled &&
                kv.second.phase != RequestPhase::Preempted) {
                sum = detail::saturating_add_u32(sum, kv.second.kv_vram_mib);
            }
        }
        return sum;
    }

    const ChunkedPrefillConfig& config() const noexcept { return cfg_; }
    const SchedulerStats& stats() const noexcept { return stats_; }

private:
    static ChunkedPrefillConfig sanitize_config(ChunkedPrefillConfig cfg) noexcept {
        if (cfg.tile_alignment == 0u) {
            cfg.tile_alignment = 1u;
        }
        if (cfg.min_prefill_chunk == 0u) {
            cfg.min_prefill_chunk = 1u;
        }
        if (cfg.vram_throttle_headroom_mib < cfg.vram_safety_floor_mib) {
            cfg.vram_throttle_headroom_mib = cfg.vram_safety_floor_mib;
        }
        if (!std::isfinite(cfg.kv_mib_per_token) || cfg.kv_mib_per_token < 0.0) {
            cfg.kv_mib_per_token = 0.0;
        }
        if (cfg.default_preemption_mode == PreemptionMode::None) {
            cfg.default_preemption_mode = PreemptionMode::SwapToHostRam;
        }
        if (cfg.max_active_requests == 0u) {
            cfg.max_active_requests = 1u;
        }
        return cfg;
    }

    std::size_t non_terminal_count() const noexcept {
        std::size_t count = 0u;
        for (const auto& kv : requests_) {
            if (kv.second.phase != RequestPhase::Completed &&
                kv.second.phase != RequestPhase::Cancelled) {
                ++count;
            }
        }
        return count;
    }

    double estimate_kv_mib(std::uint32_t num_tokens) const noexcept {
        return static_cast<double>(num_tokens) * cfg_.kv_mib_per_token;
    }

    void add_estimated_kv_vram(RequestState& st, std::uint32_t num_tokens) noexcept {
        if (cfg_.kv_mib_per_token <= 0.0 || num_tokens == 0u) {
            return;
        }
        st.kv_vram_frac_mib += estimate_kv_mib(num_tokens);
        const double rounded = std::floor(st.kv_vram_frac_mib + 1e-9);
        if (rounded >= static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
            st.kv_vram_mib = std::numeric_limits<std::uint32_t>::max();
        } else if (rounded > 0.0) {
            st.kv_vram_mib = static_cast<std::uint32_t>(rounded);
        }
    }

    void complete_request_internal(RequestState& st) noexcept {
        st.phase = RequestPhase::Completed;
        st.kv_vram_mib = 0u;
        st.host_ram_kv_mib = 0u;
        st.kv_vram_frac_mib = 0.0;
        ++stats_.total_completions;
    }

    /// Preempt lowest-priority / most-recently-admitted active requests (preferring prefill before decode)
    /// until free VRAM headroom >= vram_safety_floor_mib. Strictly 0-SSD PASS.
    void preempt_for_headroom(std::uint32_t& effective_vram_used,
                              std::uint32_t& headroom,
                              StepPlan& plan) {
        std::vector<RequestState*> victims;
        victims.reserve(requests_.size());
        for (auto& kv : requests_) {
            RequestState& st = kv.second;
            if ((st.phase == RequestPhase::RunningPrefill || st.phase == RequestPhase::RunningDecode) &&
                st.kv_vram_mib > 0u) {
                victims.push_back(&st);
            }
        }

        // Victim order: lowest priority first -> RunningPrefill before RunningDecode -> newest arrival (LIFO).
        std::sort(victims.begin(), victims.end(),
                  [](const RequestState* a, const RequestState* b) {
                      if (a->priority != b->priority) {
                          return a->priority < b->priority;
                      }
                      const bool a_prefill = (a->phase == RequestPhase::RunningPrefill);
                      const bool b_prefill = (b->phase == RequestPhase::RunningPrefill);
                      if (a_prefill != b_prefill) {
                          return a_prefill;
                      }
                      return a->arrival_seq > b->arrival_seq;
                  });

        for (RequestState* victim : victims) {
            if (headroom >= cfg_.vram_safety_floor_mib) {
                break;
            }
            const std::uint32_t reclaimed = victim->kv_vram_mib;
            const PreemptionMode mode = cfg_.default_preemption_mode;

            if (mode == PreemptionMode::SwapToHostRam) {
                victim->host_ram_kv_mib = detail::saturating_add_u32(victim->host_ram_kv_mib, reclaimed);
            } else {
                // Recompute mode: fold already-decoded tokens into effective prompt and reset prefill progress.
                victim->effective_prompt_tokens =
                    detail::saturating_add_u32(victim->prompt_tokens, victim->decode_done);
                victim->prefill_done = 0u;
                victim->host_ram_kv_mib = 0u;
            }

            victim->kv_vram_mib = 0u;
            victim->kv_vram_frac_mib = 0.0;
            victim->phase = RequestPhase::Preempted;
            victim->last_preemption_mode = mode;
            victim->preemption_count = detail::saturating_add_u32(victim->preemption_count, 1u);

            effective_vram_used = detail::saturating_sub_u32(effective_vram_used, reclaimed);
            headroom = detail::saturating_sub_u32(cfg_.vram_cap_mib, effective_vram_used);

            PreemptionAction act;
            act.request_id = victim->request_id;
            act.mode = mode;
            act.reclaimed_vram_mib = reclaimed;
            act.zero_ssd_pass = kChunkedPrefillZeroSsdPass;
            plan.preemptions.push_back(act);
            ++stats_.total_preemptions;
        }
    }

    /// Resume preempted requests (highest priority, earliest arrival first) if headroom allows.
    void resume_preempted_requests(std::uint32_t& effective_vram_used, std::uint32_t& headroom) {
        std::vector<RequestState*> preempted;
        for (auto& kv : requests_) {
            if (kv.second.phase == RequestPhase::Preempted) {
                preempted.push_back(&kv.second);
            }
        }
        if (preempted.empty()) {
            return;
        }
        std::sort(preempted.begin(), preempted.end(),
                  [](const RequestState* a, const RequestState* b) {
                      if (a->priority != b->priority) {
                          return a->priority > b->priority;
                      }
                      return a->arrival_seq < b->arrival_seq;
                  });

        for (RequestState* st : preempted) {
            const std::uint32_t restore_mib = st->host_ram_kv_mib;
            const std::uint32_t avail_above_floor = detail::saturating_sub_u32(headroom, cfg_.vram_safety_floor_mib);
            if (restore_mib > avail_above_floor) {
                continue;
            }
            st->kv_vram_mib = restore_mib;
            st->kv_vram_frac_mib = static_cast<double>(restore_mib);
            st->host_ram_kv_mib = 0u;
            effective_vram_used = detail::saturating_add_u32(effective_vram_used, restore_mib);
            headroom = detail::saturating_sub_u32(cfg_.vram_cap_mib, effective_vram_used);

            if (st->prefill_done >= st->effective_prompt_tokens) {
                st->phase = (st->remaining_decode_tokens() > 0u)
                                ? RequestPhase::RunningDecode
                                : RequestPhase::Completed;
            } else if (st->prefill_done > 0u) {
                st->phase = RequestPhase::RunningPrefill;
            } else {
                st->phase = RequestPhase::WaitingPrefill;
            }
            ++stats_.total_resumes;
        }
    }

    ChunkedPrefillConfig cfg_;
    SchedulerStats stats_{};
    std::uint64_t next_arrival_seq_ = 0u;
    std::uint64_t step_counter_ = 0u;
    std::unordered_map<std::uint64_t, RequestState> requests_;
};

}  // namespace strata::core
