# Strata Unwired Asset Audit & Qwen4-Flash (125B-A6B + 51B PLE) Readiness Blueprint

**Date:** 2026-12-06  
**Target Branch:** `feat/pr11-thinking-adaptive-loop-flash-prep` (PR #11, stacked on Draft PR #10)  
**Target Hardware:** AMD Ryzen 7 9700X (8C/16T Zen 5, 512-bit AVX-512) + 32 GB DDR5-5600 + AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, 64 MiB Infinity Cache, **14.50 GiB Safe HIP Cap**) + PCIe Gen4 x16 / NVMe

---

## 1. Complete Audit of Unwired Sleeping Assets in `engine/include/strata/`

Static scan of `engine/include/strata/` against non-test translation units in `engine/src/` identified **35 headers with 0 runtime includes**. The highest-leverage assets fall into two strategic tracks:

### Track A — Thinking Efficiency, Accuracy & Adaptive Looped Execution (`alesha-v3`)

| Header | Core Primitives | Status / PR #11 Action |
|---|---|---|
| `core/v7_think_controls.hpp` | `V7ThinkControls` (`hesitation_penalty`, `think_hard_cap`, `swireasoning_entropy_h`) | **Wired in PR #11 Wave 1** via `ThinkEfficiencyEngine` |
| `core/rom_csc_exit.hpp` | `RomCscDetector`, `rom_csc_should_exit` (streaming confidence early-exit for `<think>`) | **Wired in PR #11 Wave 1** via `ThinkEfficiencyEngine` |
| `core/swireasoning.hpp` | `SwiReasoningState`, `swireasoning_step` (entropy-gated latent-thought switching) | **Wired in PR #11 Wave 1** via `ThinkEfficiencyEngine` |
| `core/gdn_thought_surgery.hpp` | `GdnSnapshotRing`, `gdn_tf_rewind_head_f32` (GDN recurrent-state checkpoint & rewind) | Ready for PR #11 Wave 2 (error-triggered thought rewind) |
| `core/expert_steering.hpp` | `steer_suppress_planning_experts`, `steer_add_direction_f32`, `tegu_ccd_contrast_logits` | Ready for PR #11 Wave 2 (MoE expert steering & contrastive decoding) |

### Track B — Qwen4-Flash (`flash_next` 125B-A6B + 51B N-gram PLE) Readiness

| Header | Core Primitives | Why Critical for Qwen4-Flash |
|---|---|---|
| `core/mira_tier_policy.hpp` | `MiraTierConfig`, `mira_compute_split` (95% HOT + 5% STAGE VRAM slots), `mira_admission_score` | Prevents VRAM thrashing across 512 experts x 48L = **24,576 routed experts** (`Qwen4FlashTierPlanner` wired in PR #11 Wave 1) |
| `core/router_lookahead_v2.hpp` | `build_lookahead_residual_input`, `predict_router_topk_f32`, `LatestLookaheadMailbox` | Predicts Layer L+1 Top-10 experts before Layer L finishes, hiding PCIe Gen4 / NVMe latency |
| `kernels/ngq2_ple_avx512.hpp` | `kFlashNextPleDim = 160`, `kFlashNextRowBytes = 40`, `kQwen4Ngq2Bpp = 2.0078125`, Zen 5 AVX-512 4 KB TLUT | Compresses Qwen4-Flash's **51B N-gram PLE** from ~95 GiB (BF16) to **11.92 GiB** (fits in 32 GB DDR5 + Zen 5 L1D TLUT) |
| `ngram/ple_cp2.hpp` | `ple_cp2_quantize_row`, `ple_cp2_dequantize_row` | Lightweight 2-bit per-row PLE fallback codec |
| `kernels/octave_kv.hpp` & `octave_kv_gfx1101.hpp` | 4-bit / 8-bit `gfx1101` KV cache compression | Keeps 12 QSA layers (`24Q:2KV`, `head_dim=256`) compact at 32K–262K context |
| `kernels/shifter_sq4_gfx1101.hpp` | `gfx1101` SQ4 fast dequant | Accelerates high-fanout MoE expert dequantization |
| `spec/sam_drafter.hpp` & `spec/ubtree_verify.hpp` | Suffix Automaton drafter + unified tree verify | Zero-VRAM-cost speculative drafting when `T=1` (mutually exclusive with `alesha-v3` `T>1`) |
| `core/pool_plan.hpp` & `core/win11_rt_priority.hpp` | Zen 5 thread-pool topology + Win11 RT priority | Prevents Windows 11 scheduler jitter during CPU-assisted PLE & async NVMe streaming |

---

## 2. PR #11 Wave 1 Additions (All Strictly Default-OFF)

1. **`engine/include/strata/core/adaptive_loop_controller.hpp`** (`AdaptiveLoopController`):
   - Phase-aware + entropy/margin-gated dynamic depth selector `T_t in {1, 2, 3}` for Titus `alesha-v3`.
   - Works identically across 40L (`q4_lite` 35B-A3B) and 48L (`flash_next` 125B-A6B).
   - Default-OFF (`STRATA_ADAPTIVE_LOOP=0`) returns `T=1` byte-identically.
2. **`engine/include/strata/core/think_efficiency_engine.hpp`** (`ThinkEfficiencyEngine`):
   - Unifies `v7_think_controls.hpp`, `rom_csc_exit.hpp`, and `swireasoning.hpp` into a single zero-allocation per-token controller:
     - **Hesitation Penalty** (`arXiv:2606.00206`): suppresses quantized overthinking markers inside `<think>`.
     - **Soft-to-Hard `</think>` Budget Ramp**: linear `+1.0 .. +8.0` logit boost from 85% to 100% of `think_hard_cap`, then hard close.
     - **ROM_CSC Early Exit**: streaming confidence stop when `rom_stop_prob` exceeds threshold.
     - **SwiReasoning Switch**: entropy-gated latent-thought transition.
3. **`engine/include/strata/core/qwen4_flash_tier_planner.hpp`** (`plan_qwen4_flash_3tier`):
   - Computes exact VRAM (14.50 GiB Safe HIP Cap), DDR5 (32 GB), and NVMe cold-tier allocations for Qwen4-Flash (125B-A6B + 51B PLE) using `mira_tier_policy.hpp` and `ngq2_ple_avx512.hpp`.

---

## 3. Verified Qwen4-Flash (125B-A6B + 51B PLE) 3-Tier Numbers on RX 7800 XT + 32 GB DDR5

Reference architecture (`Qwen3.8-Flash-Next` / Qwen4-Flash):
- **125B main + 51B N-gram PLE + 4B MTP (6B active)**, `48L` (`36 GDN + 12 QSA`), `n_embd=2560`, `512` experts (`10 routed + 1 shared`, `n_ff=640`), `24Q:2KV` (`head_dim=256`, `n_rot=64`).
- Verified by `pr11_thinking_adaptive_loop_test` (`g++ -std=c++17 -O2 -Wall -Wextra`):
  - Single routed expert @ 4.25 bpw: **2.49 MiB** (`24,576` experts total = **59.77 GiB**)
  - **Tier 0 — RX 7800 XT VRAM (14.50 GiB Safe Cap)**: **4,010 expert slots** (`3,809 HOT` + `201 STAGE` via `MiraTierConfig` 95%/5%)
  - **Tier 1 — Host DDR5-5600 (32 GB / 24 GiB usable)**: **11.92 GiB** NGQ2 2-bit 51B PLE + **12.08 GiB** warm expert cache
  - **Tier 2 — NVMe SSD Cold Expert Store**: **37.93 GiB** streamed on demand with `router_lookahead_v2.hpp` Top-10 lookahead prefetch
  - *(With 96 GB DDR5, Tier 2 NVMe spill drops to `0.00 GiB`.)*
