# RX 7800 XT (`gfx1101`) Unified `strata::common` Core Architecture

**Date:** 2026-12-07  
**Target Hardware:** AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs / 30 WGPs, 64 MiB MALL / Infinity Cache, 624 GB/s GDDR6, 16 GiB VRAM) + AMD Ryzen 7 9700X (8C/16T Zen 5, AVX-512, 32 GiB DDR5-5600)  
**Supported OS / Runtime:** Bare-Metal Linux (ROCm `10.2.0` / `amdgpu`) & Windows 11 (WDDM / ROCm `10.2`)  
**Scope:** Unified `engine/include/strata/common/` layer shared across **Qwen4-35B-A3B (PR #20)**, **Gemma 4 family (PR #21)**, and **MiniCPM5-15B-A2.5B + DSpark (PR #22)** (`ink_*` / `inkling2` untouched)

---

## 1. Architectural Overview & Header Inventory

`strata::common` consolidates hardware guards, OS memory governance, Zen 5 / RDNA 3 hybrid scheduling, cleanroom hierarchical KV compression, tiered KV paging, adaptive speculative control, and MoE hotset / Trust-KL routing into eight standalone, header-only C++17 modules under `engine/include/strata/common/`:

| Header | Primary Responsibility | Shared Across |
|---|---|---|
| `rx7800xt_env_guard.hpp` | Platform caps (Linux ROCm 10.2.0 vs Win11 WDDM), opt-in default-OFF flag parser, backward-compatible alias chains, `audit_rx7800xt_safety()`, `ModelFamilyPolicy` | Qwen4, Gemma4, MiniCPM5 |
| `rx7800xt_os_mem_guard.hpp` | `/proc/meminfo` 0-SSD monitor, `madvise`/`mlock` helpers, WDDM anti-sawtooth hysteresis & `WddmDxgiReclaimTracker`, Win32 2 MiB large-page planner | Qwen4, Gemma4, MiniCPM5 |
| `zen5_hybrid_scheduler.hpp` | Ryzen 7 9700X core pinning (Cores 0–6 workers, Core 7 GPU), adaptive spin policy, 64B-aligned `ZeroCopyDoorbellSlab` & `ZeroCopyMoeMailboxSlot`, lock-free SPSC ring, deterministic `((shared + gpu_hot) + cpu_cold)` reduction | Qwen4-35B-A3B, Gemma4-26B-A4B, MiniCPM5-15B-A2.5B |
| `rdna3_wave32_primitives.hpp` | `Gfx1101HardwareSpec` (60 CUs, 30 WGPs, Wave32, 64 KiB LDS/CU, 64 MiB MALL, <= 64 VGPR guardrail), `MallCachePolicy` (`HOT_PIN` vs `NT_STREAMING`), Wave32 BF16 WMMA Flash Attention tiling | Qwen4, Gemma4, MiniCPM5 |
| `photon_r_kv_cleanroom.hpp` | Cleanroom PHOTON-R (arXiv:2512.20687) hierarchical KV compression: `DualSlotMinEntropySplit`, `SemigroupParentCompactor`, `PostRoPeConvexZeroBreaker`, `OnlineDcTracker`, `SeparableRopeDcCorrector` | Qwen4 QSA, Gemma4 Global/SWA, MiniCPM5 33L |
| `rx7800xt_kv_tiered_pager.hpp` | 3-Tier Paged KV Manager (Tier 0 VRAM Protected, Tier 1 VRAM Compressed, Tier 2 Host Pinned), `ModelKvConstraintPolicy` (Gemma4 `Q4_0`/`K8V4` rejection), `DistributedQuotaWaterFiller` (water-fill + Greedy NMS + coalesced H2D DMA) | MiniCPM5 33L, Qwen4 10L QSA, Gemma4 SWA+Global |
| `adaptive_spec_controller.hpp` | `AdaptiveDraftWidthController` (short-output guard `<= 16`, EMA acceptance tracker, RAM-spill step-down), `PhaseAwareTempController` (`<think>` / `<|channel>thought` state machine), `verify_speculative_lossless()` (`Delta-KLD = 0.0`) | Qwen4 MTP, Gemma4 4L G-MTP, MiniCPM5 5L DSpark |
| `moe_hotset_and_trustkl.hpp` | Online EWMA hotset tracker, variable-size knapsack / frequency VRAM expert residency, cold-miss dynamic Top-K pruning, ReMoE Trust-KL router adaptation across 128E / 160E / 256E | Qwen4-35B-A3B, Gemma4-26B-A4B, MiniCPM5-15B-A2.5B |

---

## 2. Common vs. Model-Specific Boundary

To prevent duplication across PR #20, PR #21, and PR #22 while preserving exact model-specific numerics and tensor layouts, `strata::common` enforces a strict architectural boundary:

| Layer / Concern | Unified in `strata::common` | Model-Specific (Engine / Kernel Layer) |
|---|---|---|
| **Environment & Safety Audit** | `Rx7800XtEnvFlags`, alias chains, `audit_rx7800xt_safety()`, `GPU_MAX_HW_QUEUES` / `HSA_OVERRIDE_GFX_VERSION` / `IQ2` guards | Model CLI presets & `.strata` / GGUF manifest loading |
| **OS & VRAM / RAM Governance** | Linux ROCm `15872 MiB` / `28160 MiB` vs Win11 WDDM `14848 MiB` / `26112 MiB` caps, `SwapUsed == 0`, `WddmDxgiReclaimTracker`, 2 MiB large-page plan | Model-specific static weight + PLE table pinning sizes |
| **Zen 5 + RX 7800 XT Hybrid Execution** | 7+1 core affinity (`0x7F` workers, `0x80` GPU), 64B `ZeroCopyMoeMailboxSlot` (`kMaxHiddenDim=4096`, `kMaxTopK=16`), SPSC ring, deterministic `((shared + hot) + cold)` merge | Expert quant decode kernels (IQ3_S, IQ4_XS, Q4_0), router gating math |
| **RDNA 3 Wave32 & MALL** | `Gfx1101HardwareSpec`, 48 MiB MALL hot-pin budget, `NT_STREAMING` for cold experts & KV > 32K, <= 64 VGPR guardrail, BF16 WMMA tile geometry | Model attention kernels: Qwen4 GDN+QSA (`d=256`), Gemma4 SWA (`1024`) + Global (`d=512`, `K=V` stride `640`), MiniCPM5 33L (`d=128`) |
| **KV Compression & Tiered Paging** | Cleanroom PHOTON-R dual-slot/semigroup/convex/DC math, 3-tier page table, `DistributedQuotaWaterFiller` + Greedy NMS + DMA coalescing | `ModelKvConstraintPolicy` presets (e.g., Gemma4 `Q4_0`/`K8V4` forbidden, MiniCPM5 Octave Polar3.0/3.5, Qwen4 `Q8_0`/`K8V4`) |
| **Speculative Decoding** | `AdaptiveDraftWidthController`, `PhaseAwareTempController`, `verify_speculative_lossless()` | Drafter forward pass & pack weights: Qwen4 MTP / DFlash2, Gemma4 4L G-MTP, MiniCPM5 5L DSpark (`initial_n=7`) |
| **MoE Hotset & Trust-KL** | EWMA hotset tracking, knapsack residency, Trust-KL damping & hard-reject backoff (`<= 0.005`), 128E/160E/256E support | Layer count, `top_k` (`8` vs `6`), shared-expert vs routed-expert split |
| **Inkling / `ink_*` Isolation** | Strictly excluded | `engine/include/strata/core/ink_*`, `engine/src/inkling2/*` remain untouched |

---

## 3. Unified `STRATA_RX7800XT_*` Flags & Alias Mapping

All optimization switches are **strictly opt-in and default OFF**. Unless explicitly enabled, every code path preserves `Delta-KLD = 0.0` and zero extra overhead.

### 3.1. Opt-In Parsing Semantics

- **`rx7800xt_env_guard.hpp` (`eval_opt_in_alias_chain`)**: Evaluates each alias array in priority order (canonical `STRATA_RX7800XT_*` first, then model/legacy aliases). The first non-empty variable encountered determines the result: only exact `"1"` enables (`true`); unset, `""`, `"0"`, or any non-`"1"` token evaluates to `false`.
- **Module-level helpers** (`rx7800xt_os_mem_guard.hpp`, `zen5_hybrid_scheduler.hpp`, `rdna3_wave32_primitives.hpp`, `rx7800xt_kv_tiered_pager.hpp`, `adaptive_spec_controller.hpp`): Also accept case-insensitive `"1"`, `"true"`, `"on"`, `"yes"` when explicitly querying module guards, while defaulting to `false` when unset or `"0"` / `"off"`.

### 3.2. Canonical Flags & Backward-Compatible Aliases

| Canonical Flag (`STRATA_RX7800XT_*`) | Backward-Compatible Aliases (Priority Order) | Default | Governing Header |
|---|---|---|---|
| `STRATA_RX7800XT_OS_TUNE` | `STRATA_MINICPM5_OS_TUNE`, `STRATA_STRICT_ZERO_SSD` *(plus `STRATA_WDDM_ANTI_SAWTOOTH`, `STRATA_WIN32_LARGE_PAGES`)* | OFF | `rx7800xt_env_guard.hpp`, `rx7800xt_os_mem_guard.hpp` |
| `STRATA_RX7800XT_NT_MALL` | `STRATA_MINICPM5_NT_MALL`, `STRATA_GEMMA4_MOE_NT_MALL` | OFF | `rx7800xt_env_guard.hpp`, `rdna3_wave32_primitives.hpp` |
| `STRATA_RX7800XT_RDNA3_FA` | `STRATA_MINICPM5_RDNA3_FA`, `STRATA_GEMMA4_RDNA3_FA` | OFF | `rx7800xt_env_guard.hpp`, `rdna3_wave32_primitives.hpp` |
| `STRATA_RX7800XT_DUAL_STREAM` | `STRATA_MINICPM5_DUAL_STREAM`, `STRATA_GEMMA4_MOE_DUAL_STREAM` | OFF | `rx7800xt_env_guard.hpp`, `zen5_hybrid_scheduler.hpp` |
| `STRATA_RX7800XT_ZEN5_COLD` | `STRATA_MINICPM5_ZEN5_COLD_EXPERT`, `STRATA_ZEN5_FAST_POOL` | OFF | `rx7800xt_env_guard.hpp`, `zen5_hybrid_scheduler.hpp` |
| `STRATA_RX7800XT_HOTSET` | `STRATA_MINICPM5_HOTSET_REBALANCE` | OFF | `rx7800xt_env_guard.hpp`, `zen5_hybrid_scheduler.hpp`, `moe_hotset_and_trustkl.hpp` |
| `STRATA_RX7800XT_TRUSTKL` | `STRATA_MINICPM5_TRUSTKL_TOPK`, `STRATA_COLD_DYNAMIC_TOPK` | OFF | `rx7800xt_env_guard.hpp`, `moe_hotset_and_trustkl.hpp` |
| `STRATA_RX7800XT_KV_PAGER` | `STRATA_MINICPM5_OCTAVE_KV`, `STRATA_GEMMA4_KV_RING`, `STRATA_QSA_HOST_KV_OFFLOAD` | OFF | `rx7800xt_env_guard.hpp`, `rx7800xt_kv_tiered_pager.hpp` |
| `STRATA_RX7800XT_PHOTON_KV` | *(none — canonical only)* | OFF | `rx7800xt_env_guard.hpp`, `photon_r_kv_cleanroom.hpp` |
| `STRATA_RX7800XT_ADAPTIVE_SPEC` | `STRATA_MINICPM5_DSPARK`, `STRATA_GEMMA4_MTP_OPT`, `STRATA_ADAPTIVE_DRAFT_WIDTH` *(plus `STRATA_PHASE_AWARE_SAMPLING`)* | OFF | `rx7800xt_env_guard.hpp`, `adaptive_spec_controller.hpp` |

---

## 4. Cleanroom PHOTON-R (arXiv:2512.20687) Hierarchical KV Compression

Inspired by PHOTON (Ichikawa et al., arXiv:2512.20687), `photon_r_kv_cleanroom.hpp` and `rx7800xt_kv_tiered_pager.hpp` implement an independent, cleanroom C++17 hierarchical KV compression and paging pipeline without external dependencies or patent-encumbered code:

### 4.1. Dual-Slot Min-Entropy Split (`DualSlotMinEntropySplit`)
- **Chunking:** Groups $C_b = 32$ leaf KV tokens (each with unit mass $m_i = 1.0$ and position `phase_center`).
- **Principal Variance Axis:** Computes the mass-weighted mean key $\mu_k$ and marginal variances, then runs deterministic power iteration (`power_iters = 48`) on the centered key covariance to find the dominant variance axis $v$.
- **Exact $O(N \cdot D)$ Partition:** Projects keys onto $v$, sorts deterministically, and finds the binary split maximizing between-cluster variance $\frac{m_1 m_2}{M} \|\mu_1 - \mu_2\|_2^2$ (minimizing within-cluster SSE / partition entropy).
- **Mass & Phase Conservation:** Produces two complementary slots $(k_1, v_1, m_1)$ and $(k_2, v_2, m_2)$ satisfying $m_1 + m_2 = \sum_i m_i = C_b$ and exact mass-weighted `phase_center`.

### 4.2. Semigroup Parent Compaction (`SemigroupParentCompactor`)
- **Associative Commutative Semigroup:** `semigroup_combine(a, b)` merges slot keys, values, and phase centers by mass-weighted averaging with $m_{\text{out}} = m_a + m_b$.
- **Hierarchical Compression:** Compacts $G \in \{16, 32\}$ child slot-pairs ($G \cdot C_b$ tokens) into 2 parent slots ($\sim 256\times$ compression for $G=16, C_b=32$; $\sim 512\times$ for $G=32, C_b=32$).
- **Exact Residual Edge-Case Handling (`recompose_with_residual`):**
  1. `EmptyZero` ($k_p = 0$): Returns existing parent slots unchanged.
  2. `PartialInterior` ($1 \le k_p \le G - 2$): Appends residual child slots alongside parent slots.
  3. `BoundaryMinusOne` ($k_p = G - 1$): Appends the $(G-1)$-th residual without premature parent promotion.
  4. `FullGroupCompact` ($k_p = G$): Promotes the full $G$-group into 2 parent slots (`promoted_to_parent = true`), optionally merging into the existing parent pair.
  - All 4 cases preserve exact total token mass and exact mass-weighted `phase_center`.

### 4.3. Post-RoPE Convex Zero-Breaker (`PostRoPeConvexZeroBreaker`)
- Enforces that every compressed slot key $k_{\text{slot}}$ remains strictly inside the raw key convex-hull bounding box and L2 norm ball:
  - $\min_i k_{\text{raw},i}[d] \le k_{\text{slot}}[d] \le \max_i k_{\text{raw},i}[d] \quad \forall d$
  - $\|k_{\text{slot}}\|_2 \le \max_i \|k_{\text{raw},i}\|_2$
- Any out-of-bounds centroid is clamped coordinate-wise and radially rescaled, guaranteeing `violations_after == 0` so compressed parent slots never induce attention breaker spikes.

### 4.4. Separable RoPE DC Correction (`OnlineDcTracker` & `SeparableRopeDcCorrector`)
- `OnlineDcTracker` tracks causal Welford running mean and variance across tokens.
- `SeparableRopeDcCorrector` supports **Standard RoPE**, **YaRN** (`yarn_scale`, `yarn_mscale`), and **Partial-RoPE** (`rope_dim < head_dim`, e.g., Qwen4 & Gemma4 `64/256`).
- `correct_separable()` corrects the rotary subspace $[0, \text{rope\_dim})$ and non-rotary (NoPE) subspace $[\text{rope\_dim}, \text{head\_dim})$ independently, achieving $\Delta_{\text{DC}} = 0$ on both subspaces.

### 4.5. 3-Tier Paged KV Manager & Distributed Quota Water-Filling (`rx7800xt_kv_tiered_pager.hpp`)
- **Three Tiers:**
  - `Tier0_VramProtected`: Sink + recent window (`F16` / `Q8_0`), pinned and never evicted.
  - `Tier1_VramCompressed`: VRAM-resident compressed pages (`OctavePolar3_0`, `OctavePolar3_5`, `HierarchicalSemigroup`, `K8V4`, `Q8_0`).
  - `Tier2_HostPinned`: Host DDR5 pinned pages (0-SSD swap).
- **Model Constraints (`ModelKvConstraintPolicy`):**
  - `MiniCPM5_33L`: Allows `OctavePolar3_0` / `OctavePolar3_5` / `HierarchicalSemigroup`.
  - `Qwen4_10L_QSA`: Allows `Q8_0` / `K8V4` / `OctavePolar3_5`.
  - `Gemma4_Swa` / `Gemma4_Global_D512`: **Strictly rejects `Q4_0` and `K8V4`** (`sanitize_precision()` falls back to `Q8_0` or `F16`).
- **`DistributedQuotaWaterFiller`:** Allocates VRAM promotion budgets across layers via per-layer floor + salience-proportional water-filling, selects Tier 2 pages with Greedy NMS spatial suppression ($\sigma = 4.0$ pages), coalesces contiguous pages into `DmaPromotionRun` H2D transfers, and evicts lowest-salience Tier 1 pages when capacity is exceeded.

---

## 5. Strict 0-SSD & Fixed-Baseline KLD Invariants

### 5.1. Platform Memory Caps & 0-SSD Policy
| Invariant | Bare-Metal Linux (`ROCm 10.2.0`) | Windows 11 (`WDDM / ROCm 10.2`) |
|---|---|---|
| **VRAM Safe Cap** | `15872 MiB` (`15.50 GiB`) | `14848 MiB` (`14.50 GiB`, `768 MiB` WDDM reserve) |
| **Host DDR5 RAM Cap** | `28160 MiB` (`27.50 GiB`) | `26112 MiB` (`25.50 GiB`) |
| **Swap / Pagefile Usage** | **`SwapUsed == 0 MiB`** (0-SSD) | **`SwapUsed == 0 MiB`** (0-SSD) |
| **HIP Graph Policy** | Allowed when validated | **`STRATA_HIP_GRAPH=0` required** |
| **Forbidden Env Vars** | `GPU_MAX_HW_QUEUES`, `HSA_OVERRIDE_GFX_VERSION` | `GPU_MAX_HW_QUEUES`, `HSA_OVERRIDE_GFX_VERSION` |
| **WDDM Anti-Sawtooth** | N/A | `WddmDxgiReclaimTracker` + hysteresis watermark |

### 5.2. Fixed-Baseline KLD & Speculative Invariants
- **Default-OFF Zero-Delta:** With all `STRATA_RX7800XT_*` flags unset or `"0"`, `Delta-KLD = 0.0` (bit-identical to baseline).
- **Fixed-Baseline KLD Tiers (`moe_hotset_and_trustkl.hpp`):**
  - **Gold Auto-Accept:** $\Delta\text{KLD} \le 0.001$
  - **Silver Acceptable:** $\Delta\text{KLD} \le 0.005$
  - **Hard Reject:** $\Delta\text{KLD} > 0.005 \implies$ automatic backoff to `alpha_reuse = 0.0` ($\Delta\text{KLD} = 0.0$).
  - Every measurement compares against the **fixed baseline** (never rebasing Wave $N$ onto Wave $N-1$).
- **Forbidden Quantizations:** `IQ2` is strictly forbidden across all models; `Q4_0` and `K8V4` KV caches are strictly forbidden on Gemma 4.
- **Lossless Speculative Decoding (`adaptive_spec_controller.hpp`):**
  - Short-output guard disables drafting (`draft_n = 0`) when `max_new_tokens <= 16`.
  - `PhaseAwareTempController` clamps accepted tokens at `<think>` / `<|channel>thought` boundaries (`think_temp = 0.9`, `answer_temp = 0.6`).
  - `verify_speculative_lossless()` enforces exact greedy match or Leviathan/Chen residual rejection sampling ($\Delta\text{KLD} = 0.0$).
