# Round 32: Future-Proof Tier S / A / B Governance & Universal Core Architecture (2026-12-09)

> **Scope:** `pengin0503/Strata` (branch `docs/reorganize-rx7800xt-blueprint`, hardware target RX 7800 XT `gfx1101` + Ryzen 7 9700X Zen 5 + Win11 25H2 WDDM 3.2, `14.50 GiB` VRAM / `25.50 GiB` RAM, strict `0-SSD`, `Base_W9` Gold `KLD <= 0.001`).
> **Objective:** Shift engineering investment from Qwen4-35B-A3B-only micro-tuning to a **Universal `gfx1101` + Zen 5 + Win11 Core** with >=70–100% Day-0 portability to **Gemma 5** and **2027 frontier hybrid/MoE models**, while imposing an explicit stop-line on Qwen4-only hacks.

## 1. Tier Definitions & Investment Stop-Lines

| Tier | Portability to Gemma 5 / 2027 Models | Investment Policy | Hard Stop-Line / Merge Rule |
| :---: | :---: | :--- | :--- |
| **Tier S (Universal Core)** | **95–100%** | **Primary priority.** Build, generalize, and wire into `tools/verify_hip_prototypes.py` + CI. | Zero model-specific constants (no hardcoded `blk.40`, `248058`, `4-stream HC`, or `QSA blk-4` shapes). Must pass `0 P0` static audit, `<= 120` VGPRs / `0` spills, `ΔKLD = 0.0` (or `KLD <= 0.001` for lossy KV), and `0-SSD`. |
| **Tier A (Trait-Parameterized Core)** | **70–100%** | **Secondary priority.** Implement behind C++20/HIP architecture traits or config tables so new models plug in on Day 0. | Must isolate model geometry (`head_dim`, `state_dim`, `block_size`, `n_experts`) into trait structs/CLI profiles. No hardwired Qwen4 layer indices or hardcoded vocab IDs. |
| **Tier B (Qwen4-Specific Stop-Line)** | **<= 20%** | **Frozen / Maintenance-only.** Do **not** start new kernel rewrites or hand-tuned assembly. | **Hard Stop-Line:** No new Tier B `.cuh` prototypes accepted into `tools/patches/hip_prototypes/`. Existing Tier B items remain opt-in (`default OFF`) only if already passing `Base_W9` Gold KLD; otherwise retire/quarantine. |

---

## 2. Classification of All 9 Existing Round 31 HIP Prototypes

Audit of `tools/patches/hip_prototypes/` (verified against `tools/verify_hip_prototypes.py` `ROUND31_PROTOTYPES` and `docs/RX7800XT_WORLD_BEST_OPTIMIZATION_BLUEPRINT.md` §0–§4):

| # | Round 31 Prototype (`.cuh`) & Guard Macro | Assigned Tier | Portability Rationale | Round 32 Action & Stop-Line |
| :-: | :--- | :---: | :--- | :--- |
| 1 | `d256_wmma_fa_gfx1101.cuh`<br>`STRATA_RX7800XT_D256_WMMA_FA` | **Tier S** | Pure RDNA 3 Wave32 D256 d-partitioned WMMA FlashAttention (`llama.cpp#32201`); directly portable to Gemma 5 / 2027 `head_dim=256` models. | **Promote to Universal Core.** Parameterize `head_dim ∈ {128, 256}` in Round 32. |
| 2 | `grouped_wmma_prefill_gfx1101.cuh`<br>`STRATA_RX7800XT_GROUPED_WMMA_PREFILL` | **Tier S** | Generic RDNA 3 persistent grouped WMMA (`31.5 KiB` XOR-swizzled LDS, `GroupSize=8`, `T >= 64`); portable to any MoE/dense prefill. | **Promote to Universal Core.** Keep `24-VGPR` occupancy cliffs (`<= 120` VGPR) enforced. |
| 3 | `mall_dlc_moe_gfx1101.cuh`<br>`STRATA_RX7800XT_MALL_DLC_MOE` | **Tier S** | Hardware-level `gfx1101` cache policy (`buffer_load_b128 ... dlc`, `glc=0 slc=0 dlc=1`) for cold routed MoE weights; protects `64 MiB` MALL on any MoE model. | **Promote to Universal Core.** Enforce zero `slc=1` / `glc=1` via `audit_rdna3_roofline.py`. |
| 4 | `frspec48k_mtp_gfx1101.cuh`<br>`STRATA_RX7800XT_FRSPEC48K_MTP` | **Tier S** *(core)* / **Tier B** *(`index_share`)* | `49,152`-ID MALL-resident draft LM-head (`56.625 MiB < 64 MiB`) + `448 B` `CurveK`/Auto-SAM small-batch verify (`T=1..6`) are 95%+ portable to any MTP/speculative model. QSA-specific `index_share` binding is Qwen4-only. | **Split in Round 32:** Keep `FR-Spec 48K` + `CurveK` verify ABI in **Tier S**; isolate `index_share` behind a Tier B/A optional trait hook. |
| 5 | `gdn_specla_bole_gfx1101.cuh`<br>`STRATA_RX7800XT_GDN_SPECLA_BOLE` | **Tier A** | Compact factor-buffer (`<= 4 MiB`) zero-copy speculative state rollback + Wave32 DPP applies to GDN, Mamba-2, DeltaNet, GLA, and 2027 linear-attention hybrids. | **Generalize via Trait.** Abstract `(k, v, α, β)` rollback under `LinearStateRollbackTraits<T>` in Round 32. |
| 6 | `pooled_qsa_indexer_gfx1101.cuh`<br>`STRATA_RX7800XT_POOLED_QSA_INDEXER` | **Tier A** | `r=4` pooled block-sparse KV indexer (`64 B/tok/layer`, 3-stage `Quest+INT4` scan) generalizes to any block-sparse/NSA/Quest attention architecture. | **Generalize via Trait.** Decouple `r=4` stride and top-k budget into `SparseIndexerTraits`. |
| 7 | `hc_fusion_wave32_sample_gfx1101.cuh`<br>`STRATA_RX7800XT_HC_FUSION_SAMPLE` | **Tier S** *(Wave32 sample)* / **Tier B** *(4-stream HC)* | Wave32 DPP non-greedy sampling (`v_permlanex16_b32` + `row_xmask`) is 100% universal (**Tier S**). 78-site 4-stream Hyper-Connection fusion is Qwen4-specific (**Tier B**). | **Split & Freeze:** Extract `wave32_sample_gfx1101.cuh` to **Tier S**; **stop-line** on 4-stream HC micro-hacks (no further HC assembly; keep `STRATA_HC_Q8=0`). |
| 8 | `qsa_udot8_fa_gfx1101.cuh`<br>`STRATA_RX7800XT_QSA_UDOT8_FA` | **Tier B** *(QSA blk-4 layout)* / **Tier S** *(`udot8` primitive)* | `__builtin_amdgcn_udot8` (`v_dot8_u32_u4`) Wave32 dot primitive is hardware-universal, but 4-token QSA block-specific FA packing/looping is <=20% portable beyond Qwen4. | **Stop-Line on QSA-specific asm.** Extract reusable `udot8` micro-helper to Tier S; freeze QSA block-4 FA path as opt-in Tier B. |
| 9 | `octave_k3v4_gfx1101.cuh`<br>`STRATA_RX7800XT_OCTAVE_K3V4` | **Tier B (Retired)** | Blueprint §0.1 #6 & §0.2 already unified KV on `k8v4` (32K–96K) + RoPE-64 `Block-GTQ 3.5b` (256K–1M) and retired `Octave K3V4` due to K3 tail sensitivity. | **Quarantine / Do Not Wire.** Retain only as historical reference; do not promote to Phase 2 CMake. |

---

## 3. Round 32 Universal Core Deliverables (10-Lane Parallel Sprint)

| Lane | Tier | Deliverable Path | Opt-In Flag (Default OFF) |
| :---: | :---: | :--- | :--- |
| L1 | **Tier S** | `engine/src/kernels/hip/gfx1101_fused_dequant_gemv.cuh` | `STRATA_GFX1101_FUSED_GEMV=1` |
| L2 | **Tier S** | `engine/src/kernels/hip/gfx1101_universal_wmma_prefill.cuh` | `STRATA_GFX1101_UNIVERSAL_WMMA_PREFILL=1` |
| L3 | **Tier S** | `engine/src/kernels/hip/gfx1101_kv_k8v4_hadamard.cuh` | `STRATA_KV_ROT=1` / `STRATA_KV_K8V4_HIP=1` |
| L4 | **Tier S** | `engine/src/kernels/hip/gfx1101_spec_verify_smallbatch.cuh` | `STRATA_HIP_GFX1101_SPEC_VERIFY_SB=1` |
| L5 | **Tier S** | `engine/src/platform/win11_wddm_fixed_arena.hpp` | Static opt-in arena (`Win11WddmFixedArena`) |
| L6 | **Tier S** | `tools/universal_rx7800xt_packer.py` + `tools/test_universal_rx7800xt_packer.py` | CLI tool (stdlib only, 15/15 tests) |
| L7 | **Tier A** | `engine/src/ngram/zen5_avx512_table_lookup.hpp` | `STRATA_ZEN5_AVX512_TABLE=1` |
| L8 | **Tier A** | `engine/src/kernels/hip/gfx1101_hybrid_attn_traits.cuh` | `STRATA_GFX1101_HYBRID_TRAITS=1` |
| L9 | **Tier A** | `tools/day0_universal_eval_harness.py` + `tools/test_day0_universal_eval_harness.py` | CLI tool (stdlib only, 7/7 tests) |
| L10 | **Governance** | `docs/research/rx7800xt-round32-tier-sab-universal-core-2026-12-09.md` + `tools/verify_hip_prototypes.py` | `--include-hpp --enforce-tiers --forbid-new-tier-b` |

---

## 4. Verification Gates

1. **Static `gfx1101` & Tier Hygiene Gate (Hardware-Free CI):**
   `python3 tools/verify_hip_prototypes.py --dir tools/patches/hip_prototypes --include-hpp --check-syntax --enforce-tiers --forbid-new-tier-b --json`
2. **ROCm `gfx1101` ISA & Register Gate:** Build with `-DAMDGPU_TARGETS=gfx1101 -mno-wavefrontsize64 -Xclang -target-feature -Xclang -real-true16`; `vgpr_count <= 120`, `vgpr_spill_count == 0`.
3. **Day-0 Accuracy Gate:** `Mean KLD <= 0.001` (Gold) / `<= 0.005` (Silver); `ΔKLD = 0.0` for non-quantized Tier S kernels.
4. **Win11 WDDM `0-SSD` & Power Gate:** VRAM `<= 14.50 GiB`, RAM `<= 25.50 GiB`, `Pagefile/IO Read == 0`, `TDR 4101 == 0`, `31 JPY/kWh` cost telemetry verified.
