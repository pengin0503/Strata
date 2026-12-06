# RX 7800 XT (`gfx1101`) Paradigm-Shift Optimization Blueprint (Post-Step 17)

**Date:** 2026-12-06  
**Target Branch:** `rx7800xt-opt`  
**Status:** Design & Strategy Document (No code changes in this commit — handoff blueprint for next implementation / `agy` session)  
**Authoritative References:** `PROGRESS.md` (Step 17), `docs/RX7800XT_MEASURED_LEDGER.md` (commit `e2732200`), `docs/NEXT_ACTION.md`

---

## 1. Confirmed Policy & Scope (2026-12-06)

- **Quality Gate (Relaxed from ΔKLD = 0):** **Fixed-Baseline `ΔKLD ≤ 0.005`** (Silver ceiling) is acceptable.
  - Always measure against the **fixed baseline** (`K:\Strata\bench-results\opt_sweep_phase2\base_w9` or equivalent fixed reference per model) — **never rebase Wave N onto Wave N-1** to prevent cumulative drift.
  - IQ2 remains strictly forbidden; all new switches remain **opt-in (default OFF)** until real-hardware A/B passes.
- **Model / Format Agnosticism:** Better models/quants are still arriving, so optimizations must prioritize **architecture-level wins portable across GGUF (`strata.exe`), `.strata` (`strata-q4-lite.exe`), and upcoming quantizations**.
- **Optimization Targets:** **Both Decode (`tok/s`) and Prefill (`tok/s` / TTFT)**.
- **Hardware Invariants (Stock-Clocked, No OC):**
  - GPU: AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs / 30 WGPs, 64 MiB MALL, 624 GB/s GDDR6, **Safe HIP Cap `14848 MiB`**)
  - CPU: AMD Ryzen 7 9700X (8C/16T Zen 5 AVX-512, 6 workers, iGPU display)
  - RAM: 32 GB DDR5-5600 | OS: Windows 11 + ROCm 10.2
  - **`GPU_MAX_HW_QUEUES` UNSET**, **`STRATA_HIP_GRAPH=0`**, **0-SSD wear**, **`ink_*` untouched**.

---

## 2. Bottlenecks Identified by `agy` (Step 17 Measured Profile)

**Local PC Evidence Logs:**
- `K:\Strata\bench-results\step17_combo_profile.log`
- `K:\Strata\bench-results\step17_combo_profile\p16k_timing.log`
- Synced to GitHub in `PROGRESS.md` (`ce3c6826`), `docs/NEXT_ACTION.md` (`b432fd3e`), and `docs/RX7800XT_MEASURED_LEDGER.md` (`e2732200`).

### 2.1 16K Prefill GPU Timeline (`4,060 ms` total, `3,999.2 tok/s`)

| Rank | Component | Time (ms) | Share | Optimization Status |
|---:|---|---:|---:|---|
| 1 | **MoE `gemm gate/up` (+ fused down)** | 1,000 ms | **24.6%** | Partially tuned (`WMMA_SPLITK_HINTS`, `PF_KQ_OCC`); still #1 compute/BW consumer |
| 2 | **Hyper-Connection (HC) Total** | **854 ms** | **21.0%** | **Largest untapped prefill bottleneck** (4 separate passes below) |
| — | └ `hc write` | 264 ms | 6.5% | Unfused global memory round-trip |
| — | └ `hc read: down+silu` | 257 ms | 6.3% | Unfused global memory round-trip |
| — | └ `hc read: up` | 228 ms | 5.6% | Unfused global memory round-trip |
| — | └ `hc read: inject` | 105 ms | 2.6% | Unfused global memory round-trip |
| 3 | **QSA Total** (`attn` 494 + `proj` 213 + `select` 130) | 837 ms | **20.6%** | `attn` alone is 12.2% of total prefill |
| 4 | **GDN (`gdn`)** | 461 ms | **11.4%** | `STRATA_GDN_CHUNK=2` active; further WMMA/pipelining possible |
| 5 | `wait copy` (PCIe DMA stall) | 26 ms | **0.6%** | **Fully hidden** — no further PCIe overlap ROI here |

### 2.2 32K Decode Round Breakdown (`ja_r1`, `16.0 ms/round`)

| Rank | Component | Time (ms/round) | Share | Root Cause |
|---:|---|---:|---:|---|
| 1 | **`wait for rings` (GPU 40-layer compute)** | **11.31 ms** | **70.7%** | GDDR6 bandwidth per token + hundreds of WDDM kernel launches (`STRATA_HIP_GRAPH=0`) + intermediate VRAM round-trips |
| 2 | **`mtp` (1-layer draft × 2)** | **3.13 ms** | **19.6%** | Serial MTP drafting overhead + capped accepted tokens/round (`--spec 3`) |
| 3 | **`pool` (CPU MoE cold misses)** | **1.44 ms** | **9.0%** | Cold experts evicted from 14.50 GiB VRAM cap falling back to Zen 5 CPU |

---

## 3. Why Incremental Micro-Optimizations Hit a Wall

Through Waves 1–25 and Steps 6–17, single-token GDDR6 streaming efficiency and PCIe DMA overlap (`wait copy = 0.6%`) have been pushed close to the hardware roofline. Small kernel tweaks (instruction reordering, micro-flags) now yield only +1–7% individually and often regress when stacked (e.g., Step 17's 6-switch all-on combo dropped below `SPLITK + IQ3S_MT1`).

To **effectively break past the single-token physical bandwidth ceiling** without overclocking, we must change **how many tokens are produced per byte read**, **how many bytes are read at all (`ΔKLD ≤ 0.005`)**, and **how many global memory round-trips / WDDM kernel launches occur**.

---

## 4. Five Paradigm-Shift Optimization Pillars (Decode + Prefill)

### Pillar 1 [Decode: +30–60% Target] — Replace Serial MTP with Parallel Block Drafting (DFlash2 + `--draft-vocab`)
- **Bottleneck attacked:** `mtp` (`3.13 ms/round`, 19.6%) + effective bytes/token across the 40-layer verify pass (`11.31 ms/round`).
- **Mechanism:**
  - **DFlash2 (`--draft dflash2 --draft-tap block-input --spec 6`, causal attention):** Generates a full draft block in parallel rather than serially, raising accepted tokens per verify round (amortizing the 40-layer GDDR6 read across more output tokens).
  - **VRAM dividend:** Upstream reference shows **+700–1,350 MiB** more free VRAM than MTP, which directly converts into additional hot-expert VRAM residency (shrinking `pool` CPU misses too).
  - **Indexed Draft Head (`--draft-vocab`, upstream `#8282`):** Avoids full 248K vocabulary projection on draft steps (+4–12% on multilingual/code) — apply to both `q4-lite` and `strata.exe` paths.
  - **Lossless Cumulative Cutoff (`STRATA_MTP_CUM_P`, PR #15 Package G4):** Dynamically cuts low-yield verify rows when draft confidence drops.
- **Model portability:** High (applies to any Qwen4 / MoE model with a DFlash2 or MTP draft head).

### Pillar 2 [Decode: +15–30% Target] — `ΔKLD ≤ 0.005` Byte-Volume Reduction (Dynamic Top-K + Mixed Cold-Tail Quant)
- **Bottleneck attacked:** `wait for rings` (70.7%) + `pool` (9.0%). When 624 GB/s GDDR6 is saturated, **reading fewer bytes is the only way to go faster**.
- **Mechanism (unlocked by `ΔKLD ≤ 0.005` tolerance):**
  1. **Cold-Miss-Only Dynamic Top-K Pruning** (prototype exists in `engine/include/strata/core/cold_dynamic_topk.hpp`, PR #18 Package K1):
     - Preserve **100%** of VRAM-resident hot experts untouched.
     - Prune up to 2 CPU-offloaded tail cold experts whose routing weight is below threshold (e.g., `< 0.025`, floor 6 active experts) with weight renormalization.
     - Target impact: ~35–40% cold-miss reduction at `ΔKLD ≈ 0.00001–0.001`.
  2. **Confidence-Gated / Entropy-Gated Active-Expert Reduction (All-VRAM & Partial-VRAM):**
     - On high-confidence decode tokens (low router entropy / dominant top-4 mass), reduce active routed experts from `k=8` to `k=6` (or `k=7`) even for VRAM-resident experts — directly cutting GPU MoE GDDR6 reads by **12.5–25%** within the `ΔKLD ≤ 0.005` budget.
  3. **Hot-Untouched + Cold-Tail Mixed Quantization** (`mixed_cold_quant_planner.hpp`, PR #18 Package K2):
     - Keep attention, shared experts, GDN, and top hot experts at full quant precision; pack cold-tail experts tighter (never IQ2) to raise VRAM hit rate from ~86% to ~92%+.
- **Model portability:** Very high (pure routing / residency policy; works on any MoE model regardless of GGUF or `.strata`).

### Pillar 3 [Decode: +15–25% Target] — Eliminate `STRATA_HIP_GRAPH=0` Launch & VRAM Round-Trip Overhead
- **Bottleneck attacked:** `wait for rings` (`11.31 ms/round`, 70.7%).
- **Mechanism:**
  - Because Windows ROCm 10 requires `STRATA_HIP_GRAPH=0`, every 40-layer decode round pays hundreds of WDDM host-to-GPU launch latencies plus global memory write/read round-trips between small kernels.
  - **Stage A — Coarse-Grained LDS-Resident Fusions (Anti-Regression Guarded):**
    - Fuse `RMSNorm + Q8_1 Quantize + RoPE` and `Residual + HC Read/Write` so intermediate activations never touch GDDR6.
    - *Lesson from Step 11 (`EW_FUSE` -13.5% rejection):* Never fuse if it increases VGPR count into register spill or drops Wave32 occupancy. Only fuse when an entire global memory write+read pair is eliminated with `0` flat-scratch spills.
  - **Stage B — RDNA3 (`gfx1101`) 30-WGP Persistent Layer Megakernel + Zero-Sync Argmax:**
    - Wire the PR #16 Package H3/H4 contract (`gfx11_persistent_layer.hpp`, `zero_sync_decode.hpp`) into the real decode loop to collapse 40-layer dispatch overhead (~2 ms/tok launch tax) and eliminate host syncs on argmax.
- **Model portability:** High (layer-level HIP kernel architecture).

### Pillar 4 [Prefill: +15–25% Target] — Fuse Hyper-Connection 4-Stage Pipeline (`854 ms` = 21.0% of 16K Prefill)
- **Bottleneck attacked:** Prefill #2 bottleneck — `hc write` (264 ms) + `hc read: down+silu` (257 ms) + `hc read: up` (228 ms) + `hc read: inject` (105 ms) = **854 ms (21.0%)**.
- **Mechanism:**
  - Today, HC executes 4 separate kernel launches that repeatedly stream `[T, HC, N]` tensors out to GDDR6 and back.
  - **Fusion 1 (`hc_read_fused_wmma`):** Fuse `down + SiLU + up` into a single RDNA3 Wave32 WMMA + LDS kernel (extending upstream `q4-lite` `#8237` `STRATA_Q4_HC_UPMIX=1` concept to `engine/src/prefill/`), keeping the down-projected intermediate strictly in LDS/registers.
  - **Fusion 2 (`hc_write_inject_fused`):** Combine `hc write` and next-half `hc inject` / residual update in one pass to halve HC memory traffic.
  - **Expected Gain:** Cutting HC time by 50–65% saves **430–550 ms** on 16K prefill → pushes 16K prefill from **~4,000 tok/s toward 4,500–4,800+ tok/s**.
- **Model portability:** High for all Hyper-Connection / Qwen4-family architectures (both `strata.exe` and `strata-q4-lite.exe`).

### Pillar 5 [Prefill: +10–20% Target] — BF16 WMMA QSA Attention + INT8 Indexer + MoE Tile/Scale Fusion
- **Bottleneck attacked:** Prefill #1 (`MoE gemm`, 1,000 ms = 24.6%) and #3 (`QSA`, 837 ms = 20.6%: `attn` 494 + `proj` 213 + `select` 130).
- **Mechanism:**
  1. **Native RDNA3 BF16 WMMA Flash Attention for QSA `attn` (494 ms):**
     - Wire PR #15 Package G1 (`rdna3_bf16_wmma_fa.hpp`, `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`) into prefill QSA attention. Avoids FP16 overflow at long contexts while doubling tensor throughput over FP32 paths (`ΔKLD` well within `≤ 0.005`).
  2. **INT8 QSA Indexer for `select` (130 ms):**
     - Wire PR #14 Package C (`qsa_indexer_int8.hpp`) to compress `idx_pooled` memory traffic by ~4x (also cuts 128K–1M VRAM footprint).
  3. **MoE `gemm gate/up + down` (1,000 ms):**
     - Port upstream `#8236` (`STRATA_Q4_MOE_TC_MODE=20`, LDS shared-memory group scales) to `engine/src/prefill/moe_fused_iq.cu` and explore `ΔKLD ≤ 0.005` low-precision activation WMMA (BF16/INT8) to lift compute density on 60 CUs.
- **Combined Prefill Target (Pillar 4 + 5):** **16K prefill 4,000 → 5,000–5,500+ tok/s**, with proportional gains on 96K (128K ctx) and 192K (256K ctx).

---

## 5. Recommended Execution Order (For Next Implementation / `agy` Session)

1. **Phase 0 — Establish Format & Drafter Baseline (Before Heavy Kernel Work):**
   - Measure `D:\Models\Qwen4-Balanced-Abliterated\*.strata` on `strata-q4-lite.exe` (PR #13) and `D:\Models\Qwen4-SC117-UD-IQ4_XS` on `strata.exe`.
   - Measure **DFlash2 (`--draft dflash2 --draft-tap block-input --spec 6`) vs MTP `--spec 3`** (already built in Step 15).
2. **Phase 1 — Highest-ROI Immediate Breakthroughs (Both Decode & Prefill):**
   - **Prefill:** Implement Pillar 4 (Hyper-Connection `down+silu+up` + `write+inject` RDNA3 WMMA/LDS fusion).
   - **Decode:** Wire Pillar 2 (`STRATA_COLD_DYNAMIC_TOPK=1` + entropy-gated `k=8 -> 6` under `ΔKLD ≤ 0.005` gate) and Pillar 1 (`--draft-vocab` + DFlash2 tuning).
3. **Phase 2 — Architectural Roofline Breakers:**
   - **Decode:** Pillar 3 (`wait for rings` coarse LDS fusion + Persistent Layer Megakernel + Zero-Sync Argmax).
   - **Prefill:** Pillar 5 (BF16 WMMA QSA Flash Attention + INT8 Indexer + MoE shared-memory scale tiles).

### Mandatory Verification Gate for Every Pillar
- **Fixed-Baseline KLD:** `ΔKLD ≤ 0.005` (no Wave-to-Wave rebasing).
- **Zero-Spill Check:** Verify `0` AMDGPU flat-scratch spills via compiler/ISA report (`check_hip_gfx1101_spills.py`).
- **A/B Protocol:** 1 warmup + 3 interleaved runs median; `GPU_MAX_HW_QUEUES` UNSET; `STRATA_HIP_SAFE_CAP_MIB=14848`; log both wins and rejections to `docs/RX7800XT_MEASURED_LEDGER.md`.
