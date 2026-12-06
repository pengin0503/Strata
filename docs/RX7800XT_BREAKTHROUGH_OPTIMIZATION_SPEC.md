# RX 7800 XT (`gfx1101`) Breakthrough Optimization Spec — Beyond Incremental Micro-Tuning

**Created:** 2026-12-06  
**Target Branch:** `rx7800xt-opt` (`pengin0503/Strata`)  
**Status:** Design & Strategy Spec (No code implementation in this document — handoff blueprint for future tasks / `agy`)

---

## 1. Confirmed Policy & Operating Constraints (2026-12-06)

| Item | Confirmed Decision |
|---|---|
| **Target Hardware (Stock, No OC)** | AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs / 30 WGPs, 64 MiB MALL, 624 GB/s GDDR6, 16 GB VRAM / **Safe HIP Cap `14848 MiB`**) + Ryzen 7 9700X (8C/16T Zen 5 AVX-512, iGPU display) + 32 GB DDR5-5600 + Windows 11 + ROCm 10.2 |
| **Quality Gate (ΔKLD)** | **`ΔKLD ≤ 0.005` (Silver) permitted** vs Fixed Baseline (`K:\Strata\bench-results\opt_sweep_phase2\base_w9`). Never rebase Wave N onto Wave N-1. **IQ2 remains strictly forbidden.** |
| **Engine Scope** | **Dual-track (`strata.exe` GGUF + `strata-q4-lite.exe` `.strata`)** — keep optimizations portable/non-destructive across both until upcoming model releases settle the winner. |
| **Optimization Targets** | **Both Decode (tok/s) and Prefill (tok/s / TTFT)**. |
| **Hard Invariants** | `GPU_MAX_HW_QUEUES` **UNSET**, `STRATA_HIP_GRAPH=0` (Win11 ROCm 10), `0 B` extra SSD wear, all new switches **opt-in default OFF**, `ink_*` untouched, never re-test confirmed rejections in `docs/RX7800XT_MEASURED_LEDGER.md`. |

---

## 2. Bottleneck Profile Identified by `agy` (Step 17 Real-Hardware Evidence)

Source commits: `ce3c6826` (`PROGRESS.md`), `e2732200` (`docs/RX7800XT_MEASURED_LEDGER.md`)  
Local logs: `K:\Strata\bench-results\step17_combo_profile.log`, `K:\Strata\bench-results\step17_combo_profile\p16k_timing.log`  
Baseline config: `UD-IQ3_S`, `--mtp mtp-rt-q4 --spec 3 --kv int8`, `STRATA_WMMA_SPLITK_HINTS=1 STRATA_IQ3S_MT1=1`

### 2.1. 16K Prefill GPU Timeline (`4,060 ms` total, `3,999.2 tok/s`)

| Rank | Component | Time (ms) | Share | Diagnosis |
|---:|---|---:|---:|---|
| 1 | MoE `gemm gate/up` (+ fused down) | **1,000 ms** | **24.6%** | Already heavily tuned via `STRATA_PF_MOE_FUSED_DEQUANT` & `WMMA_SPLITK_HINTS` |
| 2 | **Hyper-Connection (total)** | **854 ms** | **21.0%** | **Largest untapped prefill bottleneck**: `hc write` (264 ms / 6.5%) + `hc read: down+silu` (257 ms / 6.3%) + `hc read: up` (228 ms / 5.6%) + `hc read: inject` (105 ms / 2.6%) — 4 separate passes with full global VRAM round-trips |
| 3 | **QSA (total)** | **837 ms** | **20.6%** | `attn` (494 ms / 12.2%) + `proj` (213 ms / 5.2%) + `select` (130 ms / 3.2%) |
| 4 | GDN (`gdn`) | **461 ms** | **11.4%** | Already chunked/XOR-swizzled (`STRATA_GDN_CHUNK=2`) |
| 5 | Other (norms, router, shared expert, lm_head, etc.) | ~882 ms | ~21.7% | Fragmented small kernels |
| 6 | `wait copy` (PCIe DMA stall) | **26 ms** | **0.6%** | **Fully hidden** — PCIe transfer is no longer a bottleneck |

### 2.2. 32K Decode Round Breakdown (`ja_r1`, `16.0 ms/round`)

| Rank | Component | Time (ms/round) | Share | Diagnosis |
|---:|---|---:|---:|---|
| 1 | **`wait for rings` (GPU 40-layer compute)** | **11.31 ms** | **70.7%** | Dominated by GDDR6 weight-read volume + hundreds of per-layer kernel launches under Win11 `STRATA_HIP_GRAPH=0` + intermediate VRAM traffic |
| 2 | **`mtp` (1-layer draft × 2)** | **3.13 ms** | **19.6%** | Heavy serial draft overhead (~1/5 of total round time) with capped accepted tokens per round |
| 3 | **`pool` (CPU MoE cold experts)** | **1.44 ms** | **9.0%** | Cold-expert misses on Zen 5 6-worker pool |
| 4 | Other (sync, sampling, host overhead) | ~0.12 ms | ~0.7% | Minor |

### 2.3. Why Incremental Micro-Tuning Hit a Ceiling

Single-token GDDR6 memory bandwidth efficiency and PCIe DMA overlap (`wait copy 0.6%`) are already near the physical ceiling of a stock RX 7800 XT (624 GB/s). Reordering instructions or tweaking individual flags yields only +1–7% and often regresses when stacked (confirmed by Step 17's 6-switch all-in combo dropping below `SPLITK + IQ3S_MT1`).

**To achieve +30% to 2x class gains without overclocking, we must break the single-token bandwidth wall structurally:**
1. **Increase accepted tokens per bandwidth sweep** (Speculative Decoding architecture shift)
2. **Reduce bytes read per token** (leveraging the `ΔKLD ≤ 0.005` budget)
3. **Eliminate kernel launch & global-memory round-trips** (Mega-Fusion / Persistent kernels)

---

## 3. Five Breakthrough Optimization Pillars

### Pillar 1 [Decode +30–70%]: Speculative Decoding Architecture Shift (DFlash2 + Ultra-Light MTP)
*Target bottleneck: `mtp` (3.13 ms / 19.6%) + effective bytes/token ceiling of `wait for rings` (70.7%)*

1. **DFlash2 Parallel Block Drafting (`--draft dflash2 --draft-tap block-input --spec 6`, `STRATA_DF2_ATTN_MODE=causal`)**
   - Code is already integrated & built in Step 15 (`e00b84e1`), but live A/B vs MTP `--spec 3` has not yet been run.
   - Generates a full draft block in parallel (instead of serial MTP steps) and frees **+700–1,350 MiB VRAM** vs MTP, which immediately converts into more VRAM-resident hot experts.
2. **MTP Overhead Compression (for models without a DFlash2 pack)**
   - **Indexed Draft Vocab (`--draft-vocab`, upstream #8282)**: Shrinks MTP LM head projection (`+4.2%–12.0%` on multilingual/code) — already ported for `q4-lite` (PR #13), candidate to mirror in `strata.exe`.
   - **Lossless Cumulative Survival Cutoff (`STRATA_MTP_CUM_P`, PR #15 G4)**: Dynamically trims low-yield verify rows (`ΔKLD = 0`) instead of always verifying fixed `--spec` width.

### Pillar 2 [Decode +20–35% | Uses `ΔKLD ≤ 0.005`]: Reducing Bytes Read per Token
*Target bottleneck: `wait for rings` (70.7%) + `pool` (9.0%)*

1. **Cold-Miss-Only Dynamic Top-K Pruning (`STRATA_COLD_DYNAMIC_TOPK=1`, PR #18 K1)**
   - Preserves **100% of VRAM-resident hot experts**; prunes up to 2 low-weight (`< 0.025`, floor 6 active) **CPU-offloaded tail cold experts** + renormalizes.
   - Simulation reference: cold misses `-39.55%`, `ΔKLD ≈ 0.000013` (well inside Gold `≤ 0.001`).
   - **Action note:** Step 6–12 rejected the monolithic `STRATA_PR18_PACK` bundle, NOT K1 in isolation. Isolate and wire K1 directly into the live MoE routing path and A/B test standalone.
2. **Hot-Untouched + Cold-Tail Mixed-Precision Expert Packing (`STRATA_MIXED_COLD_QUANT=1`, PR #18 K2)**
   - Keep Attention, Shared Expert, GDN, and top hot experts at full precision; pack lower-frequency routed experts tighter (`IQ3_M` / `IQ3_S`, **IQ2 strictly blocked**) within the `14848 MiB` cap.
   - Increases VRAM-resident expert count by **+21–27%** (hit rate `~86% → 92%+`) within `ΔKLD ≤ 0.0027` (Silver).
3. **Variable-Slot Knapsack Residency (`strata-q4-lite` & future `strata.exe` allocator)**
   - Step 14 proved `knapsack` (`hits/byte`) lost to `freq` at 32K/128K on `strata.exe` because `strata.exe` uses fixed-size VRAM slots, while winning `+3.5%` at 256K. Supporting true variable-size/heterogeneous slot packing unlocks the full `+14–40%` knapsack gain under VRAM pressure.

### Pillar 3 [Decode +15–30%]: Dismantling `wait for rings` (`11.31 ms` / 70.7%)
*Target bottleneck: WDDM launch overhead (`STRATA_HIP_GRAPH=0`) + intermediate VRAM traffic*

1. **Intra-Layer Mega-Fusion (Zero-KLD)**
   - Fuse adjacent memory-bound micro-kernels per layer (RMSNorm + RoPE + Q8_1 Activation Quantization, Residual Add + HC Mix) to eliminate intermediate global VRAM reads/writes and cut WDDM launch count without needing HIP Graphs.
2. **60-CU / 30-WGP Persistent Decode Layer Kernel (`STRATA_GFX11_PERSISTENT_LAYER=1`, PR #16 H3)**
   - Keeps active activations resident across sub-stages inside a single persistent grid dispatch on RX 7800 XT's 30 WGPs, targeting the ~2 ms/tok launch overhead across 40 layers.
3. **Zero-Sync GPU-Resident Argmax & Decode Ring (`STRATA_ZERO_SYNC_DECODE=1`, PR #16 H4) + Dual-Stream SPSC Mailbox (`STRATA_ZERO_COPY_MOE_MAILBOX=1`, PR #16 I2)**
   - Removes per-step host synchronization stalls and overlaps Shared-Expert GPU compute with Cold-Expert CPU execution via 64B cache-line-aligned lock-free SPSC mailboxes.

### Pillar 4 [Prefill +15–25% | Target `4,700–5,200 tok/s`]: Hyper-Connection & QSA Fusion
*Target bottleneck: Hyper-Connection (`854 ms` / 21.0%) + QSA (`837 ms` / 20.6%)*

1. **Prefill Hyper-Connection 4-in-1 RDNA3 Fusion (`engine/src/prefill/`)**
   - Currently executes 4 separate passes: `hc write` (264 ms) + `hc read: down+silu` (257 ms) + `hc read: up` (228 ms) + `hc read: inject` (105 ms) = **854 ms (21.0% of 16K prefill)**.
   - Design: Fuse `hc read` (`down+silu` → `up` → `inject`) and tile-fuse with `hc write` using RDNA3 Wave32 **16×16×16 FP16/BF16 WMMA + LDS** so intermediate HC stream states never spill back to GDDR6.
   - Cross-pollinate upstream `q4-lite` #8237 (`STRATA_Q4_HC_UPMIX=1`) into `strata.exe`'s `engine/src/prefill/` so both engines benefit.
   - Expected saving: **-350 to -500 ms** on 16K prefill (`4,060 ms → ~3,550–3,700 ms`, pushing 16K prefill from ~4,000 to **4,400–4,650+ tok/s** from HC alone).
2. **RDNA3 Native BF16 WMMA Flash Attention for QSA Prefill (`STRATA_RDNA3_BF16_FA=1`, PR #15 G1)**
   - Targets QSA `attn` (494 ms / 12.2%) using `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32` with WGP-safe LDS tiling (also eliminates FP16 overflow on long-context high-magnitude QK logits).

### Pillar 5 [Dual-Engine Strategy]: Keeping GGUF (`strata.exe`) & `.strata` (`strata-q4-lite.exe`) Aligned
Since new models/quants are actively releasing, do not lock into one binary prematurely:
- **Shared Wins (Apply to both):** Hyper-Connection WMMA/LDS fusion, Cold-Miss Dynamic Top-K (`ΔKLD ≤ 0.005`), DFlash2 / `--draft-vocab`, Win11 WDDM/Safe-Cap guards.
- **Immediate Decision Gate:** Run `D:\Models` head-to-head (`strata-q4-lite.exe` `.strata` Balanced vs `strata.exe` `UD-IQ3_S` & `UD-IQ4_XS`) to establish exact speed/quality baselines for both engines before deep engine-specific rewrites.

---

## 4. Target Performance Envelope (Stock RX 7800 XT 16GB)

| Workload | Current Best (`rx7800xt-opt` Step 17) | Breakthrough Target | Primary Drivers |
|---|---:|---:|---|
| **32K Decode (`ja`)** | 118.00 tok/s (peak 121.50) | **160 – 210+ tok/s** | DFlash2 + Cold Dynamic Top-K + Intra-Layer Fusion |
| **32K Decode (`code`)** | 143.47 tok/s (peak 144.99) | **200 – 250+ tok/s** | DFlash2 + Cold Dynamic Top-K + Intra-Layer Fusion |
| **16K Prefill (`--prefill 16384`)** | 4,152 tok/s (peak 4,163) | **4,700 – 5,200+ tok/s** | HC 4-in-1 WMMA/LDS Fusion + BF16 WMMA QSA FA |
| **96K / 192K Prefill** | 3,732 / 3,271 tok/s | **4,300+ / 3,800+ tok/s** | HC Fusion + BF16 WMMA QSA FA |
| **Quality (`ΔKLD` vs Fixed Base)** | `0.000000 – 0.000222` | **`≤ 0.005` (Silver cap)** | Fixed-Baseline KLD Gate enforced on every 1-var A/B |

---

## 5. Recommended Execution Order (For Future Task Sessions)

1. **Phase A — Baseline & Quick Structural Wins (Measurement Only, Zero Risk)**
   - Measure **DFlash2 vs MTP `--spec 3`** live on RX 7800 XT (already built in Step 15).
   - Build PR #13 `strata-q4-lite.exe` and benchmark `D:\Models` (`.strata` Balanced + `UD-IQ4_XS`) vs `UD-IQ3_S`.
2. **Phase B — Prefill Breakthrough (Highest ROI / Cleanest Scope)**
   - Implement opt-in **Prefill Hyper-Connection WMMA/LDS Fusion** (`STRATA_PF_HC_FUSE=1`) in `engine/src/prefill/` → 1-var A/B against `SPLITK + IQ3S_MT1`.
   - Wire **BF16 WMMA Flash Attention** (`STRATA_RDNA3_BF16_FA=1`) into QSA prefill → 1-var A/B.
3. **Phase C — Decode Breakthrough via `ΔKLD ≤ 0.005` Budget**
   - Wire **Cold-Miss-Only Dynamic Top-K** (`STRATA_COLD_DYNAMIC_TOPK=1`) standalone (not bundled with rejected PR #18 switches) → 1-var A/B + Fixed-Baseline KLD check.
   - Port/benchmark `--draft-vocab` & `STRATA_MTP_CUM_P` for MTP fallback paths.
4. **Phase D — Deep Decode Architecture Overhaul (`wait for rings`)**
   - Implement **Intra-Layer Mega-Fusion** (RMSNorm + RoPE + Q8_1 + Residual/HC) for `gfx1101` under `STRATA_HIP_GRAPH=0`.
   - Prototype **Persistent Decode Layer (H3)** + **Zero-Sync Argmax (H4)** + **SPSC Mailbox (I2)** one variable at a time with strict WDDM stability and KLD verification.
