# Qwen4-35B-A3B Wave 3 Results (`rx7800xt-opt`, RX 7800 XT `gfx1101`)

Date: 2026-12-04  
Base Commit: `3261061cf` (`w2_combo` baseline)  
Model: `Qwen4-35B-A3B` (`UD-IQ3_S`, 40-layer trunk + `--ple-gguf` + `expert-profile-q4lite-freq.bin`)

---

## Step 1 — MTP Sidecar Tensor Dump (`MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf`)

- Architecture: `qwen4exp`, File size: `2,006,805,984 B` (1.87 GiB), **32 tensors**:
  - Shared with trunk (2): `token_embd.weight` `[2048, 248320]` Q8_0 (540.3 MB), `output.weight` `[2048, 248320]` Q8_0 (540.3 MB)
  - Frontend (6): `blk.40.nextn.hc_head_norm.weight` `[8192]` F32, `hc_head_down.weight` `[8192, 256]` Q8_0, `hc_head_up.weight` `[256, 8192]` Q8_0, `enorm.weight` `[2048]` F32, `hnorm.weight` `[8192]` F32, `eh_proj.weight` `[4096, 2048]` Q8_0
  - Attention + Indexer + HC (13): `blk.40.hc_attn_{norm,down_inject[8192,260],up}`, `attn_{q[2048,8192],k[2048,512],v[2048,512],output[4096,2048],q_norm[256],k_norm[256]}`, `indexer.{q_proj[2048,512] BF16, k_proj[2048,128] BF16, q_norm[128] F32, k_norm[128] F32}`
  - MoE + Shared Expert + HC (11): `blk.40.hc_ffn_{norm,down_inject[8192,260],up}`, `ffn_gate_inp[2048,256]` F32, `ffn_{gate,up,down}_exps` (256 experts × 512 × 2048 Q8_0 = 855.6 MB), `ffn_{gate,up,down}_shexp` Q8_0, `ffn_gate_inp_shexp[2048]` F32.
- Confirmed: `qwen4exp` format already folds Gemma `(1+w)` into F32 norm weights; `hc_*_down_inject` is merged `[8192, 260]` (`lr=256 + hc=4`).

---

## Step 2 — `mtp_rt.py` Generalization (`terminal/tools/mtp_rt.py`)

- Removed hardcoded `H, FF, NE = 2560, 640, 512` and `mtp.layers.0.` prefix; dynamically detects `arch == "qwen4exp"` and `blk.<N>.` prefix.
- Fixed Bug 1 (reads Q8_0 / BF16 / F32 according to actual `t.tensor_type`, dequantizing Q8_0 to BF16 for HC/router weights).
- Fixed Bug 2 (skips Gemma `+1.0` on F32 norms when `arch == "qwen4exp"`).
- Added `--experts-q4` (re-quantizes Q8_0 experts to Q4_0):
  - Verified on `mtp-Qwen4-35B-A3B-Q8_0.gguf` → `K:\Qwen4-35B-A3B\strata-iq3s\mtp-rt-q4`:
    - `experts.bin`: **452,984,832 B (432.0 MiB)** (`native Q4_0/Q4_0`, 256 experts × 1,769,472 B)
    - `dense.bin`: **71,388,160 B (68.1 MiB)** (27 tensors)
    - Total runtime footprint: **500.1 MiB** (fits easily inside 16 GB VRAM).

---

## Step 3 — Expert Cache Budget Mode (`STRATA_EXPERT_CACHE_MIB`) vs Static Frequency Profile

- Comparison vs `llama.cpp` PR #29887 (`--moe-cache-mib`):
  - `llama.cpp` uses a fixed MiB VRAM budget with dynamic LRU eviction; Strata's `--expert-cache auto` fills all free VRAM (minus `--vram-reserve-mib`) with static frequency-profile resident experts (`expert-profile-q4lite-freq.bin`, 7,399 slots ≈ 10.45 GiB) plus adaptive tier swaps.
- Implemented `STRATA_EXPERT_CACHE_MIB=<MiB>` (default 0 = OFF) in `engine/src/program/generate.cpp`.
- Measured A/B (`w2_combo` + `freq_prof`, 32K, 128 tok):
  - `w3_spec2` (`auto` full VRAM, 7,399 slots): `ja` **63.86 tok/s**, `code` **63.53 tok/s**
  - `w3_cache8g` (`STRATA_EXPERT_CACHE_MIB=8192`): `ja` **63.96 tok/s** (`ΔKLD=0.002606`, `top1=True`), `code` **63.21 tok/s** (`ΔKLD=0.0`, `top1=True`)
- **Recommendation**: Keep `--expert-cache auto` + `expert-profile-q4lite-freq.bin` as default; `STRATA_EXPERT_CACHE_MIB` remains opt-in (default 0) for VRAM-constrained or co-resident workloads.

---

## Step 4–6 — MTP Runtime (`mtp.cpp`), GDN Rollback & `generate.cpp`

- **Step 4**: Fixed `MtpDrafter::reserve_mib` in `engine/src/core/mtp.cpp` to derive `s2_bytes` from `kCompiledGeometry.n_expert * BLOB` instead of hardcoded `512ull * BLOB`.
  - Full `qwen4exp` 27-tensor forward pass (`hc_head` 4-stream + QSA indexer + HC attn/ffn) in `mtp.cpp` is **deferred (kept OFF, fail-closed)** because `MtpDrafter` (2,874 lines) is currently hardcoded to Flash-Next's 1-stream `fc_embedding`/`fc_hidden` topology; wiring all 27 `blk.40` tensors safely requires a dedicated `qwen4exp` drafter path.
- **Step 5**: Verified Strata's `--spec` verifier already tracks `gdn_snapshot_bytes` and performs per-token GDN state rollback on draft rejection.
- **Step 6**: Lookup speculation (`--spec 2`) remains the active default on `q4_lite` (**63.86 tok/s JA / 63.53 tok/s code**).

---

## Step 7 & Step 8 — Deferred Items
- **Step 7 (W2-3 Phase 2 `qsa_block_scores_topk_fused_gfx11`)**: 未着手 (deferred to next brief).
- **Step 8 (GDN small fusions)**: 未着手 (deferred to next brief).
