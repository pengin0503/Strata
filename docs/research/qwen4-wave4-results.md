# Qwen4-35B-A3B Wave 4 Results (`rx7800xt-opt`, RX 7800 XT `gfx1101`)

Date: 2026-12-04  
Base Commit: `ccd2bc2aa`  
Model: `Qwen4-35B-A3B` (`UD-IQ3_S`, 40-layer trunk + `--ple-gguf` + `expert-profile-q4lite-freq.bin`)  
MTP Pack: `K:\Qwen4-35B-A3B\strata-iq3s\mtp-rt-q4` (`experts.bin` 432.0 MiB Q4_0 + `dense.bin` 64.6 MiB, 26 canonical tensors; **544 MiB VRAM** including drafter KV state)

---

## Step 1–3 — `qwen4exp` MTP Drafter Integration & Verification

### Key Finding
Auditing `engine/src/core/mtp.cpp` revealed that `MtpDrafter` already implements the exact 4-stream `hyper_connection_mixer` (`hc_head`), `attn_hyper_connection`, `mlp_hyper_connection`, `QsaState`, and `native_experts_` Q4_0 forward pass! All 26 dense tensors of `qwen4exp` map 1-to-1 to `MtpDrafter`'s canonical tensor names once `terminal/tools/mtp_rt.py`:
1. Maps `blk.40.*` → canonical `MtpDrafter` names (`hyper_connection_mixer.*`, `attn_hyper_connection.*`, `mlp_hyper_connection.*`, `self_attn.*`, `mlp.*`).
2. Splits `nextn.eh_proj.weight` (`[4096, 2048]` Q8_0) along input columns into `fc_embedding.weight` (`[2048, 2048]`) + `fc_hidden.weight` (`[2048, 2048]`).
3. Splits `hc_{attn,ffn}_down_inject.weight` (`[8192, 260]`) into `input_mix_weight_down` (`[256, 8192]` BF16) + `block_inject_weight` (`[4, 8192]` BF16).
4. Converts `mlp.gate.weight` and `mlp.shared_expert_gate.weight` from F32 to BF16, and preserves `qwen4exp` folded `(1+w)` norms without adding `+1.0`.

Zero changes to Flash-Next (`ink_*` or existing `mtp.cpp` forward path) were needed!

### Checkpoint Results (`w2_combo` + `freq_prof`, 32K context, 128 tokens)

| Arm | Config | `ja` Decode (tok/s) | `code` Decode (tok/s) | Expert Slots | MTP VRAM | ΔKLD vs Lookup (`ja` / `code`) | Top-1 Same | Greedy-32 vs Lookup (`ja` / `code`) | Acceptance (probe) | Verdict |
|---|---|---:|---:|---:|---:|---:|:---:|:---:|:---:|---|
| **`w4_lookup`** | `--spec 2` (baseline) | 64.21 | 62.77 | 7,399 | 0 MiB | 0.000000 / 0.000000 | 2/2 | 32/32 / 32/32 | — | Baseline |
| **`w4_mtp_d1`** | `--mtp mtp-rt-q4 --spec 2` | **97.47** (probe 105.79, **+51.8%–+65.7%**) | **105.19** (probe 105.59, **+67.6%**) | 7,008 | **544 MiB** | **0.000679 / 0.003422** | **2/2** | **32/32 / 32/32** | **84.1% JA / 91.0% code** (1.83–1.91 tok/round, 2.02 ms/round) | **ADOPT (Mainline)** |
| **`w4_mtp_d2`** | `--mtp mtp-rt-q4 --spec 3` | **97.96** (+52.6%) | **117.54** (**+87.3%**) | 7,007 | **544 MiB** | **0.001261 / 0.005560** | **2/2** | 15/32 / **32/32** | — | **PASS (Code Win)** |

### Comparison vs `llama.cpp` `b12973` Vulkan (`K:\Qwen4-35B-A3B\RESULTS.md`)
- **Japanese 32K decode**: **97.5–105.8 tok/s** vs `llama.cpp` 35.2 tok/s (MTP ON: 36.3 tok/s) → **2.7x–2.9x faster than `llama.cpp` MTP ON**!
- **Code 32K decode**: **105.2 tok/s (`d=1`) / 117.5 tok/s (`d=2`)** vs `llama.cpp` 36.1 tok/s (MTP ON: 40.8 tok/s) → **2.6x–2.9x faster than `llama.cpp` MTP ON**!
- **GDN Rollback**: `w4_mtp_d1` matches `w4_lookup` **32/32** on both `ja` and `code` with `ΔKLD ≤ 0.003422` and zero collapse.

---

## Step 4 & Step 5 — Deferred Items
- **Step 4 (W2-3 Phase 2 `qsa_block_scores_topk_fused_gfx11`)**: 未着手 (deferred to dedicated long-context brief).
- **Step 5 (GDN small fusions)**: 未着手 (deferred).
