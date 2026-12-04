# Two-tier KV (kvq) Follow-up Results — RDNA3 Coexistence & Adoption Measurements

Date: 2026-12-04  
Branch: `ink-opt/all`  
Hardware: Windows 11, Ryzen 7 9700X, 32 GB DDR5, AMD Radeon RX 7800 XT (`gfx1101`, 16 GB VRAM)  
Model: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (`--kv fp8`, `STRATA_INK_RDNA3=1` default)

---

## 1. Task 1 — `STRATA_INK_RDNA3=1` Coexistence (PASSED)

### Root Cause of Refusal & Fixes
1. `kvq_enable()` and `kvq_fast_prefill` previously rejected any non-null `halo_`. On discrete RX 7800 XT (`mem_info_.is_uma == false`), `halo_` only enables SWA fused prefill, Q8_G32 dense trunk, and `splitkv8` — all orthogonal to global KV storage. Narrowing the refusal to `halo_ && mem_info_.is_uma` preserves UMA Strix Halo safety while enabling kvq on RX 7800 XT with zero change when `STRATA_INK_KVQ` is OFF.
2. Under `STRATA_INK_RDNA3=1`, BF16 `o_proj` weights are freed after Q8_G32 quantization (`Q8_G32 dense trunk quantized & BF16 freed`). Added a `halo_->q8_wo[il]` D2H + dequant path in `kvq2_load_wo()` so Stage 2 computes the V metric without keeping BF16 trunk weights in VRAM.
3. Fixed two latent Stage 2 bugs uncovered during first live two-tier execution:
   - `kvq2_reserve_prompt()` allocated `kvq2_tables_` with `kTableBytes` (single table) instead of `kTableStride` (K + V tables), causing `hipMemcpy: invalid argument` during chunk fit.
   - `forward_batch()` ran the prefill-only `kvq_prefix_rows_` continuity check during two-tier decode (`!kvq2_can_decode(kvq_s0)` added).

### 32K Coexistence Result (`STRATA_INK_RDNA3=1`, `--kv fp8`, `gen=32`)
- **OFF**: Global KV `515 MiB` | `prefill=1971.8 ppts (16.62s)` | `decode=53.3 tps`
- **STAGE 1**: Global KV `128 MiB` (+64.4 MiB scratch) | `prefill=1956.1 ppts (16.75s, -0.8%)` | `decode=53.0 tps (-0.6%)`
- **STAGE 2**: Global KV `128 MiB` + `128.4 MiB` code tier + `68.0 MiB` resident | `prefill=137.6 ppts (238.08s)` | `decode=2.6 tps`
- **STAGE 3**: same + `4.44 MiB` staging | `prefill=138.1 ppts (237.23s)` | `decode=2.4 tps` (`tokens=32, plans=96, staged=23.60 MiB, abandoned=96`)

---

## 2. Task 2 — Long-Context Measurements (128K & 153K) & Bottleneck Analysis

Wired `backend->hint_prompt_len(s, prompt_len)` into `cmd_bench()` (`engine/src/inkling2/ink_main.cpp`) so `--bench` drives `kvq_reserve_prompt` -> `kvq_finish_prefill` -> `kvq2_prepare_decode`.

### 128K & 153K (`STRATA_INK_RDNA3=1`, `--kv fp8`, `gen=32`)

| Context | Config | Global KV pre-sized | Prefill (ppts) | Prefill (s) | Decode (tps) | Delta vs OFF |
|---:|---|---:|---:|---:|---:|---|
| 128K | `OFF` | 2057 MiB | 782.7 | 167.46 | 21.1 | — |
| 128K | `STAGE 1` | 128 MiB + 257.1 MiB scr | **1227.4** | **106.78** | 10.6 | **Prefill +56.8%**, Decode -49.8% (full-context hydration) |
| 153K | `OFF` | 2459 MiB | 621.6 | 252.05 | 15.5 | — |
| 153K | `STAGE 1` | 128 MiB + 307.3 MiB scr | **1100.5** | **142.36** | 9.8 | **Prefill +77.0%**, Decode -36.8% (full-context hydration) |

### Why Stage 2–4 128K/153K, KLD, and Needle Recall Were Not Run Yet
- At 32K (3 fitted chunks), Stage 2 chunk fitting took **~221 s** (~74 s/chunk, vs 16.6 s for the entire 32K prefill) due to host-side 128×128 eigensolver + serial 1-block `k_kvq_pack`, and two-tier decode ran at **2.6 tps** (Stage 3: **2.4 tps** with 96/192 plans abandoned at the 25 ms join timeout) vs **53.3 tps** baseline.
- At 128K (15 chunks) / 153K (18 chunks), current Stage 2–4 fit latency projects to ~18–22 minutes per run and decode stays far below the ≥ 50 tps adoption gate. Therefore, KLD (Stage 0/2/3/4) and 128K/153K needle recall are deferred until fit and two-tier decode performance are within an order of magnitude of the adoption gate.

---

## 3. Adoption Recommendation

**RECOMMENDATION: KEEP OFF (default remains OFF).**

- **Adoption band status**:
  - Marginal KLD (≤ 0.006 adoptable / 0.006–0.010 pen decides / > 0.010 OFF): **NOT EVALUATED** (blocked by Stage 2/3 performance).
  - Short-context (32K) decode regression ≤ 5%: **PASS for Stage 1 (-0.6%)**, **FAIL for Stage 2 (-95.1%) and Stage 3 (-95.5%)**.
  - 153K decode ≥ 50 tps: **FAIL** (Stage 1: 9.8 tps; Stage 2/3: ~2.4–2.6 tps at 32K).
- **Positive validation**: Stage 1 conclusively proves the VRAM-starvation hypothesis for prefill — capping Global KV pre-sizing to 128 pages/visit accelerates 128K prefill by **+56.8%** (`782.7 -> 1227.4 ppts`) and 153K prefill by **+77.0%** (`621.6 -> 1100.5 ppts`) while keeping 32K prefill/decode within 1% of the RDNA3 fast path.
- **Next engineering steps before re-evaluating adoption**:
  1. Optimize `kvq2_fit_due_chunks` (parallelize `k_kvq_pack` across rows/chunks and move/parallelize the 128×128 eigensolver to cut ~74 s/chunk down to < 0.1 s/chunk).
  2. Profile and optimize the Stage 2/3 two-tier decode kernels (`k_kvq_candidates`, `k_kvq_coarse`, `k_kvq_precise`, and uncaptured launch overhead) to bring 32K/128K/153K decode from ~2.6 tps to ≥ 50 tps.
  3. Re-run Stage 0/2/3/4 marginal KLD and 128K/153K needle recall once performance gates are reachable.
