# kvq PC A/B Results — Two-Tier KV Cache (Stages 0–4)

Hardware: Ryzen 7 9700X, 32 GB DDR5, AMD Radeon RX 7800 XT (`gfx1101`, 16 GB VRAM, PCIe 4.0 x16), Windows 11.
Model: `K:\Strata\models\models\inkling-2-mini\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`
Branch: `ink-opt/all` (tip `89d343b9d` + WMMA host-guard fix).
Default gate: **OFF** (`STRATA_INK_KVQ` unset).

---

## 1. Build & Compile Gate (HIP, gfx1101)

First PC compile of Stages 1–4 (`build-inkling-9700x-gfx1101`, target `strata-inkling`):
- **13 compile errors fixed minimally** (commit `89d343b9d`):
  1. `engine/src/inkling2/hip/ink_hip_kvq_ops.hip.h`: `k_kvq_candidates` was missing `const uint8_t* __restrict__ tables` in its parameter list.
  2. `engine/src/inkling2/hip/ink_hip_backend.hip.cpp`: `static_cast<const T*>(buf.dev_ptr)` changed to `reinterpret_cast<const T*>(buf.dev_ptr)` (`GpuBuffer::dev_ptr` is `uint8_t*`).
  3. `engine/src/inkling2/hip/ink_hip_backend.hip.cpp`: `kvq4_rollback_slot` looped `g = 0..kKvq2Visits-1` for `kvq2_hydrate_range(g, slot, ...)`.
- **1 runtime-activation bug fixed**:
  4. `engine/src/inkling2/hip/ink_hip_backend.hip.cpp`: `kvq2_enable()` had `#if !INK_HAS_WMMA return disable("this target has no f16 WMMA");`, which always triggered on the host compilation pass of `hipcc` (`INK_HAS_WMMA == 0` on host). Removed the compile-time host guard; the runtime `mem_info_.gen` check already guards RDNA2/Unknown.
- **2 Stage 3 partial-patch bugs fixed before landing** (commit `4c150e48d`):
  5. `kvq3_plan_and_stage`: fixed H2D staging upload to copy per-head at offset `kh * kCandidateCap * kRowBytes` for `plan.count[kh] * kRowBytes` bytes.
  6. `kvq3_release`: freed `kvq3_trash_`, `kvq3_trash_pos_`, and destroyed `kvq3_src_ev_`.

---

## 2. Measured Benchmarks (32K `--kv fp8`, `gen=32`)

### (a) Default RX 7800 XT (`STRATA_INK_RDNA3=1`, `halo_` active)
- `kv=fp16`, gate OFF: `prefill=1163.8 ppts (28.16s) | decode=51.6 tps agg (0.62s)` | Global KV: `1026 MiB`
- `kv=fp8`, gate OFF: `prefill=1940.0 ppts (16.89s) | decode=53.4 tps agg (0.60s)` | Global KV: `515 MiB`
- **Important finding**: On RX 7800 XT, `halo_` (`STRATA_INK_RDNA3=1`) is active by default, and Stage 1's `kvq_enable()` refuses `halo_` (`[ink-kvq] Stage 1 requested but not used: R9700 / Strix Halo opt-in path; staying on the exact fp8 path`). Disabling `halo_` via `STRATA_INK_RDNA3=0` drops baseline decode from `53.4 tps` to `42.9 tps` (-19.7%) and prefill from `1940.0 ppts` to `1235.4 ppts` (-36.3%).

### (b) With `STRATA_INK_RDNA3=0` (kvq active, `--kv fp8 --prompt-len 32768 --gen 32`)

| Config | Global KV pre-sized | Expert arena | Prefill (ppts) | Prefill (s) | Decode (tps) | Notes |
|---|---:|---:|---:|---:|---:|---|
| `OFF_NORDNA3` | 515 MiB (513 pg/v) | 10.69 GiB | 1235.4 | 26.52 | 42.9 | Baseline (no RDNA3/halo) |
| `STAGE1` | 128 MiB (128 pg/v) + 64.4 MiB scratch | 10.62 GiB | 1230.4 | 26.63 | 41.9 | **-0.4% prefill**, -2.3% decode |
| `STAGE2` | 128 MiB + 64.4 MiB + 68.0 MiB res | 10.26 GiB | 1228.8 | 26.67 | 41.7 | Stage 2 ON |
| `STAGE3_ASYNC` | 128 MiB + 64.4 MiB + 68.0 MiB + 4.44 MiB | 10.26 GiB | 1232.3 | 26.59 | 41.9 | Stage 3 ON (`tokens=0` in `--bench`, see §3) |
| `STAGE3_FORCE_MISS` | same | 10.26 GiB | 1234.4 | 26.55 | 42.1 | Stage 3 ON |
| `STAGE3_SEGMENT` | same | 10.26 GiB | 1230.4 | 26.63 | 42.0 | Degraded to `uncaptured` with 1 log line as designed |
| `STAGE4` | same | 10.26 GiB | 1229.3 | 26.66 | 42.1 | Stage 4 ON (`batches=0` in `--bench`) |

---

## 3. Open Items / Findings for Next Session

1. **`--bench` does not set `kvq_prompt_hint_`**: In `strata-inkling.exe --bench`, `kvq_hint == 0`, so `kvq_finish_prefill()` / `kvq2_prepare_decode()` is not triggered during `--bench` (hence `Stage 3 prefetch traffic: tokens=0 plans=0`). Two-tier decode and Stage 3 lookahead / Stage 4 verify require a `--serve` session (or wiring `set_prompt_len_hint` into `--bench`).
2. **`STRATA_INK_RDNA3=1` incompatibility**: Because RX 7800 XT enables `halo_` by default and Stage 1 refuses `halo_`, running kvq today forfeits the RDNA3 fast path (`1940 -> 1235 ppts`, `53.4 -> 42.9 tps`). Before adoption, `kvq_enable()` would need to coexist with `STRATA_INK_RDNA3=1` (non-UMA RX 7800 XT).
3. **Not yet measured**: Stage 0 offline KLD capture (`--dump-ref` / `--kld-eval`), 128K/153K/256K `--serve` decode & needle recall, and speculative acceptance rate under `--serve`.

---

## 4. Adoption Recommendation

**KEEP OFF (default remains OFF).**
Stages 1–4 compile cleanly on `gfx1101`, activate cleanly under `STRATA_INK_RDNA3=0`, and reduce global KV pre-sizing from 515 MiB to 128 MiB at 32K with only -0.4% prefill delta. However, adoption is blocked until:
1. `kvq` coexists with `STRATA_INK_RDNA3=1` on RX 7800 XT (otherwise short-context decode regresses > 5% vs default), and
2. `--serve` (or `--bench` with prompt-length hint) exercises `kvq2_prepare_decode` to measure Stage 0/2/3/4 KLD, 128K/153K decode tok/s, and needle recall.

---

## 5. Follow-up Session (2026-12-04) — RDNA3=1 Coexistence + `--bench` Hint + 32K/128K/153K Measurements

### Fixes landed
1. **RDNA3=1 coexistence** (`engine/src/inkling2/hip/ink_hip_backend.hip.cpp`): narrowed `halo_` refusal in `kvq_enable()` and `kvq_fast_prefill` to `halo_ && mem_info_.is_uma` (UMA Strix Halo only), allowing discrete RX 7800 XT (`STRATA_INK_RDNA3=1`) to run kvq with Q8 dense trunk + SWA fused prefill intact.
2. **Q8_G32 `o_proj` V-metric support** (`kvq2_load_wo`): added D2H + Q8_G32 dequant fallback from `halo_->q8_wo[il]` when BF16 `o_proj` was freed by `STRATA_INK_RDNA3_FREE_BF16_TRUNK`.
3. **Stage 2 table buffer size bug** (`kvq2_reserve_prompt`): fixed `kvq2_tables_` allocation from `kTableBytes` to `kTableStride` (K + V tables).
4. **Two-tier decode prefix guard** (`forward_batch`): exempted `kvq2_can_decode(kvq_s0)` from the prefill-only `kvq_prefix_rows_` continuity check.
5. **`--bench` prompt-length hint** (`engine/src/inkling2/ink_main.cpp`): added `backend->hint_prompt_len(s, prompt_len)` in `cmd_bench()` so `--bench` drives `kvq_reserve_prompt` -> `kvq_finish_prefill` -> `kvq2_prepare_decode`.

### Raw Measurements (`STRATA_INK_RDNA3=1`, `--kv fp8`, `gen=32`, RX 7800 XT)

| Context | Config | Global KV pre-sized | Expert arena | Prefill (ppts) | Prefill (s) | Decode (tps) | Decode (s) | Notes |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 32K (32,768) | `OFF` | 515 MiB | 11.24 GiB | 1971.8 | 16.62 | 53.3 | 0.60 | Baseline |
| 32K (32,768) | `STAGE 1` | 128 MiB + 64.4 MiB scr | 11.16 GiB | 1956.1 | 16.75 | 53.0 | 0.60 | **-0.8% prefill, -0.6% decode** |
| 32K (32,768) | `STAGE 2` | 128 MiB + 128.4 MiB code + 68 MiB res | 10.81 GiB | 137.6 | 238.08 | 2.6 | 12.52 | 3 chunks fitted (~221s fit); two-tier decode 2.6 tps |
| 32K (32,768) | `STAGE 3` | same + 4.44 MiB stage | 10.81 GiB | 138.1 | 237.23 | 2.4 | 13.40 | `tokens=32 plans=96 staged=23.60 MiB (773 KB/tok) abandoned=96` |
| 128K (131,072) | `OFF` | 2057 MiB | 11.24 GiB | 782.7 | 167.46 | 21.1 | 1.52 | Baseline |
| 128K (131,072) | `STAGE 1` | 128 MiB + 257.1 MiB scr | 10.98 GiB | **1227.4** | **106.78** | 10.6 | 3.02 | **+56.8% prefill speedup**; decode hydrates full 128K |
| 153K (156,672) | `OFF` | 2459 MiB | 11.24 GiB | 621.6 | 252.05 | 15.5 | 2.07 | Baseline |
| 153K (156,672) | `STAGE 1` | 128 MiB + 307.3 MiB scr | 10.93 GiB | **1100.5** | **142.36** | 9.8 | 3.28 | **+77.0% prefill speedup**; decode hydrates full 153K |

See `docs/research/kvq-followup-results.md` for full analysis and adoption recommendation.
