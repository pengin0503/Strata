# SUMMARY.md — Qwen4-35B-A3B Phase 0 + Wave 1 (T9 / T10 / 5-4) on `rx7800xt-opt`

## Status
**TASK_DONE** (Phase 0, Wave 1 Step 2 [T10], Wave 1 Step 3 [5-4], and T9 tooling/trace generation completed; T9 runtime profile loading hit `strata generate: prefill: copy stream` and remains OFF per fail-closed policy).

## Phase 0 — Baseline KLD & 1-Variable A/B (`docs/research/qwen4-phase0-results.md`)
- **Baseline KLD vs `llama.cpp` `b12973` Vulkan** (`STRATA_DUMP_FIRST_LOGITS` vs `top_logprobs` top-64):
  - `ja`: KLD = **0.000614**, top-1 match **True** (95779), greedy-32 **25/32**, decode **58.97 tok/s**.
  - `code`: KLD = **0.015768**, top-1 match **True** (8160), greedy-32 **31/32**, decode **57.47 tok/s**.
- **Key 1-Variable A/B Findings** (ΔKLD judged via `terminal/tools/par/kl_logits.py` vs `base`, all 4/4 top-1 match):
  - `STRATA_WMMA_GEMM=1`: **3.0x–3.1x prefill** (4K **678.62 → 2,043.75 tok/s**, 16K **709.74 → 2,225.93 tok/s**); `STRATA_PF_GEMM=1` alone is a no-op (`ΔKLD=0.000000`) and does **not** intercept `WMMA_GEMM`.
  - `STRATA_GDN_CHUNKED=1` (on top of `STRATA_WMMA_GEMM=1`): **+4.6% 4K (2,138.33 tok/s)**, **+4.2% 16K (2,319.12 tok/s)**, `ΔKLD ≤ 0.000036` → **ADOPT**.
  - `STRATA_VERIFY_DEVICE_HITS=1`: **+6.2% JA (62.61 tok/s)**, **+2.1% code (58.67 tok/s)**, **+4.0% 4K (146.01 tok/s)**, **+7.5% 16K (117.94 tok/s)**, `ΔKLD ≤ 0.004132` → **ADOPT**.
  - `STRATA_ATTN_PRE75=1`: neutral prefill, -5% 4K decode → **SKIP**.
  - **hipBLASLt `gfx1101`**: Generated `terminal/tools/hip/gfx1101-hipblaslt-100500.txt` via `tune_hipblaslt.exe` (out-of-table `q4_lite` shapes safely fall back).

## Wave 1 Implementations & Verification
1. **T9 (`terminal/tools/make_profile.py`, `terminal/tools/make_profile_mix.py`)**:
   - Added `--n-layer` (default `48`) propagated to all profile/trace functions; existing tests `test_make_profile.py` (7/7) and `test_make_profile_mix.py` (2/2) pass.
   - Collected 45 balanced `--dump-routing` traces (15 JA / 15 code / 15 EN × 256 tokens) and built `K:\Qwen4-35B-A3B\strata-iq3s\expert-profile-q4lite-freq.bin` (10,240 pairs, 10,160 from traces).
   - **Runtime issue (fail-closed, kept OFF)**: Loading `expert-profile-q4lite-freq.bin` in `strata.exe` failed twice with `strata generate: prefill: copy stream` (even at `--vram-reserve-mib 1024`), whereas `expert-profile.bin` succeeded.
2. **T10 (`engine/src/prefill/prefill.cpp`)**:
   - Added 3 opt-in (default OFF) switches: `STRATA_PLE_COPY_STREAM_GENERIC=1`, `STRATA_PLE_PREISSUE=1`, `STRATA_PLE_WARM_CHUNK`.
   - All 3 pass the ΔKLD gate (`ΔKLD ≤ 0.000098`, `top1_same = True`). On warm Windows page cache with `STRATA_WMMA_GEMM=1`: `STRATA_PLE_COPY_STREAM_GENERIC=1` gives **+0.7% at 16K (2,237.56 → 2,252.27 tok/s)**; `STRATA_PLE_PREISSUE=1` is neutral (-0.1%); `STRATA_PLE_WARM_CHUNK=512` is slower on warm cache (1,802.54 / 2,159.73 tok/s) due to extra chunk launch overhead.
3. **5-4 (`terminal/tools/qwen4_split_gguf.py`, `terminal/tools/test_qwen4_split_gguf.py`)**:
   - Converted tensor writing to 64 MiB chunk streaming (`add_tensor_info` + `_stream_write_gguf`, RAM peak < 512 MiB) and added `--mtp-out <path>` (default OFF) to extract `blk.<trunk>.*` simultaneously.
   - `test_streaming_sha256_and_mtp_out` verifies SHA-256 bit-identity and exact MTP extraction (PASSED).

## Deliverables
- `docs/research/qwen4-phase0-results.md`
- `terminal/tools/hip/gfx1101-hipblaslt-100500.txt`
- `implementation.patch`
- `PROGRESS.md`
- `SUMMARY.md`
