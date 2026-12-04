# PROGRESS.md — Qwen4-35B-A3B port + optimisation on rx7800xt-opt

Branch: `rx7800xt-opt` (unified with `origin/ink-opt/all` at `8e168a467`, remote `ink-opt/all` deleted).

## Branch Setup (completed)
- Fast-forwarded local `rx7800xt-opt` to `origin/rx7800xt-opt` (`0e4acf425`).
- Merged `origin/ink-opt/all` (`4fd9b9533`) cleanly into `rx7800xt-opt` (`8e168a467`).
- Pushed `rx7800xt-opt` to `origin` and deleted remote branch `origin/ink-opt/all`.

## Step 0 — Inkling optimisation harvest & Qwen4 transfer map (completed)
- Audited measured records in `docs/research/kvq-ab-results.md`, `docs/research/kvq-followup-results.md`, and git history.
- Wrote `docs/research/qwen4-transfer-map.md`.

## Step 1 — PR #7774 intake & HIP/gfx1101 build (completed)
- Cherry-picked all 9 commits from upstream PR #7774 (`89561aaaf..a785bd931`) onto `rx7800xt-opt` (`e72c484ce`).
- Zero Inkling files (`ink_*`) modified — Inkling bit-identity preserved.
- Added HIP fallback kernel (`hip_gemm_fallback_kernel<kBf16>`) in `engine/src/prefill/gemm.cu` for shapes where Windows/ROCm `rocBLAS` `cublasGemmEx` returns `hipErrorInvalidDeviceFunction` on `gfx1101` (caches failure once, zero impact on working paths).
- Built `build-q4lite-gfx1101/strata.exe` cleanly for HIP / `gfx1101`.

## Step 2 — GGUF split & pack creation (UD-IQ3_S, no requantisation) (completed)
- Split `UD-IQ3_S` into 40-block trunk view (`1021 tensors, 320 splits, blk.40 MTP excluded`) and packed `pack-trunk40` (`--compat-bf16`, `vocab 248320, pre qwen4`) + 40×256 `expert-profile.bin`.
- UD-Q4_K_M download was not needed.

## Step 3 — Verification gate vs llama.cpp b12973 (PASSED)
- Greedy 128-token generation on RX 7800 XT (`UD-IQ3_S`, 32K, `--kv int8`, `--spec 2`):
  - **ja**: `first_tok_match=True`, `greedy32=18/32` (tokens 1–18 exact match), **57.86 tok/s**, natural Japanese, zero collapse.
  - **code**: `first_tok_match=True`, `greedy32=31/32` exact match, **57.02 tok/s**, valid Python, zero collapse.

## Step 4 — First measurements (32K + 64K/128K/256K sweep) (completed)
- 32K (`p=4K`): prefill **2,045.26 tok/s**, decode **136.21 tok/s** (synth), RAM **23.88 GB / 31.19 GB** (vs `llama.cpp` 29.6–30.4 GB).
- 32K (`p=16K`): prefill **2,213.69 tok/s**, decode **111.17 tok/s** (synth), RAM **23.90 GB**.
- 64K / 128K / 256K (`--kv-resident 20480`, `p=4K`): prefill **2,033 / 2,007 / 1,975 tok/s**, decode **132.9 / 134.0 / 132.5 tok/s** (synth), RAM **24.57 / 25.03 / 26.36 GB**.
- Wrote `docs/research/qwen4-rx7800xt-results.md`, `SUMMARY.md`, and `implementation.patch`.


---

# Phase 0 + Wave 1 (T9 / T10 / 5-4) on `rx7800xt-opt`

## Phase 0 — Measurement Pack & 1-Variable A/B (completed)
- Rebuilt `build-q4lite-gfx1101/strata.exe` and `tune_hipblaslt.exe` from HEAD (`3c9e51f7a`).
- Established baseline KLD vs `llama.cpp` `b12973` Vulkan (`STRATA_DUMP_FIRST_LOGITS` vs `top_logprobs` top-64):
  - `ja`: KLD = `0.000614` (top-1 match True, greedy32 25/32, 58.97 tok/s)
  - `code`: KLD = `0.015768` (top-1 match True, greedy32 31/32, 57.47 tok/s)
- Completed 1-variable A/B sweeps (`STRATA_GDN_CHUNKED=1`, `STRATA_VERIFY_DEVICE_HITS=1`, `STRATA_WMMA_GEMM=1`, `STRATA_PF_GEMM=1`, `STRATA_PF_GEMM+STRATA_WMMA_GEMM`, `STRATA_ATTN_PRE75=1`, `wmma+gdn`, `hipblaslt_tbl`).
- Generated `terminal/tools/hip/gfx1101-hipblaslt-100500.txt` via `tune_hipblaslt.exe`.
- Wrote `docs/research/qwen4-phase0-results.md`.

## Wave 1 Step 1 — T9 hot-expert frequency profile (partially completed; runtime blocked)
- Fixed hardcoded `N_LAYER = 48` in `terminal/tools/make_profile.py` and `terminal/tools/make_profile_mix.py` by adding `--n-layer` (default `48`) propagated through `read_profile` / `read_trace` / `write_profile` / `rank_profile`.
- Verified `test_make_profile.py` (7/7) and `test_make_profile_mix.py` (2/2) pass.
- Collected 45 balanced `--dump-routing` traces (15 JA + 15 code + 15 EN, `--max-new 256`) and built `K:\Qwen4-35B-A3B\strata-iq3s\expert-profile-q4lite-freq.bin` (10,240 ranked pairs, 10,160 from traces).
- **Blocked**: Loading `expert-profile-q4lite-freq.bin` in `strata.exe` failed twice with `strata generate: prefill: copy stream` (even at `--vram-reserve-mib 1024`), whereas `expert-profile.bin` succeeded. Per brief rules, stopped retrying and kept T9 OFF.

## Wave 1 Step 2 — T10 PLE overlap switches (completed)
- Added 3 opt-in (default OFF) switches in `engine/src/prefill/prefill.cpp`: `STRATA_PLE_COPY_STREAM_GENERIC=1`, `STRATA_PLE_PREISSUE=1`, `STRATA_PLE_WARM_CHUNK`.
- Rebuilt `build-q4lite-gfx1101/strata.exe` cleanly and ran 1-variable A/B at 4K and 16K (with `STRATA_WMMA_GEMM=1`):
  - `t10_base`: 4K 2,064.50 / 16K 2,237.56 tok/s (`ΔKLD=0.0`, `top1_same=True`)
  - `STRATA_PLE_PREISSUE=1`: 4K 2,062.41 / 16K 2,236.16 tok/s (`ΔKLD=0.000065 / 0.000000`, `top1_same=True`)
  - `STRATA_PLE_COPY_STREAM_GENERIC=1`: 4K 2,063.79 / 16K 2,252.27 (+0.7%) tok/s (`ΔKLD=0.000065 / 0.000009`, `top1_same=True`)
  - `STRATA_PLE_WARM_CHUNK=512`: 4K 1,802.54 / 16K 2,159.73 tok/s (`ΔKLD=0.000055 / 0.000098`, `top1_same=True`)

## Wave 1 Step 3 — 5-4 streaming `qwen4_split_gguf.py` + `--mtp-out` (completed)
- Replaced in-memory `add_tensor` + `write_tensors_to_file` in `terminal/tools/qwen4_split_gguf.py` with `add_tensor_info` + 64 MiB chunk streaming copy (`_stream_write_gguf`), and added optional `--mtp-out <path>` (default OFF).
- Added `test_streaming_sha256_and_mtp_out` in `terminal/tools/test_qwen4_split_gguf.py` verifying SHA-256 bit-identity across chunk sizes and exact `blk.<trunk>.*` MTP extraction (PASSED).
- Generated `implementation.patch` and updated `SUMMARY.md`.
