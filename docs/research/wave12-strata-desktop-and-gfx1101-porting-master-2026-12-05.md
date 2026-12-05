# Wave 12 Master Engineering Blueprint: Strata Desktop App & Full `pengin0503/Strata` Porting Plan (Stock Clocks, Zero-SSD)

**Date:** 2026-12-05  
**Target Environment:** Windows 11, AMD Adrenalin 26.11.2, ROCm 10.2.0 (`HIP 7.17.0`, LLVM 24.0.0), **Stock-Clocked** RX 7800 XT (`gfx1101`, 60 CUs = 30 WGPs, Wave32, 64 KB LDS/CU, 16 GB GDDR6 / 624 GB/s, 64 MB Infinity Cache, WDDM 15,408 MiB, HIP pinned cap `14.50 GiB`) + **Stock-Clocked** Ryzen 7 9700X (8C/16T Zen 5 AVX-512, 2-CU iGPU display) + **Stock-Clocked** 32 GB DDR5-5600.  
**Adopted Primary Qwen4 Pack:** `Qwen4-35B-A3B-Balanced.strata` (22.64 GB, 4.85 bpw QAT) + `Qwen4-35B-A3B-PLE-Q4.gguf` (11.52 GB) + `output-head-ja-q8_0.gguf` (515.32 MiB).  
**Strict User Directives:**
- **NO Overclocking** (GPU / CPU / RAM all stock; pure software, kernel, quantization, and runtime optimization only).
- **PLaMo 3 Translate 2B is EXCLUSIVELY for `Qwen4-35B-A3B`** (100% bypassed for Gemma 4 and all other models).
- **Primary UI:** **Strata Desktop App** (everything integrated seamlessly inside `pengin0503/Strata`).
- **Invariants:** `ink_*` untouched, all new switches default OFF, Zero-SSD (`0 B`), `GPU_MAX_HW_QUEUES=1` (never `6`), `ΔKLD = 0` (exact) / `≤ 0.004` (non-exact, hard cap `0.006`).

---

## 1. Strata Desktop App & `server.py` Integration (`pengin0503/Strata`)

1. **Step 0 — Non-Engine Sync (`v0.2.24 → v0.2.27`)**: Sync `app/`, `terminal/serve/`, and `terminal/strata_control/` from [`Niko1221/Strata@f73230db`](https://github.com/Niko1221/Strata) while keeping `pengin0503/Strata`'s `gfx1101` `engine/` intact.
2. **Qwen4-Only PLaMo 3 Transparent Proxy (`terminal/serve/ja_translate_proxy.py`)**:
   - Strictly gated on `qwen4_kind.is_qwen4(cfg)` + opt-in toggle (`strata_ja_proxy: false` default); **physically bypassed for Gemma 4**.
   - Preserves fenced code blocks, inline code, URLs, paths, identifiers, `reasoning_content`, and `tool_calls` untouched via `[[Pk]]` sentinel bijection + SHA-256 history LRU cache (protects Strata KV prefix hits).
   - **9700X Stock Physical-Core Partitioning**: Core 0 (`0x0003`) = OS/HIP/Proxy, Cores 1–5 (`0x0554`, `--pool-workers 5`) = Strata `cpu_moe`, Cores 6–7 (`0x5000`, `-ngl 0 --no-mmap -t 2 --poll 0 --prio -1`) = PLaMo 3 Translate 2B `Q4_K_M` (~2.15 GiB RAM).
3. **Per-Request Titus `alesha-v3` Loop Toggling (`Chat.tsx` / `store.ts` / `index.mjs` / `server.py`)**:
   - Port [`aiordanescu/Strata` (`qwen4-titus-loop`)](https://github.com/aiordanescu/Strata/tree/qwen4-titus-loop) ([Issue #8066](https://github.com/Niko1221/Strata/issues/8066)) for [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (`ckpt_best_alesha_v3.safetensors`, 104.6 MB, +5.71 pp macro / +18.33 pp LCB v6 at `T=3`).
   - Fix `v0.2.27` `loop_direct_t1` precedence bug in `server.py` (guard `loop_direct_default(cfg)` with `cfg_direct_t1 is not False`) and relax `validate_loop_request` to `1 <= lp <= max_loaded_passes` so the Desktop App composer pill (`Loop: Off | 2x | 3x`) switches cleanly without restart.
4. **Qwen4 `Q8_0` JA Head (`tools/build_qwen4_ja_head_q8_0.py`)**:
   - Range-fetches only the 970.00 MiB BF16 `lm_head.weight` (`59192..1017177911`) from [`Qwen/Qwen4-35B-A3B` shard 32](https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/model-00032-of-00033.safetensors), quantizes directly to `Q8_0` (`515.32 MiB`), and zeroes the exact **28,428** rows (`21,601` non-JIS Hanzi + `6,807` Hangul + `20` CN function words; [mattyatea HF](https://huggingface.co/mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF)).

---

## 2. Native Gemma 4 (`26B-A4B` & `12B Unified`) Porting into `pengin0503/Strata`

- **Gemma 4 `26B-A4B-it` (`strata-poly` default-OFF slice from [`simplexai-labs/PolyStrata`](https://github.com/simplexai-labs/PolyStrata))**:
  - `option(STRATA_BUILD_POLY OFF)` + `option(STRATA_POLY_GEMMA4_ONLY ON)` in `engine/CMakeLists.txt`.
  - Recommended Quant: Unsloth QAT `UD-Q4_K_XL` (14.25 GB, 85.6% Top-1 vs 70.2% plain `Q4_0`, [Unsloth QAT Docs](https://unsloth.ai/docs/jp/moderu/gemma-4/qat)) + `mtp-gemma-4-26B-A4B-it-Q8_0.gguf` (462 MB, `--spec-draft-n-max 3`), `--kv-whole --kv int8 --ram-experts-mib -1`.
  - `gfx1101` `head_dim=512` & Compact `K=V`: `nthreads_KQ_q=8` + `__builtin_amdgcn_sdot4` + `cols_per_block=8` ([Issue #27796](https://github.com/ggml-org/llama.cpp/issues/27796)) + [vLLM RFC #68778](https://github.com/vllm-project/vllm/issues/68778) 640-value compact `K=V` row + `KC=64, TILE=32` prefill ([FLASH_HEAD512_DESIGN.md](https://github.com/Capicua25x/vllm-rocm-rdna4-legacy/blob/master/gemma-nvfp4/port-0191/cold-prefill-debug/FLASH_HEAD512_DESIGN.md)).
- **Gemma 4 `12B Unified` (48-layer Dense + 11-tensor `gemma4uv` / `gemma4ua` CPU Projector)**:
  - `Q6_K` + 128K FP8 `k_eq_v` KV + MTP = **11.41 GiB** VRAM (+3.09 GiB headroom); `mmproj-F16.gguf` (175 MB) on 9700X CPU avoids `#24251` GPU NaN bug.

---

## 3. `gfx1101` Engine Kernel & Compiler Hardening Backlog (All Default OFF)

- **P0**: Strata `0.1.74.1` AMD fixes (`#3692` WDDM guard, `#7884` HIP VMM keep-mapped, `#8045`/`#8069`), ROCm 10.2 pure-software flags (`--offload-arch=gfx1101 -mno-wavefrontsize64 -fno-math-errno`, NEVER `-ffast-math`), HIP 64 KB XOR-swizzled `gdn_chunk.cu` + `STRATA_GDN_PAIR_GROUPED`, `hipfire #987` + `#989` + `v0.4.8` decode-stream unification.
- **P1**: Bitwise-exact QSA/GDN decode fusions (`STRATA_QSA_IDX_PAIR`, `KV_PAIR`, `GATE_Q8`, `STRATA_RDNA_MIX`, `STRATA_SCORES_THREAD=1`), WDDM-safe CPU-GPU MoE overlap (`RustingStrata` + `hipfire D2` `join=host`), `hipfire #998` compact draft vocab (Qwen4 49K JA / Gemma 4 2048-centroid).
- **P2**: PolyStrata PR [#432](https://github.com/simplexai-labs/PolyStrata/pull/432) `gfx1101` 32-row hipBLASLt table + `STRATA_PF_I8MMA` + Shifter `SQ4`/`SHI2` ([arXiv:2611.33080](https://arxiv.org/abs/2611.33080)).
