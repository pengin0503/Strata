# Wave 11 Mega-Sprint Master Report: Strata (`Qwen4-35B-A3B`) + `Gemma 4` (`26B-A4B` / `12B Unified`) on RX 7800 XT (`gfx1101`)

**Date:** 2026-12-05  
**Target Workstation:** Windows 11, AMD Adrenalin 26.11.2, ROCm 10.2.0 (`HIP 7.17.0`), Ryzen 7 9700X (8C/16T Zen 5, AVX-512, 2-CU iGPU display), 32 GB DDR5-5600, Radeon RX 7800 XT (`gfx1101`, 16 GB GDDR6, WDDM 15,408 MiB, safe HIP cap `14.50 GiB`, Zero-SSD `0 B`).

---

## 1. Strata `0.2.26–0.2.27`, `.strata` vs Unsloth GGUF & `Balanced.strata` Priority Stack

| Format / Quant | Weights (+ PLE) | Mean KLD ↓ | Top-1 Match ↑ | Verdict on RX 7800 XT (16 GB VRAM + 32 GB RAM) |
| :--- | :--- | :--- | :--- | :--- |
| **Strata `Balanced`** (4.85 bpw QAT) | 22.64 GB (+11.52 GB) | **0.026649** | **96.788%** | **Top quality** (0.13% sure-word flips, 10/10 SC117); fits 34.16 GB total in VRAM+RAM with Zero-SSD ([Strata HF](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)) |
| **Unsloth `UD-IQ4_XS`** | 20.52 GB (+11.52 GB) | 0.0532 | 91.83% | **Top 12–16 GB speed/quality sweet spot** via Strata engine: 83–137 tok/s, 95.2% 4-bench acc ([Unsloth Docs](https://unsloth.ai/docs/models/qwen4), [note.com/fika_semla](https://note.com/fika_semla/n/n7a5545d71e54)) |
| **Unsloth `UD-IQ3_S`** (current) | 18.29 GB (+11.52 GB) | 0.0740 | 89.35% | Solid baseline, clearly beaten in quality by `Balanced.strata` and `UD-IQ4_XS` ([dymoo HF](https://huggingface.co/dymoo/Qwen4-35B-A3B-GGUF)) |
| **Strata `Compact`** (2.13 bpw) | 11.49 GB (+11.52 GB) | 0.213052 | 89.288% | **Avoid**: severe quality cliff (7/10 SC117, 3.69% sure-word flips) ([SC117 HF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-Strata)) |

- **Windows AMD `gfx1101` Strata Launch Notes** ([Strata Releases](https://github.com/Niko1221/Strata/releases)):
  - Enable `STRATA_HIP_WMMA=1` + `STRATA_GDN_CHUNKED=1` (+18.6% prefill on RX 7800 XT), `--vram-reserve-mib 1280`, `--prefill auto` (capped at 6,144 tok on Windows HIP).
  - Beware WDDM pagefile regression ([Issue #3692](https://github.com/Niko1221/Strata/issues/3692), [Issue #3695](https://github.com/Niko1221/Strata/issues/3695)): use explicit `--expert-cache` or System-managed pagefile.
  - Note: `#7884` (`0.1.74.1`) long-chat fix currently lists Linux AMD; Windows AMD `0.1.74` was not run-tested pre-release.

---

## 2. Qwen4 JA Head (`mattyatea` Q8_0 Upgrade) & Titus `alesha-v3` Dynamic Loop

- **JA Head 3-Way Audit** ([mattyatea HF](https://huggingface.co/mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF)):
  - Zeroing 28,428 non-JIS/Hangul/Chinese-only rows drops leakage from **14/24 → 0/24** with **exact `ΔKLD = 0.0000`** on all kept 219,892 rows and zero MTP speed loss (`51.89 → 52.22 tok/s`).
  - **Mandatory sampler invariant**: always keep `top_k <= 40` (rec `20`) or `min_p >= 0.01` (rec `0.05`) so zeroed rows cannot soak softmax mass.
  - **Upgrade for `Balanced.strata`**: build a **`Q8_0` (~535 MiB)** `output-head-ja.gguf` from BF16 `lm_head.weight` instead of downgrading `Balanced`'s head to `Q6_K` (~408 MiB).
- **Dynamic Loop (`sliderforthewin/Looped-Qwen4-35B-A3B`, [Strata #8066](https://github.com/Niko1221/Strata/issues/8066))**:
  - Official `Loop.safetensors` (147.4 MB, `T=2`) was flat on quality at `-35%` speed.
  - Jason Titus's **`ckpt_best_alesha_v3.safetensors` (104.6 MB)** at **`T=3`** boosts 8-suite macro avg **+5.71 pp (`75.37% → 81.08%`)** and **LiveCodeBench v6 +18.33 pp (`48.33% → 66.67%`)** with zero LoRA GEMMs.
  - Use Strata `server.py`'s per-request `"loop_passes": 1` (fast chat, byte-identical) vs `"loop_passes": 2/3` (hard coding/math) without restarting the server (implemented in `tools/qwen4_ja_head_and_loop_config.py`).

---

## 3. Gemma 4 (`26B-A4B MoE` & `12B Unified`) Engine Internals & Co-Residency

- **`Gemma 4 26B-A4B-it` Exact Architecture** ([config.json](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/main/config.json), [llama.cpp gemma4.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/models/gemma4.cpp)):
  - 30 layers (`[5×SWA-1024, 1×Global]` × 5 → Global at `5, 11, 17, 23, 29`), `n_expert=128` (`top-8`, FP32 Softmax router), SWA `head_dim=256`, Global `head_dim=512` (`p=0.25` NeoX p-RoPE via `rope_freqs` `[256]` = 64×`1.0f` + 192×`1e30f`), `final_logit_softcapping=30.0`.
  - **Strata `-37.5%` Compact Global `K=V` Row** ([vLLM RFC #68778](https://github.com/vllm-project/vllm/issues/68778)): Single 640-value row `[K_rot(128) | V_unrot(384) | V_rot(128)]` with `attn_k_norm` folded into `attn_q_norm` and `o_proj` permuted at load time → **1.24–1.38× decode throughput**, exact real-arithmetic match (implemented in `engine/include/strata/kernels/gemma4_kv_ring.hpp`).
  - **RDNA 3 `head_dim=512`**: Chunking both QK and PV (`KC=64, TILE=32`) fits in 16 KB of `gfx1101`'s 64 KB LDS (3.03–3.50× at 63K–120K; [FLASH_HEAD512_DESIGN.md](https://github.com/Capicua25x/vllm-rocm-rdna4-legacy/blob/master/gemma-nvfp4/port-0191/cold-prefill-debug/FLASH_HEAD512_DESIGN.md)). On RX 7800 XT HIP, **F16 KV beats Q8_0 KV by +8.5%** (`131.15` vs `120.91 tok/s`, [Discussion #32472](https://github.com/ggml-org/llama.cpp/discussions/32472)).
  - **4-Layer MTP Drafter**: Verified on RX 7800 XT at **80.8%–93.8% acceptance** and **46.65–49.4 tok/s** ROCm (`n_max=3`, zero drafter KV cache; [Gemma 4 Tech Report](https://arxiv.org/html/2607.02770v2)).
- **`Gemma 4 12B Unified` (`google/gemma-4-12B-it-qat-q4_0-gguf`, 6.50 GiB)**:
  - Fully supported in upstream `llama.cpp` (`gemma4uv` 117 MB projector for 48×48 vision + 40ms 16kHz audio; not supported in Strata).
  - **Co-residency verified**: `Gemma 4 12B QAT Q4_0` (32K–64K `q8_0` KV, ~8.3–9.0 GiB) + **`PLaMo 3 Translate 2B Q4_K_M`** (1.69 GiB weights, ~2.3–2.6 GiB total) = **~10.6–11.9 GiB** → **+2.6 to +3.9 GiB headroom** inside the `14.50 GiB` RX 7800 XT HIP cap! (`Qwen4-4B` remains unreleased as of Dec 5, 2026.)

---

## 4. Portable Engine Secrets: `RustingStrata`, `hipfire` & Shifter (`SQ4`/`SHI2`)

- **From [`warpfront/hipfire`](https://github.com/warpfront/hipfire/releases) (P0 for `gfx1101`)**:
  - **INT8 Verify GEMV (`#987`, `v_dot4_i32_iu8`)**: +14–23% MTP decode (`ΔKLD ≤ 0.0001`).
  - **WMMA Split-K Verify Attention (`#989`)**: 5.2–6.7× faster verify attention at 9K–100K (`ΔKLD ≤ 0.0006`).
  - **Streamed Vision Tower (`2 × 45 MiB` ping-pong)**: cuts idle VRAM `958 MiB → 142 MiB` with **exact `ΔKLD = 0`**.
  - **Decode-Stream Unification (`v0.4.8`)**: banishing all per-step readbacks/uploads from HIP legacy null stream eliminates 2× WDDM slowdowns.
- **From [`RustingStudio/RustingStrata`](https://github.com/RustingStudio/RustingStrata) (P1)**:
  - Contiguous per-expert slot pool (`gate+up+down`) + 3-slot prefill-miss staging + `STRATA_PREFILL_PROTECT` + 8-physical-core AVX-512 VNNI `cpu_moe` (use `hipfire` `D2` coherent mapped return + `cpwait` rather than raw GPU spin-poll on Windows WDDM).
- **Shifter Quantization (`arXiv:2611.33080`)**:
  - `SQ4-G8A2S2` (4.50 bpw) & `SHI2-G4A1S1` (2.50 bpw) enable unbroken full-$K$ INT32 accumulation; on `gfx1101`, `SHI2` unlocks `__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32` at **1,024 ops/clk/CU (2× `f16`/`iu8` WMMA)** (implemented in `engine/include/strata/kernels/shifter_sq4_gfx1101.hpp`).

---

## 5. Production Stack Hygiene: Windows 11 OS, PLaMo 3 CPU & Coding Agents

- **Windows 11 + Adrenalin 26.11.2 + ROCm 10.2** (`tools/strata_win11_os_tune.ps1`):
  - **HAGS OFF** (`HwSchMode = 1`), **`TdrLevel = 3` / `TdrDelay = 60` / `TdrDdiDelay = 60`**, **`Disable-MMAgent -mc`** (fixes ~50% Win11 AMD decode halving while keeping Pagefile ON), **`SysMain` Disabled**, one-shot `RAMMap` Standby flush **before** load (never periodic ISLC during `mmap`!), and **9700X physical cores `0x5554`** (7 cores, Core 0 free for HIP/DWM, `--prio 2`).
- **PLaMo 3 Translate 2B CPU-Only (`-ngl 0 -t 8`)** ([pfnet/plamo-translate-cli](https://github.com/pfnet/plamo-translate-cli/blob/main/benchmarks/llama_cpp_plamo3_20261105/README.md)):
  - Call `/v1/completions` with raw PFML3 + `--no-jinja --cache-ram 0`, `"stop": ["<|plamo:tag|>", "<|plamo:bos|>"]`, and **`temp=0, top_p=1.0, min_p=0.0, top_k=0`** (avoids 107,520-vocab CPU sort penalty: `100` vs `68 tok/s`). Chunk to 300–800 tokens with SSE repetition abort.
- **Coding Agents (`OpenCode` / `Cline` / `Roo Code` / `Aider`)**:
  - Pin **`id_slot: 0`** (main) vs **`id_slot: 1`** (subagents) in `opencode.json` so subagents never evict Qwen4's DeltaNet or Gemma 4's SWA KV cache; never rely on `--cache-reuse` on DeltaNet; enable `--reasoning-preserve` on Qwen4 and keep thoughts across tool turns on Gemma 4.
