# Wave 8 Master Report: Qwen4 Family (27B / Flash / 4B / 9B) & Gemma 4/5 Future-Proofing on RX 7800 XT

- **Date**: 2026-12-05
- **Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, 16 GB GDDR6, 624 GB/s, 60 CUs, Wave32, 64 KB LDS, 64 MB Infinity Cache, WDDM 15,408 MiB / safe HIP cap `14.50 GiB` / `STRATA_PARTIAL_PIN_GIB=13.42`) + AMD Ryzen 7 9700X (Zen 5, AVX-512) + 32 GB DDR5-5600 (`~25.5 GiB` usable) on Windows 11 (ROCm 10.2.0 / HIP 7.17.0)
- **Strict Invariants**: Zero SSD I/O (`0 B`), `ink_*` untouched, opt-in default OFF (`STRATA_V8_MULTIMODEL=1`), `ΔKLD ≤ 0.006`, `GPU_MAX_HW_QUEUES` never `6` ([TheRock #9306](https://github.com/ROCm/TheRock/issues/9306))

---

## 1. Qwen4 Family Status & Verified Geometries (as of 2026-12-05)

Only **Qwen4-35B-A3B** (Dec 4, 2026, Apache 2.0, [Hugging Face](https://huggingface.co/Qwen/Qwen4-35B-A3B)) has public open weights so far. **Qwen4-27B** (merged in HF `transformers` Dec 3, 2026), **Qwen4-Flash** (Apsara Conference API tier), and **Qwen4-4B** (spotted in OpenVINO PR `#40118` with QSA) are unreleased; **no official Qwen4-9B** exists yet (do not confuse with community weight-surgery [`AGofficial/Qwen4-9b-Preview`](https://huggingface.co/AGofficial/Qwen4-9b-Preview)). All Qwen4 variants unify under GGUF key **`qwen4exp`** ([llama.cpp Discussion #33740](https://github.com/ggml-org/llama.cpp/discussions/33740), [Xolotl `docs/QWEN4.md`](https://github.com/Indras-Mirror/Xolotl/blob/main/docs/QWEN4.md)).

| Model | Type | Layers (GDN : Attn) | Hidden / FFN | Attn Heads (Q:KV) | PLE | Native Ctx |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B** (Released) | MoE 256E top-8+1 | 40 (30 : 10 QSA) | 2048 / 512 | 16:2 (d=256, 64 RoPE) | ~20.5B (L2) | 1M |
| **Qwen4-27B** (Code-merged) | Dense SwiGLU | 64* (48 : 16 QSA) | 5120 / 14336* | 24:4 (d=256, 64 RoPE) | Likely None | 262K–1M |
| **Qwen4-Flash / 3.8-Next** | MoE 512E top-10+1 | 48 (36 : 12 QSA) | 2560 / 640 | 24:2 (d=256, 64 RoPE) | 51.2B (L2) | 262K–1M |
| **Qwen4-4B** (3.5-4B proxy) | Dense + QSA | 32 (24 : 8) | 2560 / 9216 | 16:4 (d=256) | None | 262K |
| **Qwen4-9B** (3.5-9B proxy) | Dense | 32 (24 : 8) | 4096 / 12288 | 16:4 (d=256) | None | 262K |

---

## 2. Dense 27B (`Qwen4-27B`) Zero-SSD Budget & RDNA 3 Kernels

- **Fixed GDN State**: 48 GDN layers = **149.62 MiB (0.146 GiB)** constant at 8K–512K.
- **KV Cache (16 QSA layers, 4 KV heads, `head_dim=256`, 64 partial RoPE)**:
  - **128K**: `FP16` 8.00 GiB | `INT4 q4_0` 2.25 GiB | **`Octave k3v3_compact`** **1.53 GiB**
  - **256K**: `FP16` 16.00 GiB | `INT4 q4_0` 4.50 GiB | **`Octave k3v3_compact`** **3.06 GiB**
  - **512K**: `FP16` 32.00 GiB | `INT4 q4_0` 9.00 GiB | **`Octave k3v3_compact`** **6.12 GiB**
- **Best 100%-VRAM Sweet Spots (`≤ 14.50 GiB`)**:
  - **ISTA-DASLab GSQ-RCO `IQ3_S`** (10.96 GiB) + `Octave k3v3_compact` fits **225K all-VRAM** (~38–43 tok/s base).
  - **NariQ 3.0 bpw Trellis** ([arXiv:2611.26157](https://arxiv.org/html/2611.26157v1), 9.43 GiB) + `Octave k3v3` (3.38 GiB) fits **256K all-VRAM (`13.6 GiB`)**; **NariQ 2.5 bpw** (7.86 GiB) fits **256K (`11.7 GiB`)** and approaches 512K.
  - **512K Zero-SSD-I/O**: Keep 100% dense weights in VRAM (`IQ3_S` / `NariQ 3.0`) and place 6.12–9.00 GiB compressed KV in pinned DDR5 RAM (only 16/64 layers touch KV).
- **Mandatory `gfx1101` Kernel Guardrails**:
  - Use **Octave KV** ([ROCm Blog Dec 4, 2026](https://rocm.blogs.amd.com/software-tools-optimization/octave-kv/README.html), `+0.00086–+0.00150` nats ΔNLL at 380K, 4.6× decode & 11× MTP verify speedup over TurboQuant via `v_perm_b32` + Wave32 WMMA; relax `gfx1100`-only arch check to include `gfx1101`).
  - Use **Wave32 Split-K with LDS pad-2** (`+0.7%–+10.8%`, [strix-halo-llamacpp](https://github.com/Nathanw1014/strix-halo-llamacpp)) and **Query-Token + GQA-Head Folding** (`gqa_tok = Br / gqa_ratio`, `+26%` @ 100K KV, [SelfRef/llama.cpp-rdna](https://github.com/SelfRef/llama.cpp-rdna)).
  - **Avoid**: `GGML_HIP_ROCWMMA_FATTN=ON` (`-41%` regression, [#24437](https://github.com/ggml-org/llama.cpp/issues/24437)), `TILE` FA on quantized KV (triggers FP16 dequant OOM — enforce `VEC` inline dequant, [#21526](https://github.com/ggml-org/llama.cpp/discussions/21526)), and `cm1` MMQ during MTP verify (`-30%/-37%`).

---

## 3. Qwen4-Flash MoE, NGQ2 2-Bit PLE & Mira Small-VRAM

- **NGQ2 2-Bit CP/Trellis PLE** ([arXiv:2610.21810](https://arxiv.org/abs/2610.21810)): 2.10 bpp data-free row-granular trellis + bf16 norm gain cuts KL by 41–63% vs 2-bit RTN. Compresses **Qwen4-35B-A3B PLE** from 11.52 GB -> **~5.01 GiB** (unlocking `UD-Q4_K_M` Zero-SSD with ample RAM headroom) and **Flash-Next 51.2B PLE** from 102.4 GB -> **12.52 GiB** (enabling Zero-SSD with REAP-256 / Gyro-S).
- **Mira Small-VRAM (`HOT` + `STAGE` + CPU fallback)** ([arXiv:2609.38090](https://arxiv.org/abs/2609.38090)): Dedicate almost all VRAM expert slots to `HOT`, bound `STAGE` inside `13.42 GiB` pinned ring buffer, and fall back to Ryzen 7 9700X AVX-512 CPU execution rather than evicting `HOT` experts or stalling PCIe.

---

## 4. Qwen4-4B / 9B Co-Resident Sidecar & Collaborative Inference

- **FP8 vs `Q8_0` on `gfx1101`**: RDNA 3 lacks native FP8 WMMA -> **`Q8_0` strictly outperforms FP8** in speed and quality.
- **Standalone 100%-VRAM Speed**: `4B Q4_K_M` (2.51 GiB) hits **~145–160 tok/s** (**175–205 tok/s** with MTP `n=2`) and fits **512K `q8_0` KV** (`12.0 GiB` total); `9B Q4_K_M` (5.29 GiB) measured **~72 / 86 tok/s** on RX 7800 XT ([llama.cpp #26785](https://github.com/ggml-org/llama.cpp/discussions/26785)).
- **Optimal Co-Resident Workstation Stack (~12.0 GiB VRAM Total, 0 Swaps, 0 SSD I/O)**:
  - **Qwen4-35B-A3B** (`~9.0 GiB` VRAM: 3.0 GiB core + 3.0 GiB 128K KV + 2.0 GiB hot experts + 1.0 GiB scratch) + **Resident 4B `Q4_K_M`** (`3.04 GiB` VRAM w/ 32K `q8_0` KV) = **~12.0 GiB** (`2.5 GiB` headroom).
  - **RouterDC** ([arXiv:2409.19886](https://arxiv.org/abs/2409.19886)) / **RouteLLM** ([arXiv:2406.18665](https://arxiv.org/html/2406.18665v4)) dispatches trivial queries to 4B, standard/deep tasks to 35B-A3B.
  - **Speculative Thinking** ([arXiv:2504.12329](https://arxiv.org/abs/2504.12329), `+6.2–+7.8%` MATH500, `-15.7%` tokens) + **EASD** ([arXiv:2512.23765](https://arxiv.org/abs/2512.23765)): 4B drafts routine CoT, 35B-A3B intervenes only on `\n\n` reflective cues or high-entropy uncertain agreement.
  - **Deterministic ReFold** ([arXiv:2610.07863v1](https://arxiv.org/html/2610.07863v1), 0 VRAM, `-30%–58%` peak KV) + **Factored CoVe** ([arXiv:2309.11495](https://arxiv.org/abs/2309.11495), `+28%` FACTSCORE) / **PRM** ([Qwen2.5-Math-PRM-7B](https://arxiv.org/abs/2501.07301), [VersaPRM-8B](https://arxiv.org/abs/2502.06737)).

---

## 5. Multi-Model Strata Generalization & Gemma 4 / 5 Future-Proofing

- **Dense `n_expert == 0` in Strata** ([Issue #4843](https://github.com/Niko1221/Strata/issues/4843)): Reuse shared-expert slot for dense MLP, guard `place_experts()` against `n_expert == 0`, size split-K scratch as `max(n_expert + 1, ssm_v_heads)`.
- **`<1s` RAM-Cached Model Switching**: Keep single persistent engine process + pinned RAM weight registry + HIP VMM virtual-address preservation (`cuMemCreate`/`cuMemMap` / `STRATA_HIP_VMM`, inspired by [vLLM Sleep Mode](https://vllm.ai/blog/2025-10-26-sleep-mode) & [SGLang `torch_memory_saver`](https://sgl-project.github.io/advanced_features/sglang_for_rl.html)) -> `~100–350 ms` DMA swap over PCIe 4.0 x16 without HIP graph recapture.
- **Gemma 4 (Released) & Gemma 5 (Projected Q1–Q2 2027)** ([Gemma 4 Technical Report](https://arxiv.org/html/2607.02770v1)):
  - **6 Abstractions implemented in `v8_multimodel_geometry.hpp` & `multi_model_cascade_router.py`**: `LayerKVSpec` (SWA 512/1024 + Global `head_dim=512` + `k_eq_v` + cross-layer KV sharing + p-RoPE), `StaticLookupTierSpec` (Gemma PLE `>= Q5_K` floor, [#22243](https://github.com/ggml-org/llama.cpp/issues/22243)), `BlockFFNSpec` (`use_double_wide_mlp` / MatFormer), `OutputLogitOp` (`final_logit_softcapping = 30.0`, [#21388](https://github.com/ggml-org/llama.cpp/issues/21388)), `MTPDraftAdapter` (`ubatch->embd` NaN guard, [#25873](https://github.com/ggml-org/llama.cpp/issues/25873)), and declarative `<|channel>thought` / `<|tool_call>` parser profiles.
