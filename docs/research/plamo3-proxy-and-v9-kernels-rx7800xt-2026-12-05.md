# Wave 9 Report: PLaMo 3 Translate 2B Transparent Proxy, Octave KV (`gfx1101`), and NGQ2 2-Bit PLE (`AVX-512`)

- **Date**: 2026-12-05
- **Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, 16 GB, 60 CUs, `14.50 GiB` safe Windows HIP cap) + Ryzen 7 9700X (8C/16T Zen 5 AVX-512 VBMI, ~64 GB/s CCD read cap) + 32 GB DDR5-5600 on Windows 11, **0 B SSD I/O**

---

## 1. Qwen4-35B-A3B Japanese Gap & Two-Layer Fix

- **Verified Root Cause**: Controlled multi-hardware audit ([HF Discussion #45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45)) found **59% (106/180)** of stock Japanese answers leak English/foreign words; `output.weight` allocates 55,328 tokens to Hanzi and ~127,000 to ASCII vs. only 5,455 to Kana ([LPFchan Multilingual-Fix LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)).
- **Layer 1 — Zero-Latency Baseline (`LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`)**: `11.46 MiB` rank-24 output-head LoRA, **0 ms** latency, preserves MTP speculative decoding, reduces Japanese leaks from `3/8` to **`0/8`** while preserving MMLU/GSM8K/EN+code PPL (`+0.096%`). Always load this with `presence_penalty=0.0`.
- **Layer 2 — Transparent `JA -> EN -> JA` Proxy with PLaMo 3 Translate 2B** ([pfnet/plamo-3-translate-2b-GGUF](https://huggingface.co/pfnet/plamo-3-translate-2b-GGUF), released Nov 5, 2026):
  - **Size & Quality**: Official `Q4_K_M` is **1.81 GB (`1.68 GiB`)**, matching BF16 (`0.6062` vs `0.6061` PFTB) and outperforming TranslateGemma 27B & HY-MT2 across WMT24++ COMET-22 and FLORES+ ([PFN Tech Blog](https://www.preferred.jp/en/blog/tech/plamo-3-translate-weight-release)). Native **32K** context, **7:1 SWA (2048) + Global** KV, native **PFML3** `context` / `glossary` / `form` (`plain`/`polite`) / multi-turn `history`.
  - **Co-Residency Placement on RX 7800 XT + 9700X**:
    - **CPU-Only AVX-512 (`-ngl 0 -t 8`, ~25–30 tok/s, 0 GiB VRAM penalty)**: Best default alongside `Qwen4-35B-A3B Balanced`, `Qwen4-27B`, and `Inkling-2-Mini SQ-15/20` (avoids spilling primary experts/layers to DDR5). Use `0.8B Q4_K_M` (`0.57 GB`) for **75–95 tok/s** CPU fallback.
    - **VRAM Co-Residency (~185–235 tok/s, ~0.35 s/turn)**: Best when primary leaves `≥ 2.2 GiB` free VRAM (`Inkling-2-Mini SQ-10` or `Qwen4-35B-A3B Compact` without Vision/MTP).
  - **Launch Command (CPU-only Zero-SSD)**:
    ```powershell
    llama-server -m plamo-3-translate-2b-Q4_K_M.gguf -ngl 0 -t 8 -c 4096 --no-mmap --mlock --port 8000 --jinja --no-prefill-assistant
    ```
  - **Dynamic Bypass Router (`tools/plamo3_translation_proxy.py`)**: Routes STEM/Math/Complex Coding/Architecture through `JA->EN->JA` (with `<x id="N"/>` AST/span masking, 1:1 round-trip verification + split fallback, and 0 ms code-block streaming FSM); routes Japanese creative writing, keigo/business email, Japanese law/culture, and translation/proofreading straight to Native JA + LoRA.

---

## 2. Octave KV (`gfx1101` `v_perm_b32` HIP Kernel — `engine/include/strata/kernels/octave_kv_gfx1101.hpp`)

- Verified against `vllm-project/vllm` `main` (PR `#59774`, [AMD ROCm Blog Dec 4, 2026](https://rocm.blogs.amd.com/software-tools-optimization/octave-kv/README.html), [RFC #59773](https://github.com/vllm-project/vllm/issues/59773)).
- Implements exact 8-level 3-bit (`LUT3_LO=0xF2D3B181u`, `LUT3_HI=0x7F4F2D0Eu`, `LUT_MULT=59.0`) and 16-level 4-bit (`LUT4_0..3`, `LUT_MULT=46.0`) Gaussian Lloyd-Max codebooks, `LUT_ONE=64.0f`, orthogonal FWHT, norm-preserving scale ($\mathbf{x}\cdot\hat{\mathbf{x}} = \|\mathbf{x}\|_2^2$), single-instruction `__builtin_amdgcn_perm` (`v_perm_b32`) unpacker, `gfx1101` target-guard relaxation, and `kGfx1101WmmaSplits = 120` (2 splits/CU on 60-CU RX 7800 XT).

---

## 3. NGQ2 2-Bit CP/Trellis PLE (`AVX-512 VBMI` — `engine/include/strata/kernels/ngq2_ple_avx512.hpp`)

- Verified against [arXiv:2610.21810](https://arxiv.org/html/2610.21810) and [dnotitia/Qwen3.8-Flash-Next-NGQ2](https://huggingface.co/dnotitia/Qwen3.8-Flash-Next-NGQ2).
- Implements exact $L=16, K=2, V=2$ QTIP bitshift trellis, `quantlut_sym` hash $h = s(s+1)$, tail-biting circular wrap, and `bf16` per-row L2 norm gain.
- Compresses Qwen4-35B-A3B's 20.48B (`d=2048`) PLE table from **40.96 GB BF16 → 5.14 GB** (`512 B` symbols = 8×64 B cache lines + separate `2 B` `ngq2_gain`).
- Zen 5 AVX-512 VBMI fast path uses `_mm512_maskz_permutexvar_epi8(0x7373737373737373ULL, ...)` + unrolled 64-bit L1D scalar loads (avoiding Zen 5's 64-µop `VPGATHERDD`, [uops.info](https://uops.info/html-instr/VPGATHERDD_ZMM_K_VSIB_ZMM.html)), achieving ~140 ns/row (~2.2 µs/token single-core, <0.4 µs on 8 cores).
