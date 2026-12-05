# Wave 10 Report: Upgrades Beyond `Qwen4-35B-A3B UD-IQ3_S` on RX 7800 XT (16 GB) + 32 GB DDR5 (Zero SSD I/O)

- **Date**: 2026-12-05
- **Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, `14.50 GiB` safe Windows HIP cap) + Ryzen 7 9700X + 32 GB DDR5 (`~38.5–40.5 GiB` combined Zero-SSD envelope)
- **Baseline**: `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ3_S` (`29.8 GB` = `18.3 GB` trunk + `11.5 GB` `IQ4_NL` PLE; KLD `0.0664`, Top-1 `90.66%`, 4-bench `94.7%`, BFCL `0.863`)

---

## 1. Direct Upgrades Strictly Beating Stock `UD-IQ3_S` (Same Qwen4-35B-A3B Model)

| Upgrade | Total Size (Trunk + PLE) | Quality vs. `UD-IQ3_S` | Zero-SSD Fit | Source |
| :--- | :--- | :--- | :--- | :--- |
| **`UD-IQ4_XS` + `LPFchan` LoRA** *(Best `llama.cpp` pick)* | **32.0 GB** (+11.46 MiB LoRA) | KLD **0.0532 (-19.9%)**, Top-1 **91.83%**, 4-bench **95.2% (-0.1 vs BF16)**, RULER 128K **1.000**, JA leaks **0/8**, ~2% decode delta | Fits cleanly (~29.8 GiB) | [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), [LPFchan LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) |
| **`UD-IQ4_NL` + `LPFchan` LoRA** *(Best Tool-Calling)* | **33.1 GB** (+11.46 MiB LoRA) | KLD **0.0474 (-28.6%)**, Top-1 **92.34%**, BFCL v3 AST **0.885** (highest in table) | Fits (~30.8 GiB) | [Unsloth Qwen4 Docs](https://unsloth.ai/docs/jp/moderu/qwen4) |
| **Strata `Balanced` + `PLE-Q4`** *(Best Strata pick)* | **34.16 GB** (`22.64` + `11.52`) | QAT `4.85` bpw, Top-1 **96.788%**, KL drift **0.026649**; add `mattyatea` 428 MiB `output-head-ja.gguf` for Strata `--native-head-gguf` | Fits (`PLE-Q4` mandatory; `PLE-Q8_0` spills!) | [Strata Qwen4](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata), [mattyatea JA](https://huggingface.co/mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF) |
| **`UD-Q4_K_M` + `LPFchan` LoRA** *(Lowest GGUF KLD)* | **35.2 GB** (+11.46 MiB LoRA) | KLD **0.0387 (-41.7%)**, Top-1 **93.20%**, ~13% slower decode | Tight RAM (~32.8 GiB) | [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |

*Unavailable for Qwen4-35B-A3B as of 2026-12-05*: `ISTA-DASLab GSQ-RCO`, `NariQ Trellis`, and `NGQ2 2-bit PLE` have no Qwen4-35B-A3B checkpoint yet.

---

## 2. Best Alternative Models Beating `UD-IQ3_S` in Specific Domains (Zero-SSD 16+32 GB)

| Role | Winner Model & Quant | Footprint | Key Verified Benchmarks & Notes | Source |
| :--- | :--- | :--- | :--- | :--- |
| **256K–512K Long-Context & SWE-bench Verified #1** | **Inkling-2-Mini** (`SQ-15` / 14.3 GB selective GGUF / `UD-Q3_K_XL` `12.70 GiB`) | 100% VRAM (`12.7–14.3 GiB`) | SWE-Ver **79.2%**, DeepSWE **48.2%**, LongBench v2 **66.9%**, MRCR 256K–512K **46.4%**. Pair with `Caveling-2-Mini` (-27% tokens) or Aikimi JP GGUF (-12.1% JP PPL) | [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [14.3 GB GGUF](https://www.reddit.com/r/LocalLLaMA/comments/1yaf1ab/inkling_2_mini_on_16gb_vram_143gb/?tl=ja), [Caveling](https://www.reddit.com/r/LocalLLaMA/comments/1yb31zz/caveling2mini_at_95_toks_on_an_rx_7900_xt/) |
| **100%-VRAM Dense Coding + Clean Japanese** | **Qwen3.8-27B** (`GSQ-RCO IQ3_S`, `11.8 GB`) | 100% VRAM (80K–131K KV) | LiveCodeBench v6 **85.71 (=BF16)**, GPQA-D **89.39**, AIME25 **100.0**. *(Avoid NariQ on Win11 ROCm until KV quant & AMD support mature.)* Bonus: `Qwen3.8-27B-pi-adapted` (+25.5 pp non-thinking SWE-Pro at 4.5× fewer tokens) | [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF), [pi-adapted](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted) |
| **Best All-Round Natural Japanese + Reasoning** | **Gemma 4 26B-A4B** (`Q4_K_M` ~16 GB / `Q8_0` 26.8 GB) | VRAM + light DDR5 MoE | **Swallow JA Avg 0.646**, **ELYZA Eval JA Avg 66.68%** (JHumanEval 98.35); verified **41.8–49.4 tok/s** on RX 7800 XT (`Q8_0` + MTP) | [Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it), [RX 7800 XT Bench](https://github.com/ggml-org/llama.cpp/discussions/32472) |
| **Zero-ZH-Leakage Domestic Japanese Nuance/Keigo** | **ELYZA-Thinking-1.0-llm-jp-4-32b-a3b** (`Q4` ~16 GB) / **Shisa V2.1 14B** (`Q6_K` ~12 GB) | MoE VRAM+DDR5 / 100% VRAM | ELYZA: **0% ZH leak**, JEMHopQA **71.59**, JFBench **38.15**. Shisa V2.1 14B: **9.28 JA MT-Bench**, **0.06%** cross-lingual leakage | [ELYZA-Thinking](https://huggingface.co/elyza/ELYZA-Thinking-1.0-llm-jp-4-32b-a3b), [Shisa V2.1](https://huggingface.co/shisa-ai/shisa-v2.1-unphi4-14b) |
| **Clean Qwen-MoE Alt / Fast Interactive Coding** | **Ornith-1.5-35B-A3B** (`Q6_K`, `27.20 GiB`) / **Recursive Flint** (`Q4`/`Q8_0`) | VRAM + DDR5 MoE | Ornith: SWE-Ver **79.0%**, GPQA-D **89.2%**, clean JA. Flint: SWE-Ver **74.2%**, verified **25.1 tok/s** on RX 7800 XT Vulkan (`Q8_0` 120K ctx) | [Ornith-1.5](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B), [Recursive Flint](https://recursive.com/updates/introducing-recursive-flint) |

*Disqualified for 16+32 GB Zero-SSD*: `GLM-5.3-Flash` (320B, 1-bit = 93 GB), `Step-3.5-Flash` (196B, 111.5 GB), `Ling-3.2-Air` (124B, Q4 = 80.4 GB), `DeepSeek-V4.1-Flash` (175–320 GB), `RakutenAI-3.0` (671B).

---

## 3. Notable Late-Nov / Dec 5, 2026 Community Breakthroughs to Track

- **Shifter Quantization (`SQ` / `SHI`)** ([HF Paper 2611.33080](https://huggingface.co/papers/2611.33080)): GGUF-native INT4/INT8 format hitting **2.47×–3.77×** prefill speedup with lower KL than `Q2_K`.
- **RustingStrata** ([RustingStudio/RustingStrata](https://github.com/RustingStudio/RustingStrata)): Pure-Rust CUDA+Vulkan engine supporting Qwen4-35B-A3B MoE offload with ~5 GB lower VRAM usage than `llama.cpp`.
- **`llama.cpp` RDNA 3 WMMA & `--grammar-forced-max N`** ([Discussion #33416](https://github.com/ggml-org/llama.cpp/discussions/33416)): 1.39–1.89× prefill speedup + batched deterministic JSON/GBNF token skipping.
- **Zero-SSD Launch Flag (`llama.cpp`)**: Always pass `--load-mode none --lazy-mode off -ot per_layer_token_embd=CPU` so Qwen4's 11.5 GB PLE table stays pinned in DDR5 instead of paging from NVMe ([Zenn](https://zenn.dev/kun432/scraps/1fa065bdb6c0ab)).
