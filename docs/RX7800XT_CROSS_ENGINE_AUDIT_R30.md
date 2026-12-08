# RX 7800 XT (`gfx1101`) Cross-Engine SOTA Audit — Round 30 (2026-12-08)

Target: `Niko1221/Strata@v0.2.29` + AMD Radeon RX 7800 XT (`gfx1101`, `14.50 GiB` VRAM cap / `25.50 GiB` RAM cap / Win11 WDDM / strict `0-SSD` / `STRATA_HIP_GRAPH=0`) + Qwen4-35B-A3B.

## Priority Matrix

| Priority | Technique / Source Engine | Measured Primary Impact | 14.50 GiB / 0-SSD Fit | Strata Port Effort |
| :--- | :--- | :--- | :--- | :--- |
| **S** | **Octave KV** ([vLLM #59773](https://github.com/vllm-project/vllm/issues/59773), [ROCm Blog](https://rocm.blogs.amd.com/software-tools-optimization/octave-kv/README.html)) | 4.6–5.2× KV capacity, 380K decode 4.6×, MTP verify 11×, NLL `+0.00086–0.00150` | Full fit (512K VRAM residency) | Medium (extend `STRATA_KV_ROT`) |
| **S** | **Shura Tartib + S2-KV** ([shura.cpp v1.1.1](https://github.com/hikkian/shura.cpp/releases/tag/shura-engine-1.1.1), [HF GGUF](https://huggingface.co/hikkian/Qwen4-35B-A3B-UD-IQ4_XS-Shura-Tartib-GGUF)) | RX 7800 XT real HW `59.5–67.6 tok/s`, 200K `+60%`, zero KL loss | Adapt (replace NVMe mmap with DDR5 pinned) | Medium (static reorder + horizontal cache) |
| **A** | **Unified Radix Cache + L1/L2 HiCache** ([SGLang v1.0](https://www.lmsys.org/blog/2026-12-04-sglang-v1/), [URC](https://www.lmsys.org/blog/2026-08-11-unified-radix-cache/)) | Multi-turn hit `95–99.1%`, TTFT `-16.6–42%` | Full fit (L1 VRAM + L2 DDR5 only, no L3) | Medium (C++ radix tree + GDN ckpt) |
| **A** | **D256 WMMA FA & RDNA3 Boosts** ([llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts), [PR #32201](https://github.com/ggml-org/llama.cpp/issues/30884)) | Q5_K `33→22 µs`, 0/29 D256 FA errors, Prefill `700→1300` / Decode `35→55` | Full fit (`gfx1101` Wave32) | Low–Medium |
| **B** | **Thinking-Only Relaxed MTP / DSpark** ([TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/1.2.1/features/speculative-decoding.html), [DSpark](https://www.lmsys.org/blog/2026-07-06-dspark-sglang/)) | Single-user decode `1.5–2.5×`, early verify cutoff | Full fit (opt-in, lossless answer phase) | Low |
| **C** | **Win11 ROCm/LDS Fixes** ([mlc-llm-rocm10-win11](https://github.com/Bazza-63/mlc-llm-rocm10-win11)) | Avoids Win11 System32 HIP DLL & `gfx1101` LDS fence hazards | Full fit | Low |

## 1. vLLM Octave KV (`vllm-project/vllm#59773`)
- Random sign-flip + WHT + fixed 8-level Lloyd-Max codebook + norm-preserving scale ($\mathbf{x}\cdot\hat{\mathbf{x}} = \|\mathbf{x}\|^2$).
- Partial RoPE (`head_dim=256`, 64 rotary dims): `octave_k3v3_compact` (`196 B/slot`, 5.2×), `octave_k3v3` (`216 B/slot`, 4-bit RoPE64 + 3-bit NoPE192/V), `octave_k3v4` (`248 B/slot`, `+0.00086` nats @ 380K — prime Gold KLD `<= 0.001` target).
- `v_perm_b32` 1-instruction unpack into registers + `int8/fp16 WMMA` + shared-tile MTP 4-token verify (`0.58–0.62 ms` vs `6.65 ms` TurboQuant) + QSA sparse top-k decode. 128K → 512K decode drops only `153 → 127 tok/s`.

## 2. shura.cpp (`Shura Tartib` / `S2-KV` / `Mukhtasar v2`)
- Static `[hot | cold]` expert permutation by routing frequency (top 50% experts cover `89.9–92.6%` hits; Q8_0 KL `0.06398 → 0.06399`, zero loss).
- RX 7800 XT 16 GB real measurement (20.52 GB `UD-IQ4_XS` + Dec-7 MTP `n=3`): `59.46 tok/s` (128K/28K, 96.9% acc), `67.60 tok/s` (16K code), `36.22 tok/s` (200K, `+60%`).
- Pooled-only QSA indexer ([llama.cpp#30005](https://github.com/ggml-org/llama.cpp/issues/30005)) saves ~400 MiB VRAM; adapt cold storage from NVMe mmap to DDR5 pinned RAM (`<= 25.50 GiB`) for strict 0-SSD.

## 3. SGLang 1.0.0 (`Unified Radix Cache` + `HiCache` + `HiSparse`)
- Single radix tree combining QSA `FULL` pages + GDN `MAMBA` checkpoints + QSA Indexer `Sidecar`; session-aware eviction cuts TTFT `2.9–16.6%` (Rust tree core up to `-42%`).
- Primary benchmarks reach `95–99.1%` hit rate (`99.04–99.08%` on DeepSWE 39.5K reqs); `99.999%` is the single-user immutable-prefix coding-agent ceiling achieved via canonical prompt/tool normalization + write-once compaction.

## 4. llama.cpp / MLC-LLM / TensorRT-LLM
- `llama.cpp` PR `#32201` D256 d-partitioned WMMA FA eliminates RDNA3 long-context nondeterminism (`0/29` errors).
- `stew675/llama-cpp-rdna-boosts` r368 adds 20 RDNA3 patches (Q5_K `33→22 µs`, Chunked GDN, Fused MoE).
- `mlc-llm-rocm10-win11` provides full-path ROCm DLL loading (bypassing `System32`) and `gfx1101` LDS fence fixes.
- TensorRT-LLM `use_relaxed_acceptance_for_thinking` accelerates `<think>` while keeping the answer phase strictly lossless.
