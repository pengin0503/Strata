# RX 7800 XT (`gfx1101`) + Ryzen 7 9700X (0-SSD) Phase G Web Breakthrough Synthesis

Date: 2026-12-07  
Target: `pengin0503/Strata` (PR #20, `feat/rx7800xt-breakthrough-phase-abc` → `rx7800xt-opt`)  
Constraints: Model-format-agnostic (GGUF `strata.exe` + `.strata` `strata-q4-lite.exe`), 0-SSD (`14,848 MiB` VRAM + `32 GB` DDR5-5600 RAM), `GPU_MAX_HW_QUEUES` unset, `STRATA_HIP_GRAPH=0`, IQ2 forbidden, opt-in default OFF (`ΔKLD = 0.0`).

---

## 1. Critical Windows 11 ROCm 10.2 Advisories (Immediate Guardrails)

1. **`STRATA_PREFILL_CPU_SHARE=0` Mandatory on Win11 ROCm 10.2 + 16 GB AMD GPU + 9700X**:
   - Reproduced in [Niko1221/Strata#8387](https://github.com/Niko1221/Strata/issues/8387) & [#7915](https://github.com/Niko1221/Strata/issues/7915) on Ryzen 7 9700X + 32 GB RAM + 16 GB AMD GPU + Win11 ROCm 10.2: `--vram-reserve-mib 1536` + `STRATA_PREFILL_CPU_SHARE=auto` triggers `HIP 719` / `0xC0000005` on ~30K prompts; setting `STRATA_PREFILL_CPU_SHARE=0` eliminated 100% of crashes through 117K prompts.
2. **Eager `strata-q4-lite` MTP Parity Check**:
   - [Niko1221/Strata#8359](https://github.com/Niko1221/Strata/issues/8359) reported token-42 divergence in graph-free eager `forward_spec` on Win11 HIP (`gfx1151`), whereas upstream commit `032fe60b2` forces `STRATA_Q4_GRAPH=1` (unsafe on RX 7800 XT Win11). Always run eager greedy-vs-spec parity checks on Win11.
3. **Avoid Consecutive Small Pageable `hipMemcpyAsync` on Windows**:
   - [ROCm/rocm-systems#15751](https://github.com/ROCm/rocm-systems/issues/15751) confirms >600 s hangs on consecutive 64 B pageable H2D copies + D2H sync; always use pinned staging (`hipHostMalloc`) or single packed transfers, and create non-profiling events with `hipEventDisableTiming` ([ROCm 10.2.0 Changelog](https://rocm.docs.amd.com/en/latest/release/changelog.html)).
4. **Keep `STRATA_ROUTE_WIN=0` on RDNA Long Context**:
   - [Niko1221/Strata#8263](https://github.com/Niko1221/Strata/issues/8263) measured `-3.8%` to `-5.8%` regression at ~45.8K prompts on RDNA.

---

## 2. Implemented in Phase G (PR #20)

| Feature | Source Inspiration | Implementation | Gate (`ΔKLD = 0` when OFF) |
| :--- | :--- | :--- | :--- |
| **Adaptive Draft Width (`al_ema`, `[3..7]`)** | [raspy135/SmallTide](https://github.com/raspy135/SmallTide) (`al_ema = 0.85*ema + 0.15*acc`), [EVICT](https://arxiv.org/html/2605.00342v2) | `strata::spec::AdaptiveDraftWidth` in `mtp_cum_window.hpp` | `STRATA_ADAPTIVE_DRAFT_WIDTH=1` |
| **Japanese/CJK-Safe Adaptive Draft Vocab Guard** | [eddoursul/Lamina@8d4a61c7](https://github.com/eddoursul/Lamina/commit/8d4a61c7d2611454954a3a3bc494f2c6b6060133) (+8.4–10% code, +20.8% multilingual) | `strata::spec::AdaptiveDraftVocabGuard` in `mtp_cum_window.hpp` | `STRATA_ADAPTIVE_DRAFT_VOCAB=1` |
| **Win11 2 MiB Large-Page Expert Arena** | [Microsoft Learn Large-Page Support](https://learn.microsoft.com/ja-jp/windows/win32/memory/large-page-support), Zen 5 TLB analysis | `engine/include/strata/platform/large_pages_win32.hpp` | `STRATA_WIN32_LARGE_PAGES=1` |
| **Win11 Runner Hardening** | [Strata#8387](https://github.com/Niko1221/Strata/issues/8387), [Strata#8283](https://github.com/Niko1221/Strata/pull/8283) | `STRATA_PREFILL_CPU_SHARE=0` enforced + `STRATA_Q4_D_HC=0` A/B arm in `BENCH-PHASE-EF-RX7800XT-WIN11.ps1` | Always-safe invariant |

---

## 3. High-Value Next Porting Queue (Post-Real-Hardware Baseline)

1. **[Niko1221/Strata#8376](https://github.com/Niko1221/Strata/pull/8376) (`abbra`)**: RDNA3 HIP `q4lite` kernel pack (3.3× prefill, −42% MTP latency, −84 MiB MTP VRAM, `0.000000` KL; removes 44 B/lane VGPR spills in `k_i8_dir`, 2D L2 swizzle, `k_grouped<DN, 4/8>`).
2. **[Niko1221/Strata#8399](https://github.com/Niko1221/Strata/pull/8399) & [#8415](https://github.com/Niko1221/Strata/pull/8415)**: Cold-victim guard for `--kv-grow` (100% hot expert preservation, +7.9% decode under tight VRAM) + `avg_blob` heterogeneous cache sizing (reclaims up to ~3.5 GiB padding waste).
3. **[Niko1221/Strata#8308](https://github.com/Niko1221/Strata/pull/8308)**: Lazy `ShadowSam` suffix matcher (+41.1% JSON edits, +16.5% diffs, bit-exact, pure C++).
4. **SmallTide Inline GPU Rescue Ring (48 slots) + 2-Stream `shared_mlp` Overlap**: Unconditional Tier-1 Pinned RAM DMA rescues with 0.00% skipped routing weight ([SmallTide](https://github.com/raspy135/SmallTide/blob/main/docs/qwen4-vram-quality-scaling.md)).
5. **AMD Day-0 Qwen4 Algorithmic Wins** ([AMD Technical Article](https://www.amd.com/en/developer/resources/technical-articles/2026/day-0-support-for-qwen-4-0-on-amd-instinct-gpus.html), [vLLM Blog](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)): Delayed `hc_combine_norm` + 2-launch HC sites, quantized draft-only `lm_head` (−5% step time, `ΔKLD = 0`), BF16 draft KV retention (+3.5% acceptance vs FP8), and IndexShare MTP (`N→1` indexer calls).
6. **0-SSD PLE & KV Operating Point** ([SlackTier](https://arxiv.org/html/2611.13413v1), [Halocline](https://github.com/T-Crypt/halocline), [Unsloth Engram README](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/engram/README.md)): Keep PLE at `IQ4_NL` (11.52 GB RAM, >99% table value) with 64–256 MB dynamic CLOCK GPU cache (not static hot-list), and keep QSA KV at `Q8_0` (`int8`) up to 256K (~1.83–3.66 GiB) before stepping to `K8V4` (`+0.00426` ΔKLD vs `int8`).
7. **Qwen4 Japanese Output Stability** ([HF Discussion #45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45), [mattyatea JA-NoZhLeak](https://huggingface.co/mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF)): Keep `presence_penalty=0.0` in Japanese prose (higher values amplify English/Chinese leakage), and optionally load a patched `output-head-ja.gguf` via `--native-head-gguf` for zero-overhead CJK leak suppression.
