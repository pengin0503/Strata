# RX 7800 XT Phase H: X Reader & GitHub MCP Breakthrough Synthesis (Dec 7, 2026)

Target hardware: **AMD Radeon RX 7800 XT 16 GB (`gfx1101`, 60 CUs, 4 MiB L2, 64 MiB MALL, Safe HIP Cap `14,848 MiB`) + AMD Ryzen 7 9700X (8C/16T Zen 5 AVX-512) + 32 GB DDR5-5600 RAM**, Windows 11 + ROCm 10.2, **strict 0-SSD**, **opt-in default OFF (`ΔKLD = 0.0`)**, `GPU_MAX_HW_QUEUES` unset, `STRATA_HIP_GRAPH=0`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_WDDM_MARGIN_MIB=1024`.

## 1. Phase H Implemented & Unit-Tested Changes (PR #20)

| Item | Files | Opt-In Flag (Default) | Expected Impact |
| :--- | :--- | :--- | :--- |
| **`STRATA_HIP_SAFE_CAP_MIB` Alias Fix** | `engine/src/core/expert_cache.cpp` | Active when `STRATA_HIP_SAFE_CAP_MIB` or `STRATA_SAFE_HIP_CAP_MIB` is set | Fixes env-var mismatch so all Win11 runners' `14,848 MiB` ceiling is enforced. |
| **Cold-Victim `--kv-grow` Guard & `#2090` `lend()` VMM Clamp** ([Niko1221/Strata#8399](https://github.com/Niko1221/Strata/pull/8399)) | `kv_grow_rules.hpp`, `generate.cpp`, `kv_grow_rules_test.cpp` | `STRATA_KV_GROW_COLD_VICTIM=1` (OFF) | Eliminates up to `34.1%` hot-expert loss on heterogeneous `--kv-grow` (`+7.9%` decode, bit-exact) and prevents unmapped-VMM `lend()` crash. |
| **Safe `avg_blob` Heterogeneous Cache Sizing** ([Niko1221/Strata#8415](https://github.com/Niko1221/Strata/pull/8415)) | `generate.cpp` | `STRATA_AVG_BLOB_SIZING=1` (OFF) | Uses guarded `ExpertCache::slot_stride` `avg_blob` and auto-enables `expert_cache_per_layer` only when full-VRAM fits under safe budget (reclaims up to ~3.5 GiB without uniform partial-VRAM overshoot). |
| **Lazy `ShadowSam` in Shared `SuffixDrafter`** ([Niko1221/Strata#8308](https://github.com/Niko1221/Strata/pull/8308)-inspired) | `suffix_drafter.hpp`, `suffix_drafter.cpp` | `STRATA_SHADOW_SAM=1` (OFF) | Zero-cost `append()`, on-demand `SamDrafter` sync/query when trigram match is absent/short (`last_source=3`). Format-agnostic across both GGUF and `.strata`. |
| **16-Bit Draft KV Retention** | `mtp.cpp`, `q4_mtp.cu` | `STRATA_DRAFT_KV_FP16=1` (OFF) | Keeps single-layer MTP draft KV in FP16 while 40-layer target runs `int8`/`fp8`/`k8v4` (`ΔKLD = 0.0`). |
| **Live `AdaptiveDraftWidth` & `AdaptiveDraftVocabGuard` Wiring** | `q4_mtp.hpp`, `q4_mtp.cu` | `STRATA_ADAPTIVE_DRAFT_WIDTH=1`, `STRATA_ADAPTIVE_DRAFT_VOCAB=1` (OFF) | Connects Phase G's SmallTide `al_ema` width controller and Japanese/CJK-safe dynamic vocab fallback into `SpecDecoder::decode`. |
| **WDDM Sawtooth Collapse Guard** ([simplexai-labs/PolyStrata#509](https://github.com/simplexai-labs/PolyStrata/issues/509)) | `tools/BENCH-PHASE-EF-RX7800XT-WIN11.ps1` | `$env:STRATA_WDDM_MARGIN_MIB = "1024"` | Prevents >1,000 Shrink<->Grow guard cycles (`77.6 -> 17.0 tok/s` collapse) on RX 7800 XT Win11 HIP. |

## 2. Verified X Reader & Web Discoveries (Dec 4–7, 2026)

- **`@raspy135` SmallTide Phase-Aware Sampling (`0.9` / `0.6`)** ([post](https://x.com/raspy135/status/2129489822897315948), [JP](https://x.com/raspy135/status/2129447779777015836), [client warning](https://x.com/raspy135/status/2129471274934218840), [200K-300K tip](https://x.com/raspy135/status/2129569449187725675)):
  - 16 GB-exact `T=1` matches/beats `Looped-Qwen4` (`T=3` H100 FP8) on GPQA Diamond (`87.88%`), AIME 2024 (`93.33%`), LiveCodeBench v6 (`66.67%`, `+18.3` pts vs flat `0.6`), and LCB Hard 33 (`33.33%`) with `0/321` loops and `-9.2%` to `-9.6%` fewer tokens.
  - **Operational rules**: Do not pass explicit `temperature` from the client without `thinking_temperature`; for 200K–300K long-context loops, raise thinking temperature slightly to `0.94–0.97`.
- **`@david_hatley` Consumer MoE + MTP + Q8_0 KV** ([post](https://x.com/david_hatley/status/2128760853080281354), [KV metric](https://x.com/david_hatley/status/2128760866657247650)):
  - Measured `Q8_0` KV = `13.6 KB/token` (`1.78 GiB` @ 131K, `13.6 GB` @ 1M).
  - `--moe-cache-cpu-share 0.95` (`+24%`) + MTP `n=2` (`+27%`) lifted 12 GB GPU decode from `37.2 -> 61.4 tok/s`.
- **`@danielhanchen` Unsloth UD3.1 Engram** ([thread](https://x.com/danielhanchen/status/2128743188043386974)):
  - `Q8_0` Engram reduces mean KLD ~6% vs `IQ4_NL` (`11.52 GB`), while BF16 shows no further gain.
- **Japanese Output Quality** ([mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF](https://huggingface.co/mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF)):
  - Keep `presence_penalty=0.0` in Thinking mode; when using `--native-head-gguf strata/output-head-ja.gguf`, **always keep `top_k <= 40` (`top_k=20`) or `min_p >= 0.01` (`min_p=0.05`)** because zeroed rows output logit `0.0`.
- **ROCm 10.2 Clang LDS Wait Bug** ([r/ROCm Avalon Qwen4 report](https://www.reddit.com/r/ROCm/comments/1ydhrd9/avalon_is_now_running_qwen435ba3b_gen_147_ts/)):
  - ROCm 10.2's clang can drop an LDS wait before a barrier in FP16 prompt kernels, causing non-determinism; verify bit-identical determinism on `gfx1101` during Win11 live benchmarks.

## 3. Phase I Next Porting Queue (Ready-to-Apply Blueprints)

1. **[Niko1221/Strata#8376](https://github.com/Niko1221/Strata/pull/8376) — RDNA3 HIP `q4lite` Pack** (`3.36×` 2K prefill, `-42%` MTP latency, `-84 MiB` MTP VRAM, `0.000000` KL): 15/16 files (`engine/src/q4lite/*`) have byte-for-byte identical base SHAs to `pengin0503/Strata`; only `qsa_prompt_attn.cu` needs a 3-way merge.
2. **[Niko1221/Strata#8346](https://github.com/Niko1221/Strata/pull/8346) — Wave32 HIP `STRATA_Q4_OPT`** (`+4.7–5.0%` T=1 decode on RX 7900 XTX `gfx1100` via ballot-emulated `__match_any_sync`).
3. **[Niko1221/Strata#8285](https://github.com/Niko1221/Strata/pull/8285) & [#8284](https://github.com/Niko1221/Strata/pull/8284)** — `Q4Mtp` `KvElastic` (`-240 MiB` @ 128K / `-496 MiB` @ 256K VRAM) + Native BF16 Router (`-47.7 MiB` trunk VRAM, `+1.39%` decode).
4. **SmallTide 48-Slot Inline GPU Rescue Ring & GPU `logits_filter_rows`** (`q4_elastic.cu` + `q4_spec.cu`): Direct pinned Tier-1 RAM H2D rescue overlapped with existing `I.s2` `shared_mlp`, plus 3-kernel Wave32 `logits_filter_rows` (`8 MiB -> 16.5 KiB` D2H, `-3.5 ms/step`).
