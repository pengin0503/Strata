# RX 7800 XT (`gfx1101`) Upstream Research Ledger — Round 29 (`v0.2.29` Audit)

- **Baseline:** [`Niko1221/Strata@v0.2.29`](https://github.com/Niko1221/Strata/releases/tag/v0.2.29) (`3f72fa282604d2405e00a73c928c5076bc0c0df0`, `2026-12-08T01:06:27Z`, 0 newer commits on `main`).
- **Target Hardware:** AMD Radeon RX 7800 XT (`gfx1101`, `14.50 GiB` = `14,848 MiB` VRAM hard cap) + Ryzen 7 9700X + 32 GB DDR5 (`25.50 GiB` = `26,112 MiB` RAM cap, strict **0-SSD**) + Win11 25H2 (ROCm 10.2.0) + Qwen4-35B-A3B.

## 1. Windows 11 & Host
- **Orphan `node.exe` on port `30450`:** [Niko1221/Strata#8819](https://github.com/Niko1221/Strata/issues/8819) — Desktop shutdown/restart can leave an orphan `node.exe` bound to `30450`; reinforces our loopback port & clean shutdown drain in `app/desktop/src-tauri/src/rx7800xt/`.
- **Stock `run-*.bat` fix:** [PR #8797](https://github.com/Niko1221/Strata/pull/8797) (closes [#8789](https://github.com/Niko1221/Strata/issues/8789)).
- **MSVC split-engine overflow shim:** [PR #8767](https://github.com/Niko1221/Strata/pull/8767) (`engine/src/split/` remains untouched on our fork).
- **Win11 `gfx1102` paging freeze:** [#8413](https://github.com/Niko1221/Strata/issues/8413) — reinforces `STRATA_NO_QWEN4_MEMORY_GUARD=1` & strict `14.50 GiB` / `25.50 GiB` caps.

## 2. AMD / ROCm / HIP (`gfx1101`)
- **`gfx1101` status:** Community-validated in `engine/cmake/hip_backend.cmake` and `docs/AMD_HIP.md`. `gfx11_extra.hpp` omits `STRATA_SH_STREAM` on discrete RDNA3, and `STRATA_RDNA23` auto-enables only on `gfx1100`/`gfx1031` (`f5f11e0`).
- **Open [PR #8376](https://github.com/Niko1221/Strata/pull/8376):** FP16-KV WMMA prefill + `-84 MiB` MTP (measured on `gfx1150`; candidate for post-v0.2.29 `gfx1101` A/B testing).
- **Open [PR #8795](https://github.com/Niko1221/Strata/pull/8795):** `T_Q4_K` down-proj in `moe_fused_iq` (verified Win11 `gfx1100`).
- **Confirmed `STRATA_KV_FP8=1` regression:** [#8089](https://github.com/Niko1221/Strata/issues/8089) (`-25%` decode, `+690 MiB` scratch VRAM) — remains hard-blocked.
- **DFlash-2 status:** Open [PR #8809](https://github.com/Niko1221/Strata/pull/8809) targets `gfx1201` GGUF only; [PR #8605](https://github.com/Niko1221/Strata/pull/8605) closed unmerged.
- **`gfx1102` GSQ-RCO `IQ2_S` 90K:** [PR #8760](https://github.com/Niko1221/Strata/pull/8760).

## 3. Qwen4-35B-A3B & MTP
- **Dec-7 GGUF shard hash fix:** [PR #8790](https://github.com/Niko1221/Strata/pull/8790).
- **`strata launch --model-path` fix:** [PR #8766](https://github.com/Niko1221/Strata/pull/8766) (fixes [#8748](https://github.com/Niko1221/Strata/issues/8748)).
- **Compact tool-call 500 error:** [#8784](https://github.com/Niko1221/Strata/issues/8784) (fix in [PR #8787](https://github.com/Niko1221/Strata/pull/8787)).
- **Other Qwen4 issues:** `UD-Q6_K` `mmproj` ([#8758](https://github.com/Niko1221/Strata/issues/8758)), `H06` eval drop ([#8769](https://github.com/Niko1221/Strata/issues/8769)), open issues [#8749](https://github.com/Niko1221/Strata/issues/8749), [#8752](https://github.com/Niko1221/Strata/issues/8752), [#8700](https://github.com/Niko1221/Strata/issues/8700).
- **Open [PR #8737](https://github.com/Niko1221/Strata/pull/8737):** `--mtp-sidecar` (`q4_0` sidecar `-384 MiB`), while `STRATA_MTP_COND_GRAPH`, `STRATA_MTP_DUAL_STREAM`, and `STRATA_MTP_FAST_PROB_SAMPLE` remain blocked on Win11 `gfx1101` HIP.
- **Open [PR #8285](https://github.com/Niko1221/Strata/pull/8285):** `KvElastic` (`-252 MiB` at 256K `--kv int8`).

## 4. 0-SSD & Gateway / Server
- **Draft [PR #8512](https://github.com/Niko1221/Strata/pull/8512):** Opt-in `--conversation-spill-persist`, preserving 0-SSD default (`--conversation-spill-mib 0`).
- **Prefix cache reset >3.8K tool turns:** [#7966](https://github.com/Niko1221/Strata/issues/7966).
- **Open [PR #8765](https://github.com/Niko1221/Strata/pull/8765):** Fixes 3 GiB `--batch` VRAM leak, `--batch-mtp --lookup-max-t 16`, and `Verifier::drop_window`.
