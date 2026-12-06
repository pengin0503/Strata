# RX 7800 XT Wave I: Ultimate Qwen4-35B-A3B Optimization Pack (Dec 7, 2026)

All switches strictly **opt-in default OFF (`ΔKLD = 0.0`)**, **0-SSD**, `GPU_MAX_HW_QUEUES` unset, `STRATA_HIP_GRAPH=0`, `STRATA_HIP_SAFE_CAP_MIB=14848`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_WDDM_MARGIN_MIB=1024`, `ink_*` untouched.

## Implemented & Verified in Wave I

| Optimization | Source | Files | Opt-In Flag | Expected Impact |
| :--- | :--- | :--- | :--- | :--- |
| **ROCm 10.2 WGP LDS Wait-Before-Barrier Fix** | [llvm#220357 / Strata#6515](https://github.com/Niko1221/Strata/issues/6515) | `engine/include/strata/kernels/rdna3_bf16_wmma_fa.hpp` | Active on `gfx11`/`gfx12` | Eliminates ROCm 10.2 clang dropped `s_waitcnt lgkmcnt(0)` before `s_barrier` non-determinism |
| **Wave32 HIP `__match_any_sync` & `__any_sync`** | [Niko1221/Strata#8346](https://github.com/Niko1221/Strata/pull/8346) | `engine/include/strata/hip_compat/intrinsics.hpp` | Foundation for `STRATA_Q4_OPT` | Zero-LDS 9-bit ballot emulation for `0..255` expert IDs (`+4.7–5.0%` RDNA3 decode) |
| **SmallTide Wave32 GPU `logits_filter_rows`** | [raspy135/SmallTide](https://github.com/raspy135/SmallTide) | `q4_spec.{hpp,cu}`, `q4_engine.{hpp,cu}`, `q4_mtp.cu` | `STRATA_Q4_LOGITS_FILTER_GPU=1` (OFF) | Shrinks speculative verify D2H `8 MiB -> 16.5 KiB` pinned (`-3.5 ms/step`, exact overflow/NaN fallback, `ΔKLD=0`) |
| **SmallTide 48-Slot Inline GPU Rescue Ring + `14848 MiB` Safe Cap** | [raspy135/SmallTide](https://github.com/raspy135/SmallTide) | `q4_elastic.{hpp,cu}` | `STRATA_Q4_RESCUE_RING=1` (OFF), `STRATA_HIP_SAFE_CAP_MIB=14848` | 0-SSD pinned Tier-1 RAM -> VRAM H2D rescue overlapped with `I.s2` `shared_mlp` + single pinned `h_tab` slice upload per layer |
| **`qsa_pattn` `G=8` Butterfly + HIP Wave32** | [Niko1221/Strata#8397](https://github.com/Niko1221/Strata/pull/8397) | `engine/src/kernels/cuda/qsa_pattn.cu` | `STRATA_PATTN_SM60=1` (OFF) | `+15–17%` long-context prefill on HIP (`0/468` parity diffs, `ΔKLD=0`) |
| **HIP `NT=2..4` Row-Blocked `k_s8_nt`** | [Niko1221/Strata#8376](https://github.com/Niko1221/Strata/pull/8376) | `engine/src/q4lite/q4_gemv.cu` | HIP `NT=2..4` verify | Shares `x[0..NT-1]` across `RB=2` rows/warp on `lm_head`/`W.q`/`W.o`/`sh_down` (`0.000000 KL`) |
| **Zen 5 Physical-Core Pool Cap (`<=8` threads)** | Ryzen 7 9700X GMI3 (~64 GB/s) | `engine/src/kernels/cpu/pool.cpp` | `STRATA_ZEN5_PHYS_CAP=1` (OFF) | Eliminates SMT contention on single-CCD Zen 5 8C/16T |
| **`STRATA_HIP_SAFE_CAP_MIB` Alias in `native_dense.cpp`** | Local audit | `engine/src/core/native_dense.cpp` | Active when `STRATA_HIP_SAFE_CAP_MIB` set | Enforces `14,848 MiB` cap uniformly across all dense + expert allocators |

## Next Wave (Wave J) Ready-to-Port Targets

1. **[Niko1221/Strata#8428](https://github.com/Niko1221/Strata/pull/8428)**: Full Zen 5 AVX-512 VNNI bit-exact `IQ3_S`/`IQ3_XXS` down dispatch + `tab4_u64`/`tab8_u64` non-gather grid loads (validated on Ryzen 7 9700X + Win11 + MSVC 19.44, `0-ULP ΔKLD=0`).
2. **[Niko1221/Strata#8284](https://github.com/Niko1221/Strata/pull/8284)**: Native BF16 router & GDN `a/b` (`-47.7 MiB` VRAM, `+1.39%` decode, `ΔKLD=0`, 6/6 `q4lite` files SHA-exact).
3. **[Niko1221/Strata#8376](https://github.com/Niko1221/Strata/pull/8376) Remaining**: Zero-spill `k_i8_dir` (`256->232` VGPRs), `k_router_n<NT>`, `k_hc_up_mix_mn<8,NT>`, INT8 + Q4_0-64K MTP drafter (`-42%` MTP latency, `-84 MiB` VRAM).
4. **[Niko1221/Strata#8285](https://github.com/Niko1221/Strata/pull/8285) & [#8282](https://github.com/Niko1221/Strata/pull/8282)**: `Q4Mtp` `KvElastic` (`-240/-496 MiB` VRAM) + sparse `--draft-vocab` + `--mtp-vocab` 16 GB file-form fix.
5. **[Niko1221/Strata#8416](https://github.com/Niko1221/Strata/pull/8416) (`c17b420a8` only)**: DFlash2 Qwen4 16H/2KV geometry (`82–93%` accept at 200K).
