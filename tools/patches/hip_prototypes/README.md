# Round 31 RX 7800 XT (`gfx1101`) HIP Prototype Architecture & Integration Guide

日本語 / English developer reference for the 9 opt-in RDNA 3 (`gfx1101`, Navi 32, 60 CU / 30 WGP / Wave32 / 64 MiB MALL / 16 GiB GDDR6 / Win11 WDDM 0-SSD `14.50 GiB` cap) HIP kernel prototypes targeting **Qwen4-35B-A3B (`IQ3_XXS`)** on Strata.

すべての `.cuh` プロトタイプは **デフォルト OFF (`#define STRATA_RX7800XT_* 0`)** かつ **0 P0 ハザード** を前提として設計されており、Phase 2 の段階的な CMake / HIP 結線と `Base_W9` Gold KLD 検証を通過したもののみ本番有効化します。

---

## 1. Prototype Matrix (9 Round 31 `.cuh` Headers)

| # | Prototype Header (`.cuh`) & Guard Macro | Upstream Source / Lineage | Strata Phase 2 CMake / HIP Wire-In Target | Expected VRAM / `tok/s` Impact (`gfx1101`) | `Base_W9` Gold KLD Gate |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `octave_k3v4_gfx1101.cuh`<br>`STRATA_RX7800XT_OCTAVE_K3V4` | **vLLM Octave KV** (`248 B/slot` 3-bit K / 4-bit V, `v_perm_b32` bit-unpack) | `CMakeLists.txt`: `-DSTRATA_RX7800XT_OCTAVE_K3V4=1`<br>HIP target: `src/hip/kv_cache_quant.cu` & `qsa_kv_pack.cuh` | **VRAM**: `248 B/slot` KV (~`-35%` to `-45%` vs `--kv k8v4` at 256K–512K)<br>**Speed**: neutral to `+3%` long-ctx decode via lower KV DRAM traffic | `KLD <= 0.001` (verify K3 tail sensitivity on `Base_W9` JA + Code; fallback `--kv k8v4` if exceeded) |
| 2 | `pooled_qsa_indexer_gfx1101.cuh`<br>`STRATA_RX7800XT_POOLED_QSA_INDEXER` | **shura.cpp / BasinKV** (`r=4` pooled-only QSA indexer, `64 B/tok/layer`) | `CMakeLists.txt`: `-DSTRATA_RX7800XT_POOLED_QSA_INDEXER=1`<br>HIP target: `src/hip/qsa_indexer.cu` (3-stage Quest+INT4 path) | **VRAM**: `64 B/tok/layer` (`-180 MiB` to `-288 MiB` at 256K–512K)<br>**Speed**: cuts QSA indexer scan from `83.9 MB` (256K) / `167.8 MB` (512K) to `~0.62 ms`, `+8%` to `+16%` long-ctx decode | `KLD <= 0.001` (top-k recall parity on `Base_W9` 32K & 256K needles) |
| 3 | `qsa_udot8_fa_gfx1101.cuh`<br>`STRATA_RX7800XT_QSA_UDOT8_FA` | **RDNA 3 Wave32 Q4 FlashAttention** (`v_dot8_u32_u4` / `__builtin_amdgcn_udot8`, zero FP16 staging) | `CMakeLists.txt`: `-DSTRATA_RX7800XT_QSA_UDOT8_FA=1`<br>HIP target: `src/hip/flash_attn_qsa_wave32.cu` (strictly no CDNA `v_dot8_i32_i4`) | **VRAM**: `0 B` FP16 staging overhead, `0` VGPR spills (`<= 120` VGPR)<br>**Speed**: `-32.2%` QSA attention kernel time (`1.475x` QSA speedup; `+3%` E2E at 32K, `+8%`–`+16%` at 256K–512K) | `KLD <= 0.001` (expected `ΔKLD = 0.0`, lossless Q4 dot product) |
| 4 | `d256_wmma_fa_gfx1101.cuh`<br>`STRATA_RX7800XT_D256_WMMA_FA` | **llama.cpp PR `#32201`** (D256 d-partitioned WMMA FlashAttention for RDNA 3, `0/29` garbage-output fix) | `CMakeLists.txt`: `-DSTRATA_RX7800XT_D256_WMMA_FA=1`<br>HIP target: `src/hip/fattn_wmma_d256.cu` (`head_dim == 256` dispatch) | **VRAM**: `0 MiB` delta (`<= 120` VGPR, `0` scratch spills)<br>**Speed**: speed-neutral on decode (`~1.0x`), eliminates D256 long-ctx corruption (`0/29` failures) and stabilizes prefill WMMA | `KLD <= 0.001` (exact `0/29` regression-free pass on `Base_W9` long-context bands) |
| 5 | `gdn_specla_bole_gfx1101.cuh`<br>`STRATA_RX7800XT_GDN_SPECLA_BOLE` | **SpecLA / Bole** (`arXiv:2608.01651` compact factor buffer `<= 4 MiB` zero-copy GDN rollback + Wave32 DPP) | `CMakeLists.txt`: `-DSTRATA_RX7800XT_GDN_SPECLA_BOLE=1`<br>HIP target: `src/hip/gated_delta_net_hip.cu` (30-layer GDN decode/verify) | **VRAM**: `-114 MiB` freed (`118 MiB` full snapshot -> `<= 4 MiB` compact factor buffer)<br>**Speed**: `2.74x`–`4.28x` rollback speedup; `+11%`–`+12%` E2E decode with MTP | `KLD <= 0.001` (expected `ΔKLD = 0.0`, mathematically exact state rollback) |
| 6 | `mall_dlc_moe_gfx1101.cuh`<br>`STRATA_RX7800XT_MALL_DLC_MOE` | **AMD `gfx1101` ISA MALL-only bypass** (`buffer_load_b128 ... dlc`, `glc=0 slc=0 dlc=1` on cold routed MoE) | `CMakeLists.txt`: `-DSTRATA_RX7800XT_MALL_DLC_MOE=1`<br>HIP target: `src/hip/moe_iq3xxs_mmvq.cu` (cold routed weights only; never `slc=1` or `glc=1`) | **VRAM**: `0 MiB` delta; pins `~56.6 MiB` hot working set inside `64 MiB` MALL<br>**Speed**: `+4%` at 32K, `+5%`–`+7%` extra at 256K–512K (`+14%` effective BW boost on hot tensors) | `KLD <= 0.001` (expected `ΔKLD = 0.0`, pure cache-policy hint; non-volatile) |
| 7 | `grouped_wmma_prefill_gfx1101.cuh`<br>`STRATA_RX7800XT_GROUPED_WMMA_PREFILL` | **RDNA 3 Persistent Grouped WMMA** (`rmtile` + `31.5 KiB` XOR-swizzled single-buffered LDS, `GroupSize=8`, `64x64` / `128x64` tiles) | `CMakeLists.txt`: `-DSTRATA_RX7800XT_GROUPED_WMMA_PREFILL=1`<br>HIP target: `src/hip/moe_grouped_wmma_prefill.cu` (gated to `T >= 64` prefill) | **VRAM**: `0 MiB` delta (`32,256 B` LDS/WG, 1-way conflict-free)<br>**Speed**: `p16k` prefill `3,904` -> `5,500–6,400` (`rmtile`) -> `7,400–8,100 tok/s` (`+42%` over `rmtile`, `~66%` of 212W PPT WMMA ceiling) | `KLD <= 0.001` (FP32 accumulation across WMMA tiles; bit-stable prefill logits) |
| 8 | `hc_fusion_wave32_sample_gfx1101.cuh`<br>`STRATA_RX7800XT_HC_FUSION_SAMPLE` | **Strata B4 Safe 78-Site 2-Launch HC Fusion + Wave32 DPP Non-Greedy Sampling** (`v_permlanex16_b32` + `row_xmask`) | `CMakeLists.txt`: `-DSTRATA_RX7800XT_HC_FUSION_SAMPLE=1`<br>HIP target: `src/hip/hc_4stream_fuse.cu` & `src/hip/sample_wave32.cu` (keeps `STRATA_HC_Q8=0`) | **VRAM**: `0 MiB` delta (`0 B` LDS for Wave32 DPP reductions)<br>**Speed**: cuts `~234` WDDM launches/round (`-1.0` to `-1.8 ms` at `2.8 us`/launch floor; `+4%` E2E decode without TDR 4101 risk) | `KLD <= 0.001` (expected `ΔKLD = 0.0`; strictly FP16/FP32 HC, no `STRATA_HC_Q8=1`) |
| 9 | `frspec48k_mtp_gfx1101.cuh`<br>`STRATA_RX7800XT_FRSPEC48K_MTP` | **FR-Spec 48K (`49,152` IDs, `56.625 MiB < 64 MiB` MALL) + `index_share` + `448 B` CurveK/Auto-SAM ABI** (`e45bb952` MTP) | `CMakeLists.txt`: `-DSTRATA_RX7800XT_FRSPEC48K_MTP=1`<br>HIP target: `src/hip/mtp_frspec48k_head.cu` & `src/spec/curvek_abi.h` | **VRAM**: `-66 MiB` vs full draft head (`56.625 MiB` fits inside `64 MiB` MALL)<br>**Speed**: accepted length `AL 2.51 -> 3.07`; `+22%` JA decode / `+28%` Code decode | `KLD <= 0.001` (lossless target verification; `ΔKLD = 0.0` on verified token stream) |

---

## 2. Hardware-Free Pre-Merge Verification Gate (CI / Local)

実機（RX 7800 XT）へ投入する前に、ハードウェア不要の静的ゲート `tools/verify_hip_prototypes.py` で全 9 ファイルを検証します。

```bash
# Static audit (audit_rdna3_roofline.py 0 P0) + #pragma once + default-OFF guard
python3 tools/verify_hip_prototypes.py --dir tools/patches/hip_prototypes

# Full gate including host C++20 syntax check (`g++ -std=c++20 -x c++ -fsyntax-only -Wall -Wextra`)
python3 tools/verify_hip_prototypes.py --dir tools/patches/hip_prototypes --check-syntax --require-all-9

# Machine-readable JSON report for CI / PR logs
python3 tools/verify_hip_prototypes.py --dir tools/patches/hip_prototypes --check-syntax --json
```

### Mandatory `gfx1101` Static Invariants (0 P0 Enforced)
- **Header & Opt-In Hygiene**: Every `.cuh` MUST include `#pragma once` and a default-OFF `#define STRATA_RX7800XT_<NAME> 0` guard.
- **No `#8089` FP8 KV Spill**: `STRATA_KV_FP8=1` is forbidden on HIP (triggers 256 VGPR / 571 scratch spills).
- **No `slc=1` / Volatile `glc=1 dlc=1`**: `__builtin_nontemporal_load/store`, `slc=1`, and `STRATA_L2_PF=2` are forbidden; only `buffer_load_b128 ... dlc` (`glc=0 slc=0 dlc=1`) on cold routed MoE weights is permitted.
- **16-Byte Aligned `__shared__`**: All `__shared__` arrays in files using 16B vector types (`float4`, `uint4`, etc.) MUST carry `__align__(16)` / `alignas(16)` (ROCm/TheRock `#10272`).
- **Wave32 & ISA Safety**: `-mno-wavefrontsize64` only; no CDNA `v_dot8_i32_i4` (`__builtin_amdgcn_sdot8`) and no `global_load_lds`.
- **Win11 WDDM Stability**: `STRATA_HIP_GRAPH=0`, `STRATA_MTP_COND_GRAPH=0`, `STRATA_HC_Q8=0`, and `<= 120` VGPRs (`0` scratch spills).

---

## 3. Phase 2 CMake Wire-In & `Base_W9` Acceptance Protocol

各プロトタイプは **1 PR = 1 フラグ有効化** の順で段階導入し、以下をすべて満たした場合のみマージします。

1. **Pre-Merge Static Gate**: `verify_hip_prototypes.py --check-syntax` が exit code `0`（0 P0、全ガード OFF デフォルト）。
2. **ROCm `gfx1101` Build Check**: `-DAMDGPU_TARGETS=gfx1101 -DSTRATA_RX7800XT_<NAME>=1` でビルドし、`NT_AMDGPU_METADATA` 監査で `vgpr_count <= 120` / `vgpr_spill_count == 0` を確認。
3. **`Base_W9` Gold KLD Gate**: 参照ベースライン (`Base_W9`, `--kv k8v4`, `STRATA_KV_FP8=0`, `STRATA_HC_Q8=0`) に対して **`KLD <= 0.001`**（非量子化カーネルは `ΔKLD = 0.0`）を達成すること。
4. **Win11 WDDM 0-SSD & Telemetry Gate**: 専用 VRAM 使用量が `<= 14.50 GiB`（共有メモリ / ページング 0）、TDR 4101 発生 0 回、実測 `tok/s` および 212W PPT 電力効率（31 JPY/kWh 基準）の回帰なしを確認すること。
