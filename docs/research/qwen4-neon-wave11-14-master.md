# AGY_BRIEF_PC_WAVE11_TO_14_MASTER — Qwen4-35B-A3B 次世代最適化マスターロードマップ（Wave 11〜14）

対象リポジトリ: `pengin0503/strata`（`rx7800xt-opt` @ `142cdfe`、ベースライン `w9_final`）
対象環境: Windows 11 / Ryzen 7 9700X（Zen 5, 8C/16T, 32 GB DDR5-5600）/ RX 7800 XT（`gfx1101`, 16 GB GDDR6, WDDM 予算 15,408 MiB）/ NVMe SSD
共通厳守制約: **`ink_*` 188 ファイル非改変** / **全変更 opt-in（既定 OFF）** / **厳格ゲート（`ΔKLD ≤ 0.006`, Greedy Top-1 一致, 128K・256K・512K Needle 3/3, Decode SSD I/O ゼロ）**

## 1. マスター依存関係グラフ（Wave 10 → Wave 14）

```mermaid
graph TD
    W9["w9_final Baseline (142cdfe)"] --> W10["Wave 10: Instant RAM/SSD Wins & Bugfixes"]
    W10 --> W11["Wave 11: Lossless Speculative Frontier (DFlash2 + SAM + Adaptive Spec)"]
    W10 --> W12["Wave 12: 512K-1M Tiered NVFP4 KV & Non-Pin PLE de-SSD"]
    W10 --> W13["Wave 13: Zen 5 AVX-512 + PCIe Triple Overlap + STRP v1"]
    W11 --> W14["Wave 14: gfx1101 Deep Kernels (32KB WMMA, NT Weights, INT8 WMMA, C2a L3PF)"]
    W12 --> W14
    W13 --> W14
```

**排他・相互作用ガード（必読）**:
- Wave 10 の `STRATA_MTP_KV_RING=1` は MTP 稼働時のみ有効であり、Wave 11 で `DFlash 2` へ移行（`--draft-fallback none`）した場合は VRAM 削減を二重計上しないこと。
- Wave 10 の `STRATA_FUSE_HITS=1` と Wave 13 の `STRATA_VERIFY_DEVICE_HITS_HYBRID=1` は Verify 同期境界で相互排他とする（Wave 13 有効時は `STRATA_FUSE_HITS=0` を強制）。

## 2. Wave 11 ブリーフ: 完全無損失 Speculative Decoding 最前線（`ΔKLD = 0.0000`）

数学的に完全可逆な Exact Rejection Sampling のみで構成し、コード・構造化出力・長文 RAG を大幅加速しつつ日本語劣化をゼロにする。

### 2.1 Wave 11A: RadixArk `DFlash 2` 接続＋CJK 3 段ガード
- **事前変換**: 同梱の `q4_dflash2_convert.py` で [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)（BF16 790 MB, 81 テンソル）を Q8_0 `DF2P` v1 パック（~0.42 GB）へ変換。
- **対象ファイル・仕様**:
  - `engine/src/core/dflash2.cpp:194,232,315` & `engine/src/kernels/cuda/dflash2.cu:189,372,586,810,1696`: Flash-Next 固定ガード（`NH=32/NKV=8/N=2560`）を緩和し、Qwen4 形状（`hidden=2048, NH=16, NKV=2, HD=128, inter=6144, window=2048, taps=[19,23,27,31,35]`, causal block mask）を opt-in 受入。
  - `engine/src/core/verify.cpp:1816` & `engine/src/prefill/prefill.cpp:5199,9350`: 4 ストリーム平均ではなく、層 19/23/27/31/35（1 始まり 20/24/28/32/36）の **HC 混合入力 `x`** を `dflash_capture_x` でタップ（3.60 vs 1.95 tok/step の決定差）。
  - `engine/src/program/generate.cpp`: Abyss `cc11a01` 準拠の CJK 3 段ガード（`tokenizer/vocab.json` から CJK 判定表を構築、`STRATA_Q4X_DFLASH_CJK=0.33` で自動休止、休止中 `STRATA_Q4X_DFLASH_NGRAM=1`、再開時 `STRATA_Q4X_DFLASH_LAZY=1` 遅延コミット）。
- **期待効果**: コード・JSON デコード **+30〜60%**（139 → 180–220 tok/s 級）、日本語劣化 0%、VRAM は MTP 非ロードなら実質微減。

### 2.2 Wave 11B: $O(1)$ Suffix Automaton (`SamDrafter`) + `CascadeRouter` + `STRATA_ADAPTIVE_SPEC=1`
- **対象ファイル・仕様**:
  - 新規 `engine/include/strata/spec/sam_drafter.hpp` & `sam_drafter.cpp`: 現行 4-way Trigram 表（`suffix_drafter.cpp`）をインクリメンタル Suffix Automaton へ置換（256K 文脈で CPU RAM ~25 MB・VRAM **0 MB**、数 µs で最長一致提案）。
  - `engine/src/program/generate.cpp:24949-25066`: `CascadeRouter` を実装。`sam.match_len >= L_skip`（MTP: 4, DFlash 2: 6）かつ予測 TPS 優位なら DFlash 2 / MTP の Forward を完全スキップし、Ring KV / 状態のみ同期（`STRATA_SPEC_PROB=1` 時はドロー前に分岐確定し点質量 $q=\delta_d$ で検証）。
  - `engine/src/spec/controller.cpp`（現行死蔵コードを活用）+ `STRATA_ADAPTIVE_SPEC=1`: `drive.d.cache_hits` / `multi_misses` から動的ヒット率 $h_t$ と受理率 $\alpha_i$ を EMA 更新し、ヒステリシス（`min_dwell=8`, `margin=4%`）付きで最適 `spec_k` を自動制御（32K `ja`: `k=2`, `code`: `k=3–4`; 256K `ja`: `k=1`, `code`: `k=2`）。

## 3. Wave 12 ブリーフ: 512K–1M 超長文 VRAM 化 & 非 Pin PLE 脱 SSD

### 3.1 Wave 12A: `STRATA_KV_TIERED=1`（Sink 128 + Recent 4K INT8 / Bulk NVFP4 KV）
- **対象ファイル・仕様**:
  - 新規 `engine/include/strata/kernels/kv_tiered.hpp`、`engine/src/core/layer.cpp:757-878`、`engine/src/kernels/cuda/qsa_decode_attn.cu:1000,1316`、`engine/src/kernels/cuda/qsa_prompt_attn.cu:2396`、`engine/src/prefill/prefill.cpp:5312-5605`。
  - Sink 128 セル（32 ページ）＋Recent 4,096 セル（1,024 ページ・リング）を既存 INT8（1,056 B/cell）に保持し、中間バルクのみ **NVFP4（16 要素ブロック E2M1 + FP8 E4M3 スケール = 9 B/16 要素 = 576 B/cell, 回転不要 SoA）** へ格納。
  - デコード時は Recent リングから追い出される 1 ページ（4 セル）のみ INT8→NVFP4 降格し、QSA アテンションは `tiered_page_table` の MSB で Tier-0/Tier-1 をオンザフライ読込。
- **期待効果（Wave 10 Phase 2 併用時）**:
  - **256K**: 5,000 → **6,121 slots**（88.5 → **~97.4 tok/s**）
  - **512K**: 2,679 → **4,963 slots**（68.7 → **~84.2 tok/s**、現行 256K と同等の VRAM 完全常駐！）
  - **1M**: OOM → **2,647 slots**（VRAM 完全動作可能）
- **品質ゲート**: 128K/256K/512K Needle **3/3**、**`ΔKLD ≤ 0.006`**。

### 3.2 Wave 12B: 非 Pin PLE 脱 SSD（`ZipfRowCache` + 2-bit CP Trellis + `STRATA_PLE_RAM_NOPIN=1`）
- **対象ファイル・仕様**:
  - `engine/src/ngram/ple_reader.cpp:36-73`: 現行 8-way FIFO を Open-Address + 2-bit Clock + Lemire FastRange の `ZipfRowCache`（77 B/slot, 非ピン留め）へ置換。Wave 10 で回収した RAM から **1,024 MiB** を割り当てると 1,394 万ヘッド行（全体の 8.72%）を収容し、Zipf 分布により **ヒット率 ~88–95%** を達成。
  - S2 オプション: [CP 2-bit PLE（arXiv:2610.21810）](https://arxiv.org/abs/2610.21810) に基づく 2-bit Trellis 圧縮（`34 B/row` = 全量 **5.07 GiB**）＋`STRATA_PLE_RAM_NOPIN=1`（`memory.cpp:23-60` の `VirtualLock` を回避し Windows `ERROR_WORKING_SET_QUOTA 1453` を防止）により、**PLE の SSD I/O を完全ゼロ化**。

### 3.3 参考枠（厳格ゲート外・将来研究用）
- **E8 Lattice K2V2 KV**（[arXiv:2610.15384](https://arxiv.org/abs/2610.15384), ~320 B/cell）: 導入する場合は 65K LUT 方式（QSA 2,048 セルでは 4× 逆効果）を避け、オンザフライ代数的復号を採用すること。
- **TurboQuant 3.5-bit**（[arXiv:2504.19874](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fhtml%2F2504.19874v1)）および **`SuffixReplay` GDN マルチターン Prefix Caching**（[arXiv:2609.33477](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F2609.33477)）。

## 4. Wave 13 ブリーフ: Zen 5 AVX-512 + PCIe 4.0 x16 3 重オーバーラップ + `STRP` v1 非均一プロファイル

### 4.1 Wave 13A（ゼロコード即効）: `STRP` v1 非均一プロファイル最適化
- 同梱の `strp_nonuniform_gen.py` で `expert-profile-q4lite-freq.bin`（厳密 `81,944` バイト）を `u-curve` / `variance` / `zipf` カーブで再重み付けし、C++ 無改造のまま 128K/256K でのヒット率向上を A/B 検証（`ΔKLD = 0.0000`）。

### 4.2 Wave 13B: `STRATA_VERIFY_DEVICE_HITS_HYBRID=1` + `STRATA_PCIE_HOT_TOKEN_FIRST=1`
- **対象ファイル**: `engine/src/program/generate.cpp:5581-5588`、`engine/src/core/verify.cpp:2829-2858, 4349-4409`、`engine/src/core/expert_source.cpp:5616-5768`。
- **仕様**: `DEVICE_HITS=1` 時の `pcie_frac = 0.0` 強制ロックアウトを解除し、`cs_`（VRAM ヒット即時実行）＋`copy_`（PAL SDMA でトークン重複度 $b_e \ge 2$ 優先のミスをリング転送し、デバイス書込カーネル `write_flag_ge_kernel` で `m_flagB_` 直接更新して `hipLaunchHostFunc` 遅延 15–40 µs を排除）＋CPU Pool の **3 重オーバーラップ** を実装。
- **推奨 `--pcie-frac`**: 32K=`0.00`, 128K=`0.15–0.20`, 256K=`0.25–0.30`, 512K=`0.30–0.35`。

### 4.3 Wave 13C: `STRATA_ZEN5_SIMD=1` + 9700X 6-Worker コア配置
- **対象ファイル**: `engine/src/kernels/cpu/iq_avx512.cpp:183-199`（`IQ4_XS` `AVX512_VBMI` `vpermb` 展開）、`engine/src/quant/x86/dot_avx512.cpp:1057`（`dot_iq4_nl_q8_0_zmm` & `dot_iq3_s_q8_K_x4`）、`engine/src/kernels/cpu/native_expert.cpp:663`（`STRATA_KQ512_MIN=2`）、`engine/include/strata/kernels/cpu/pool_plan.hpp:95-102`（6 ワーカー Cores 1–6、ホスト Core 0、WDDM/SDMA 予備 Core 7、`STRATA_POOL_SPIN_US=2000`）。

## 5. Wave 14 ブリーフ: `gfx1101` 深層カーネル & C2a L3 プリフェッチ

1. **32 KB LDS 2-WG/CU WMMA（`hip_unsloth_wmma.cu:189-200`）**: `hip_wmma_gemm_128x128_bk64` の `LDK=72` パディングを XOR スウィズル（`LDK=64`）へ置換し LDS を 36.0 KB → **32.0 KB** へ削減、2 WG/CU 占有率を達成。
2. **Occupancy・キャッシュヒント・QSA v3**: `native_h11p_kernel`（`moe_fused_iq.cu:2269`）へ `STRATA_GFX1101_NH_WPE`（`amdgpu_waves_per_eu(2,4)`）、MoE 重みへ `STRATA_GFX11_NT_WEIGHTS=1`（`__builtin_nontemporal_load` → `slc=1 dlc=1`）、`qsa_decode_attn.cu:372` へ `STRATA_ATTN_V3=1` HIP opt-in 解放。
3. **`vhead_bitplane` INT8 WMMA**: `hip_unsloth_wmma.hpp` の `WmmaWave32<int8_t>`（`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`）＋ロックフリー 3.5 段 `g_top20_lo` 枝刈り（`top_k ≤ 20` で厳密 `ΔKLD = 0.0000`）。`dense_i8_tc.cu:1712-1730` は HIP 既定 OFF 維持。
4. **C2a GPU インライン `route_probe_topk` + `L3PfWatch`**: `nicejunjie/Strata-rdna3` (`cd77e9c`/`d70b543`) の `route_probe_topk`（`elementwise.cu`）、中断可能 CPU L3 `prefetch_slice`（`pool.cpp` mode 7）、`L3PfWatch` ドリフト自動停止を opt-in 移植（特に将来 Q4 系重みへ移行した際に +10〜25% 効果）。

## 6. 累積期待パフォーマンス推移表（`w9_final` → Wave 14）

| マイルストーン | 32K Decode (ja / code) | 16K Prefill | 128K Decode / Slots | 256K Decode / Slots | 512K Decode / Slots | Peak Sys RAM | Decode SSD I/O |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`w9_final`（実測ベースライン）** | **112.5 / 139.4** | **3,575** | **100.1** / 6,153 | **88.5** / 5,000 | ~68.7 / 2,679 | ~24.6 GB | PLE ランダム + Keepalive |
| **+ Wave 10（即効＆不具合修正）** | ~115–119 / ~143–148 | ~3,650–3,800 | ~103–106 / ~6,350 | ~92–95 / ~5,400 | ~74–78 / ~3,417 | **~13.5–15.5 GB** | Keepalive 0 / PLE 大幅減 |
| **+ Wave 11（DFlash 2 + SAM + Adaptive）** | ~118–125 / **~185–225** | 同上 | ~108–118 / ~6,350 | ~95–110 / ~5,400 | ~78–86 / ~3,417 | ~13.5–15.5 GB | 同上 |
| **+ Wave 12（Tiered NVFP4 KV + PLE 脱SSD）** | ~118–125 / ~185–225 | ~3,650–3,800 | ~112–122 / **~6,700** | ~104–118 / **~6,121** | **~86–98 / ~4,963** | ~14.5–16.5 GB (Zipf 1GB) | **完全ゼロ（0 B）** |
| **+ Wave 13–14（Zen5+PCIe 3重重複 & gfx1101）** | **~128–140 / ~200–245** | **~3,900–4,300** | **~122–135 / ~6,700+** | **~114–128 / ~6,121+** | **~98–112 / ~4,963+** | **~14.5–16.5 GB** | **完全ゼロ（0 B）** |
