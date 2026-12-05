# Qwen4-35B-A3B × `pengin0503/strata` (`rx7800xt-opt` @ `142cdfe`) 完全技術監査レポート

本レポートは、**Windows 11 + AMD Ryzen 7 9700X（Zen 5, 8C/16T, 単一CCD, 32 GB DDR5-5600）+ AMD Radeon RX 7800 XT（`gfx1101`, 60 CU, 64 MB Infinity Cache, 16 GB GDDR6 / WDDM予算 15,408 MiB, ヘッドレス計算専用）** 上の `pengin0503/strata`（`rx7800xt-opt` ブランチ、コミット `142cdfe`、ベースライン `w9_final`）に対する、全 7 領域並列ソースコード監査・競合エンジン最新差分総ざらい・ハードウェア Roofline 解析・相互作用コンフリクト監査の統合結果です。

全施策は **`ink_*` 経路の完全非改変・新規コード既定 OFF（opt-in）・厳格品質ゲート（`ΔKLD ≤ 0.006` / Greedy Top-1 一致 / 128K・256K Needle 3/3 / Decode 時 SSD I/O ゼロ）** を前提としています。

## 1. Host RAM・起動時間・SSD I/O・`ink_*` 境界完全監査

### 1.1 `w9_final` の Host RAM / Working Set バイト内訳と重大バグ

`w9_final`（`--resident-experts` 未指定）は `engine/src/program/generate.cpp:8746` の `ArenaExpertSource` 経路を通り、以下の通り **System RAM ピーク 24.0–24.6 GB（Process Working Set 14.6–15.3 GB）** を消費しています。

| 領域・バッファ | 該当ソース・行番号 | 確保 API | 32K / 128K サイズ | 重複・問題点 |
|---|---|---|---:|---|
| **Expert Arena 本体** (`PinnedArena::base`) | `pinned.cu:314,1182,1266`, `memory.cpp:62-103` | `VirtualAlloc` + `VirtualLock` | **14.42 GiB** | 全 10,240 個保持。VRAM 常駐分（32K: 9.86 GiB / 128K: 8.65 GiB）と **100% 重複** |
| **PLE RowCache & Direct I/O Slab** | `generate.cpp:820`, `ple_reader.cpp:45-52,362` | `std::vector` + `VirtualAlloc` | **96.1 MiB** | `1<<20` 行（94.1 MiB）+ Slab 2.0 MiB |
| **Prefill / Verifier / MTP Pinned Staging** | `prefill.cpp:1180,2600-2702`, `verify.cpp:572` | `hipHostMalloc` | **~120–215 MiB** | 定常確保（起動時一時 +848 MiB は解放済） |
| **OS File Cache 汚染（起動時）** | `expert_source.cpp:6918-6920` | Windows キャッシュマネージャ | **+2–4 GB** | 下述の `padded_=true` 罠で Unbuffered I/O がスキップされる |
| **Windows OS + WDDM + HIP DLL** | Windows 11 / `amdhip64_7.dll` | カーネル / Heap | **~5.8–7.5 GB** | — |

**ソース監査で特定された Windows HIP 固有の二重バグ**:

1. **Pin-by-Need サイレント全消去＋全量 `VirtualLock` バグ**（`generate.cpp:8778`, `expert_source.cpp:6770-6833`）: Windows HIP では自動的に `padded_ = true`（4 KiB 境界整列）が設定されるが、直後の `expert_source.cpp:6817` で `if (need_ranges.size() > 512) need_ranges.clear();` が走る。頻度順プロファイルは非連続なため必ず 512 レンジを超過して `need_ranges` が空になり、`hipHostRegister` が **0 B** となって全 14.42 GiB が `VirtualLock` へ落ちる。
2. **Unbuffered I/O 意図しないバイパス**（`expert_source.cpp:6918-6920`）: `need_ranges` が空になっても `padded_ == true` が残るため、`if (unbuffered && !padded_) load_experts_direct(...)` がスキップされ、14.4 GiB のモデルファイルが OS ファイルキャッシュへ二重展開（+2–4 GB ピーク RAM 圧迫）される。

### 1.2 即効 RAM 削減・起動時間短縮・SSD ウェア根絶策

- **ゼロコード即効（`142cdfe` 既存機能）**:
  - `--resident-experts`: VRAM 補集合（32K: 4.54 GiB / 128K: 5.75 GiB）＋借用テール（~1.5–2.0 GiB）のみ RAM 常駐化し、**Working Set を 14.9 GiB → ~6.5–7.0 GiB（約 -8 GiB）、Peak System RAM を ~24.6 GB → ~14.5–16 GB** へ削減（Decode 時 SSD 読込 **0**）。
  - `STRATA_PLE_PROBE=0`（`generate.cpp:6352-6356`）: 起動時 0.6 秒・最大 4,096 回（16 MB）のランダム 4 KiB SSD プローブを停止。
  - `STRATA_SSD_KEEPALIVE=0`（`generate.cpp:6281-6286`, `ple_reader.cpp:198-208`）: アイドル中 100 ms 間隔（600 reads/min）のランダム SSD キープアライブを完全停止。
  - `--ple-row-cache 4194304`（376 MiB）〜 `8388608`（752 MiB）: 削減した RAM 余剰で PLE ランダム SSD リードを大幅削減。
- **Opt-in 低リスクパッチ**:
  - `STRATA_RESIDENT_SEAL_UNMAPPED=1`（`generate.cpp:12117`, `expert_source.cpp:3128`）: 補集合 100% RAM 常駐完了後に `map_view()` 再マップを抑止。
  - `STRATA_ARENA_FIX_PIN_FALLBACK=1`（`expert_source.cpp:6817`）: `need_ranges` クリア時に `padded_ = false` へ戻し、`load_experts_direct` を復活（OS キャッシュ -2〜4 GB）。
  - `STRATA_HIP_ASYNC_PRELOAD=1`（`expert_cache.cpp:864-898`, `generate.cpp:9793-9816`）: 7,008 スロット同期コピーを 2 スロット（4 MiB）ピン留めダブルバッファ非同期 H2D へ改善（VRAM 充填 ~2× 高速化）。
  - `STRATA_GGUF_HEADER_CACHE=1`（`gguf_reader.hpp:404`）: 起動時 4 回以上の GGUF ヘッダ重複スキャンを 1 回へ集約。

### 1.3 `ink_*` 変更厳禁境界マップ（188 ファイル）

Qwen4 実行バイナリ（`strata`）内に `ink_*` ランタイム呼び出しは **0 箇所** です。以下は全 Wave を通じて **1 行も変更厳禁** です。

- **変更厳禁**: `engine/src/inkling2/**`（146 ファイル）、`engine/include/strata/inkling2/**`（2 ファイル）、`engine/include/strata/core/ink_*.hpp`（11 ファイル）、`engine/tests/**/ink_*` 等（27 ファイル）、`.github/ci/inkling/**`。
- **共有 API 互換維持必須（シグネチャ不変）**: `engine/CMakeLists.txt:317-386,1018`、`model_family.hpp`、`strata_reader.cpp:48`、`mapped_pages.hpp`。

## 2. 競合エンジン 2026年12月最新差分総ざらい

`zephel01/Abyss`、`nicejunjie/Strata-rdna3`、`rfairburn/Strata-rdna3`、`freriadoc/Avalon`、`DevDock-AI/Speedy`、`Helldez/BigMoeOnEdge`、`oscarsantanaarias/Sneo`、`tonyd2wild/Qwen4-35B-A3B-RTX3090`、`jesdga/Qwen4-35B-A3B-Basalt`、`FlashML-org/FreeToken`、`gufo-org/gufo`、`ggml-org/llama.cpp`、`ikawrakow/ik_llama.cpp` を `pengin0503/strata` (`142cdfe`) と照合し、純新規の高 ROI バックポート候補を 5 系統に絞り込みました。

| 優先度 | バックポート候補 | 一次出典 | RX 7800 XT + 9700X 期待効果 | ΔKLD リスク |
|---|---|---|---|---|
| **S** | **RadixArk DFlash 2 + 日本語 CJK 自動休止・遅延コミット** | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), `Abyss` (`a87a427`/`cc11a01`), `ik_llama.cpp` (`12149d4`) | コード/構造化 **+30〜60%**（139 → 180–220 tok/s 級）、日本語劣化ゼロ、VRAM ~0.42 GB（MTP非ロードなら実質微減） | **0.000000** |
| **A** | **GPU インライン `route_probe_topk` + 中断可能 CPU L3 プリフェッチ (C2a) + `L3PfWatch`** | `nicejunjie/Strata-rdna3` (`cd77e9c`/`d70b543`) | CPU 担当ミス MoE（31.6–51.2%）を **+10〜25%**（特に将来 Q4 系へ移行時に絶大） | **0.000000** |
| **A/B** | **QSA インデクサキー FP8 / FP16 圧縮** | [FlashML-org/FreeToken #979](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2FFlashML-org%2FFreeToken%2Fissues%2F979) | 10 層 QSA インデクサ容量・帯域を半減（512K で -320〜480 MiB） | 要検証（FP16 なら極小） |
| **B** | **短ヘッダ (<512 tok) チェックポイント省略・Router バリア削除・null ガード** | `Avalon` (`5f1cdc7`), `Speedy` (`6a2ac42`), `rfairburn/Strata-rdna3` (`bd34f07`) | マルチターン待機 **-0.4〜1.0 s**、長文 trim 安定性向上 | **0.000000** |
| **B/C** | **CPU マスク済エキスパート準備/ゼロ書込スキップ・過剰 `WILLNEED` 抑止・Qwen4 `<think>` パーサ** | `ik_llama.cpp` (`48a8cb4`/`48e450c`), `BigMoeOnEdge` (`6914cde`), `llama.cpp` (`74e7f44`) | CPU MoE 微増（~5%上限）、大容量量子化ロード短縮、ツール出力互換 | **0.000000** |

**除外確定（既実装・環境非該当）**: `Abyss 1f1434f`（`native_ple_postops.cu` の `size_t` 修正は `142cdfe` 実装済）、`Sneo 46da762`（Q5_0 PLE 実装済）、`Avalon 7363845`/`13b0ad7`（Linux ROCr/KFD 専用）、`Basalt`（Blackwell `sm_120` NVFP4 専用）、`gufo` 内蔵 `blk.40` MTP（Wave 1/4 で抽出済）。

## 3. RDNA3 (`gfx1101`) ISA・LDS・Infinity Cache・Windows 11 WDDM 深掘り監査

### 3.1 `142cdfe` で発見された 5 つの隠れたボトルネックと即効スイッチ

1. **`STRATA_WMMA_GEMM_V2=1` の完全シャドウバグ**（`engine/src/prefill/wmma_gemm.cu:430-458`）: `w9_final` では `STRATA_WMMA_UNSLOTH=1` が同時に立っているため無条件で早期リターンし、**30.0 KB LDS・2 WG/CU の `gemm_wmma_v2_64x128x32` が一度も実行されていない**（36.0 KB LDS・1 WG/CU の `hip_wmma_gemm_128x128_bk64` のみが動作）。
2. **`gfx12` 限定で取りこぼしている 4 つの HIP Graph 最適化スイッチ**（`engine/src/core/verify.cpp:450-567`）: `STRATA_FUSE_WAIT=1`, `STRATA_FUSE_HITS=1`, `STRATA_HEAD_MIX_MULTI=1`, `STRATA_ONE_TOKEN_COMMIT=1` がすでに実装済み（ゼロコード A/B 可、40 層で 80–120 グラフノード削減）。
3. **`STRATA_L2_PF=1` の Wave32 コアレス破壊**（`verify_kernels.cu:1973-1986`）: 各スレッドが 16 KB チャンクを 128 B 間隔で歩くため Wave32 内の隣接レーンが 16 KB 飛ぶ。連続 128 B ライン走査の `STRATA_L2_PF=2` で MALL プリフェッチ効率を正常化可能。
4. **`hip_exp8_gu_fused_kernel` の 64-stride LDS バンクコンフリクト**（`hip_unsloth_dp4a.cu:413, 480`）: `__shared__ float res[kLdsNt][64]`（256 B = 32 バンク×4 B の 2 倍）を `[68]` にパディングするだけで衝突ゼロ化（bit-exact）。
5. **未解放の HIP 最適化とキャッシュヒント**:
   - `qsa_decode_attn.cu:372` の `attn_chunk_q8_v3_kernel`（LDS 衝突解消版）が `#if !defined(__HIPCC__)` で閉じられている（`STRATA_ATTN_V3=1` で opt-in 解放）。
   - `gfx1101` のキャッシュ修飾子は `glc`/`slc`/`dlc`（`sc0`/`sc1` は GFX12 以降）。ストリーミング MoE 重みへの `__builtin_nontemporal_load`（`slc=1 dlc=1` 生成、`STRATA_GFX11_NT_WEIGHTS=1`）で 64 MB Infinity Cache からの KV/活性値追い出しを抑制可能。
   - `hip_wmma_gemm_128x128_bk64` を `LDK=72` パディングから **XOR スウィズル（`LDK=64`）** に改めると LDS がちょうど **32.0 KB** になり **2 WG/CU（8 waves/SIMD）** を達成可能。

### 3.2 Windows 11 WDDM / PAL 環境変数の事実と誤解（デバンク）

[AMD ROCm HIP Environment Variables](https://www.google.com/search?q=https%3A%2F%2Frocm.docs.amd.com%2Fprojects%2FHIP%2Fen%2Flatest%2Freference%2Fenv_variables.html) および CLR/PAL 実装に基づき整理しました。

- **Windows 11 で実際に有効**: `HIP_VISIBLE_DEVICES=0`（iGPU 分離）、`HIP_FORCE_DEV_KERNARG=1`（既定 1 維持）、`GPU_MAX_HW_QUEUES`（既定 4、6 との A/B 対象）、`PAL_ALWAYS_RESIDENT=1`（ヘッドレス専用 GPU での WDDM ページング遅延排除、要 512K `sel_scores` 対策併用）、`PAL_PREPINNED_MEMORY_SIZE=512`（単位は **KB**。既定 64 KB → 512 KB なのでピン留め RAM 圧迫リスクゼロ）。
- **Windows 11 で完全に無効（Linux ROCr/KFD 専用）**: `ROCR_VISIBLE_DEVICES`, `HSA_NO_SCRATCH_RECLAIM`, `HSA_ENABLE_SDMA`, `HSA_FORCE_FINE_GRAIN_PCIE`, `GPU_SINGLE_ALLOC_PERCENT`。また `hipMemPool` / `hipMallocAsync` は Strata 内で未使用（0 件）。

## 4. Zen 5 (`Ryzen 7 9700X`) AVX-512 + PCIe 4.0 x16 ハイブリッド監査

### 4.1 `STRATA_VERIFY_DEVICE_HITS=1` による `--pcie-frac` 強制ロックアウトと Roofline 最適曲線

`engine/src/program/generate.cpp:5581-5588` により、`w9_final` では `STRATA_VERIFY_DEVICE_HITS=1` が `o.pcie_frac = 0.0` を強制しており、128K/256K の大量ミスエキスパートが 100% CPU へ集中しています。

`UD-IQ3_S`（加重平均 `1,480 KiB/expert`）の Roofline 解析（DDR5-5600 実効 80 GB/s vs PCIe 4.0 x16 25 GB/s + RX 7800 XT 624 GB/s）により以下が導出されました。

- **単一エキスパート交差バッチサイズ**: **$b_e^* \approx 3.4$**（同一エキスパートに $b_e \ge 4$ トークンが重複する場合、PCIe+GPU が単独でも CPU を上回る）。
- **並列実行時のミス数閾値**: **$M^* = 3\text{ experts/group}$**（$M \le 2$ では CPU のみ最速）。
- **コンテキスト別推奨 `--pcie-frac` 曲線**:
  - **32K**（7,007 slots / 68.4%）: **`0.00`**（`DEVICE_HITS=1` 単独最速）
  - **128K**（6,153 slots / 60.1%）: **`0.15 – 0.20`**
  - **256K**（5,000 slots / 48.8%）: **`0.25 – 0.30`**
  - **512K**（~3,500–4,963 slots）: **`0.30 – 0.35`**

### 4.2 3 重オーバーラップと Zen 5 固有 SIMD・コア配置

- **`STRATA_VERIFY_DEVICE_HITS_HYBRID=1` + `STRATA_PCIE_HOT_TOKEN_FIRST=1`**: `cs_`（VRAM ヒットを `flagA` 待ち無しで即実行）、`copy_`（PAL SDMA で $b_e \ge 2$ 優先のミスをリング転送し、軽量デバイス書込カーネルで `m_flagB_` 更新して `hipLaunchHostFunc` 遅延 15–40 µs を排除）、CPU Pool（残りミスを AVX-512 並列実行）の 3 重オーバーラップを実現。
- **`STRATA_ZEN5_SIMD=1`**: `iq_avx512.cpp:183-199`（`IQ4_XS` の 128b/256b 挿入 3 段を `AVX512_VBMI` `vpermb` 一発展開へ）、`dot_avx512.cpp:1057`（未登録の `dot_iq4_nl_q8_0_zmm` と `dot_iq3_s_q8_K_x4` を追加）、`STRATA_KQ512_MIN=2`（`native_expert.cpp:663` の Xeon 向け既定 `8` を引き下げ decode 時の `Q4_K` 512-bit VNNI を解禁）。
- **9700X 単一 CCD スレッド配置**: 現行の 7 ワーカー + 1 ホスト（全 8 物理コア 20 ms スピン占有）を **6 ワーカー（Core 1–6）+ 1 ホスト（Core 0）+ Core 7 予備（WDDM/SDMA/非同期グラフ投入用）** とし、`STRATA_POOL_SPIN_US=2000` で SMT ジッタを解消。

## 5. 超長文コンテキスト（256K → 512K → 1M）KV / GDN 監査

### 5.1 隠れたコンテキスト比例 VRAM 浪費の特定

`q4_lite` は **30 GDN 層 + 10 QSA 層** であり、GDN 再帰状態は 30 層合計で **62.81 MiB 完全定数 $O(1)$** です（`session.cpp:38-41,61`）。一方、実測 32K → 128K → 256K のスロット減少（7,007 → 6,153 → 5,000）を 0.2% 誤差内で説明した犯人は以下でした。

1. **MTP 11 層目のフル KV + 未使用 `idx_pooled` 浪費**（`mtp.cpp:517`, `layer.cpp:743`）: `--kv-resident` 未使用時は `ring_cells` が無視され **1,185 B/tok** を全量確保（512K で **587 MiB**、1M で **1,180 MiB**）。
2. **FP32 `idx_pooled`（1,280 B/tok）と FP32 RoPE テーブル（256 B/tok）**（`layer.cpp:799-801`）: 512K で計 **768 MiB**、1M で **1,536 MiB**。
3. **512K/1M プリフィル時の `sel_scores` ピーク膨張**（`prefill.cpp:1596, 3770`）: `sel_batch=256` 固定のため 512K で 128 MiB、1M で 256 MiB となり、`qsa_set_bytes` が `gdn_set_bytes` (418 MiB) を超過してエキスパート借用を悪化させる。

### 5.2 コンテキスト別 VRAM 予算と推奨構成（WDDM 15,408 MiB 予算）

| KV 構成 | 32K Slots / Decode | 128K Slots / Decode | 256K Slots / Decode | 512K Slots / Decode | 1M Slots / Decode |
|---|---:|---:|---:|---:|---:|
| **① INT8 (現行 `w9_final`)** | **7,007** / 112.5 | **6,153** / 100.1 | **5,000** / 88.5 | 2,679 / ~68.7 | OOM (-2.72 GiB) |
| **② Hybrid S128+R4K INT8 + Bulk NVFP4 + MTP Ring + FP16 `idx`（厳格ゲート推奨）** | **7,134** / ~111.5 | **6,700** / ~105.1 | **6,121** / ~97.4 | **4,963** / **~84.2** | **2,647** / ~64.0 |
| **③ 参考: E8 Lattice K2V2 (`arXiv:2610.15384`, オンザフライ復号)** | 7,182 / ~112.0 | 6,844 / ~106.4 | 6,393 / ~99.7 | 5,490 / ~88.0 | 3,685 / ~70.0 |

**E8 Lattice 実装上の重要注意**: [arXiv:2610.15384](https://arxiv.org/abs/2610.15384) の 65,536 エントリ LUT 方式は、QSA の 2,048 トークン限定デコードでは LUT 事前計算（2.1M MAC）が直接内積（0.52M MAC）の 4 倍重く逆効果になるため、将来検討時はオンザフライ復号を採用する必要があります。

## 6. 無損失 Speculative Decoding 最前線監査（`ΔKLD = 0.0000`）

一次ソース照合により、`SuffixReplay`（[arXiv:2609.33477](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F2609.33477)）はハイブリッド線形 LLM 向け Prefix Caching であり、ゼロ VRAM の Suffix 系ドラフターの正規文献は [SuffixDecoding（arXiv:2411.04975）](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F2411.04975) / [SAM Decoding（arXiv:2411.10666）](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F2411.10666)、また [MoE-Spec（arXiv:2602.16052）](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F2602.16052) は Target Expert 削減で非可逆（`ΔKLD > 0`）であることを確定しました。

- **現行 `142cdfe` のギャップ**: 既存の `suffix_drafter.cpp` は 4-way Trigram ハッシュ表（128K–256K で即追い出し）、`controller.cpp` は死蔵コード、MTP パスに Lookup スキップなし、`STRATA_DF2_LOOKUP_SKIP` は HIP 既定 `0`。
- **Wave 11 完全無損失スタック**:
  1. **`SamDrafter`（$O(1)$ Suffix Automaton）**: 256K 文脈で CPU RAM 約 25 MB・VRAM **0 MB**、最長過去一致を数 µs で提案。
  2. **`CascadeRouter`（`SAM → DFlash 2 / MTP`）**: 強一致時に Neural Drafter Forward を完全スキップ（`STRATA_SPEC_PROB=1` ではドロー前に分岐確定し点質量 $q = \delta_d$ で検証して Conditioning Bias をゼロ化）。
  3. **`STRATA_ADAPTIVE_SPEC=1`**: 実測 `cache_hits` / `multi_misses` から動的ヒット率 $h_t$ と受理率 $\alpha_i$ を EMA 追跡し、HIP Graph スラッシングを防ぐヒステリシス（`min_dwell=8`, `margin=4%`）付きで最適 `spec_k` を自動選択（32K `ja`: `k=2`, `code`: `k=3–4`, SAM長一致: `k=6–7`; 256K `ja`: `k=1`, `code`: `k=2`）。

## 7. 全施策・相互作用コンフリクト監査マトリクス

| 組合せ | リスク種別 | 対策・適用ルール |
|---|---|---|
| `--resident-experts` + `--pcie-frac` + `--ple-row-cache` | 32 GB RAM ピン留め上限 | `STRATA_RESIDENT_SEAL_UNMAPPED=1` を併用し、Peak Sys RAM < 22 GiB に維持 |
| `STRATA_MTP_KV_RING=1` vs Wave 11 DFlash 2 | 予算二重計上防止 | MTP 利用モデル専用として隔離し、DFlash 2 予算には二重計上しない |
| `STRATA_FUSE_HITS=1` vs Wave 13 `DEVICE_HITS_HYBRID=1` | Verify 境界の排他 | Wave 10–12 は `STRATA_FUSE_HITS=1`、Wave 13 有効化時は明示的に相互排他 |
| `STRATA_WMMA_UNSLOTH=1` vs `V2=1` + LDS `[68]` 修正 | ディスパッチ遮蔽 | (1) 無修正 UNSLOTH, (2) `UNSLOTH=0, V2=1`, (3) `[68]` 修正 UNSLOTH の 3 者 A/B で決定 |
| `PAL_ALWAYS_RESIDENT=1` vs 512K/1M `sel_scores` | WDDM 即時 OOM | 512K/1M 検証前に `STRATA_QSA_SEL_BATCH=64` を必須前提化 |
| `STRATA_L2_PF=2` vs `STRATA_PF_HC_REGION=1` | 64 MB MALL 帯域競合 | 加算前提にせず A/B 実測で採否判定 |
| `--kv k8v4` / `STRATA_QSA_IDX_FP16=1` vs Bit-Exact ゲート | 誤差マスク防止 | Phase 1–3 の bit-exact 検証と分離し、個別に `ΔKLD ≤ 0.006` と Needle 3/3 で判定 |
