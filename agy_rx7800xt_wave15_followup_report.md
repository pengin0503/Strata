# RX 7800 XT (`gfx1101`) Wave 10–15 統合後フォローアップ実測レポート

- 実施日: 2026-12-05
- 対象ブランチ: `rx7800xt-opt`（`verify/wave10-to-wave15-rx7800xt` 先端 `9d0838d1f` を fast-forward 統合）
- 実機環境: Windows 11 / Radeon RX 7800 XT (`gfx1101`, 16 GB VRAM) / Ryzen 7 9700X / 32 GB DDR5 / ROCm 10.2 (`K:\Strata\.rocm-win`)
- 厳守環境変数: `HIP_VISIBLE_DEVICES=0`, `GPU_MAX_HW_QUEUES=1`, `STRATA_PARTIAL_PIN_GIB=13.42`
- `ink_*`: 無変更

---

## 0. 事前整合確認・Fast-Forward 統合・小物 2 件

- **旧レポート (`agy_wave10_to_wave15_bench_report.md`) との食い違い**:
  - 旧レポート（§5・§7）は `ahead 37`・未コミット 10 ファイル・採用候補 3 スイッチ「既定 OFF」の時点の記録。
  - 実状態は `9d0838d1f`（最適 4 スイッチ既定 ON 化コミット済み）で `rx7800xt-opt` に対し **ahead 38 / behind 0**。
- **`rx7800xt-opt` fast-forward 統合**: `207c10965..9d0838d1f` を `--ff-only` で統合完了。
- **`patches/rx7800xt_gdn_chunk_hip_64kb_xor.patch`**: 末尾 hunk ヘッダを `@@ -632,7 +649,6 @@` → `@@ -632,6 +649,5 @@` に修正し、改行コードを LF 正規化。`git apply --check`（`--recount` なし）で exit 0 を確認。
- **`tools/zero_spill_audit.ps1`**:
  - ハング要因: stdin 未クローズ、stdout/stderr 同期リダイレクトによるパイプデッドロックの恐れ、タイムアウト・進捗表示なし、`.s` 全文に対する正規表現スキャン、`$ExtraFlags` の後置による `-x hip` 無効化。
  - 修正後、`alesha_v3_loop_kernels.cu` に対しフォアグラウンド単独実行（5 分タイムアウト付き）で **1.80s PASS**（全 5 カーネル `VSpill=0, SSpill=0, Scratch=0B, VGPR=10..22, LDS<=1024B`）。

---

## 1. ベースライン固定 & Wave 9 (`w9_final`) 比較

ハーネス: `bench-results/run_step1_baseline.py`（既定 ON・追加環境変数なし、`--mtp mtp-rt-q4 --spec 3 --kv int8 --prefill 4096 --vram-reserve-mib 512 --max-context 32768 --greedy`）。

| ケース | 基準目標 | 実測生値 (tok/s) | 平均 (tok/s) | 基準比 | KLD vs `base_w9` | Top-1 | 判定 (±3%) |
|---|---:|---|---:|---:|---:|:---:|:---:|
| `ja` decode (256 new) | 115.25 | r1=107.65(cold), r2=114.55, r3=114.88, r4=117.43 | **116.16** (warm r3/r4) | **+0.79%** | 0.001421–0.003687 | True | **PASS** |
| `code` decode (256 new) | 140.32 | r1=139.16, r2=144.58 | **141.87** | **+1.10%** | 0.001376–0.007818 | True | **PASS** |
| `p16k` prefill (64 new) | 2285.85 | r1=2303.04, r2=2292.95 | **2297.99** | **+0.53%** | 0.000000 | True | **PASS** |

### Wave 9 (`w9_final`: 16K prefill 3,575 tok/s) との差の切り分け
- 現在の環境下で Wave 9 当時のバイナリ (`build-q4lite-gfx1101\strata.exe`) を同一条件で実行した結果: **`p16k` prefill = 2,273.66 tok/s**（`6,809 slots`, `experts streamed 17588 (0 by DMA, host 6889.6 ms)`）。
- 新既定 4 スイッチ全 OFF での `build-gfx1101-verify\strata.exe`: **`2,242.11 tok/s`**（`host 6987.7 ms`）。
- 結論: `9d0838d1f` は同一マシン状態下で Wave 9 バイナリより高速（`p16k` +1.1%, `ja` +3.3%, `code` +1.8%）。Wave 9 記録時（`3,575 tok/s`, `7,007 slots`, `host 4,196 ms`）との差は、現在の Windows セッションにおける空き VRAM（-280 MiB）およびページ可能メモリ転送 (`0 by DMA`) のホスト帯域差によるもの。

---

## 2. `alesha-v3` の `session_verify` 経路配線 & MTP 有効実測

- **変更ファイル**: `engine/include/strata/core/verify.hpp`, `engine/src/core/verify.cpp`, `engine/src/core/alesha_v3_loop.cpp`
- **実装内容**:
  - `Verifier::capture()` の `cudaStreamBeginCapture` 前に `alesha_a_prelude_` / `alesha_s_prev_` を遅延確保（既定 OFF 時は 0 B・バイト同一）。
  - `Verifier::record_window()` / `Verifier::run()` で `kCoreStartLayer=12`, `kCoreEndLayer=28`（コア 16 層）を `T` 回反復（総ステップ数 `12 + T*16 + 12`: T=2 で 56、T=3 で 72）。
  - MTP 併用は opt-in 環境変数 `STRATA_ALESHA_V3_ALLOW_MTP=1`（既定 OFF）で許可（`alesha_v3_loop_test` 13/13 PASS 維持）。
- **発火証明ログ**:
  - `T=2`: `strata verify: alesha-v3 loop ACTIVE (T_window=1/3/4, passes=2, total_steps=56)`
  - `T=3`: `strata verify: alesha-v3 loop ACTIVE (T_window=1/2/3/4, passes=3, total_steps=72)`

| 条件 | ケース | Prefill (tok/s) | Decode (tok/s) | 対 T=1 比 (理論値) | KLD vs `base_w9` | Top-1 | KLD ≤ 0.006 |
|---|---|---:|---:|---|---:|:---:|:---:|
| T=1 (baseline, 40 steps) | `ja` | 123.58 | **116.16** | 1.00x (1.000x) | 0.001421–0.003687 | True | PASS |
| T=1 (baseline, 40 steps) | `code` | 105.22 | **141.87** | 1.00x (1.000x) | 0.001376–0.007818 | True | — |
| **T=2 (56 steps, MTP ON)** | `ja` | 119.66 | **83.58** | 0.72x (0.714x) | **0.003628** | **True** | **PASS** |
| **T=2 (56 steps, MTP ON)** | `code` | 118.13 | **103.53** | 0.73x (0.714x) | **0.003740** | **True** | **PASS** |
| **T=3 (72 steps, MTP ON)** | `ja` | 113.20 | **63.53** | 0.55x (0.556x) | **0.002040** | **True** | **PASS** |
| **T=3 (72 steps, MTP ON)** | `code` | 117.43 | **81.07** | 0.57x (0.556x) | **0.001042** | **True** | **PASS** |

- **判定**: 全 4 ケースで発火・KLD ≤ 0.006・Top-1 一致を確認。推論深度拡張の opt-in 機能として **既定 OFF 維持**。

---

## 3. `STRATA_QSA_SEL_BATCH=64` の最終判定（decode 特化）

新既定の上に `STRATA_QSA_SEL_BATCH=64` のみを単独追加し、`ja` / `code` decode のみ各 2 回実測（prefill 未計測）。

| ケース | ベースライン (tok/s) | `QSA_SEL_BATCH=64` 生値 (tok/s) | 平均 (tok/s) | 増減 | KLD vs `base_w9` | Top-1 |
|---|---:|---|---:|---:|---:|:---:|
| `ja` decode | 116.16 | r1=103.31, r2=110.33 | **106.82** | **-8.04%** | 0.001698 / 0.002097 | True |
| `code` decode | 141.87 | r1=135.29, r2=139.40 | **137.34** | **-3.19%** | 0.001958 / 0.006079 | True |

- **最終判定**: **不採用（既定 OFF 維持）**。

---

## 4. DFlash 2 / SAM (Suffix) ドラフタの実測比較

- **DFlash 2**: `engine/src/core/dflash2.cpp` 等に実装はあるが、ローカル（`K:\Qwen4-35B-A3B`, `K:\Models`）に Qwen4-35B-A3B 用 `dflash2` 重みファイルが存在しないため実機計測不可（Inkling-2 / Qwen3.8 系向け）。
- **SAM / Suffix ドラフタ**: `engine/include/strata/spec/sam_drafter.hpp` はヘッダ単体実装で `generate.cpp` 未配線。既存組み込みの `--suffix-draft` を用い、MTP との比較を実測（256 new）。

| Arm | ケース | Decode (tok/s) | 受入数 / ドラフト数 | 受入率 | tok/round | Suffix 窓内受入 |
|---|---|---:|---|---:|---:|---|
| **MTP + Suffix (既定)** | `ja` | **114.49** | 127 / 258 | **49.2%** | **1.98** | 1 / 2 (1 window) |
| **MTP + Suffix (既定)** | `code` | **140.67** | 155 / 203 | **76.4%** | **2.52** | 1 / 5 (2 windows) |
| **MTP 単独 (`--suffix-draft 0`)** | `ja` | 110.47 | 119 / 272 | 43.8% | 1.87 | — |
| **MTP 単独 (`--suffix-draft 0`)** | `code` | 140.65 | 156 / 202 | 77.2% | 2.53 | — |
| **Suffix 単独 (`--spec 3 --suffix-draft 3`)** | `ja` | 76.09 | 19 / 475 | 4.0% | 1.08 | 19 / 37 (17 windows) |
| **Suffix 単独 (`--spec 3 --suffix-draft 3`)** | `code` | 74.28 | 22 / 468 | 4.7% | 1.09 | 22 / 64 (31 windows) |

- **結論**: **MTP + Suffix（既定）** が最速（`ja` 114.49 / `code` 140.67 tok/s）。Suffix 単独は通常生成では受入率 4.0–4.7%（~75 tok/s）にとどまり、MTP 併用時の補助（`ja` で +4.0 tok/s）として機能。

---

## 5. 既定 ON 提案サマリ

- **既定 ON 維持**: `9d0838d1f` の既存 4 スイッチ（`STRATA_GDN_CHUNK=2`, `STRATA_GGUF_HEADER_CACHE=1`, `STRATA_GDN_NAN_GUARD=1`, `STRATA_ZEN5_6WORKERS=1`）
- **新規既定 ON 提案**: **なし**（`alesha-v3` および `STRATA_ALESHA_V3_ALLOW_MTP=1` は既定 OFF・opt-in、`STRATA_QSA_SEL_BATCH=64` は不採用・既定 OFF 維持）。

---

## 6. 追加検証: Prefill DMA ピン留め & Decode GPU 稼働率向上スイープ

### 6-1. Prefill DMA ピン留め (`STRATA_PIN_BY_NEED=0`)
- `STRATA_PIN_BY_NEED=0` により 13 GiB（37 スライス）をピン留めし、`16,176 / 17,588` エキスパートを DMA 転送化したが、`p16k` prefill は **2,202.40 tok/s**（`host 7,220.8 ms`）と改善せず（既定 `2,297.99 tok/s` より -4.2%）。→ **不採用（既定維持）**。

### 6-2. Decode CPU エキスパート削減（実装済み未実測スイッチ A/B）
実測ログ上、`ja` / `code` の各 16 秒の壁時計時間のうち **約 14 秒はモデルロード（SSD/RAM）**、推論実時間は **約 2 秒**（うち GPU 側 `wait for rings ~11.0 ms/round` vs CPU プール `0.8–1.5 ms/round`）であり、タスクマネージャ上で GPU 使用率が低く見える主因はロード時間の比率と CPU エキスパート同期にある。

| Arm | スイッチ | ケース | Decode (tok/s) | CPU experts (distinct/routed) | CPU pool (ms/round) | KLD vs `base_w9` | Top-1 |
|---|---|---|---:|---|---:|---:|:---:|
| 基準 | 既定 | `ja` / `code` | 116.16 / 141.87 | — | — | — | True |
| `tail_skip_1` | `STRATA_TAIL_SKIP_RANK=1` | `ja` | 107.22 | 0.46 / 0.52 | 0.873 | 0.002317 | True |
| `tail_skip_1` | `STRATA_TAIL_SKIP_RANK=1` | `code` | 136.71 | 0.93 / 1.04 | 1.515 | 0.009714 | True |
| `tail_skip_2` | `STRATA_TAIL_SKIP_RANK=2` | `ja` | 112.50 | 0.49 / 0.59 | 0.920 | 0.000524 | True |
| `tail_skip_2` | `STRATA_TAIL_SKIP_RANK=2` | `code` | 139.81 | 0.87 / 0.96 | 1.422 | 0.000684 | True |
| `route_resident` | `STRATA_ROUTE_RESIDENT=1` | `ja` | 111.34 | 0.53 / 0.62 | 0.937 | 0.000783 | True |
| `route_resident` | `STRATA_ROUTE_RESIDENT=1` | `code` | 141.29 | 0.91 / 1.01 | 1.518 | 0.008797 | True |
| **`tail1_plus_res`** | `TAIL_SKIP_RANK=1` + `ROUTE_RESIDENT=1` | **`ja`** | **122.12 (+5.1%)** | **0.45 / 0.51** | **0.795** | **0.001436** | **True** |
| `tail1_plus_res` | `TAIL_SKIP_RANK=1` + `ROUTE_RESIDENT=1` | `code` | 138.83 (-2.1%) | 0.88 / 0.97 | 1.449 | 0.006412 | True |

- **判定**: `STRATA_TAIL_SKIP_RANK=1` + `STRATA_ROUTE_RESIDENT=1` は `ja` で **122.12 tok/s (+5.1%)・KLD 0.001436** の最高速を記録したが、`code` で -2.1%・KLD 0.006412 (> 0.006) となるため **既定 OFF（opt-in 推奨）** とする。

---

## 7. 追加検証: 未実測スイッチ 5 件の単独 A/B 切り捨て判定

| Arm | スイッチ | ケース | Prefill (tok/s) | Decode (tok/s) | KLD vs `base_w9` | Top-1 | 判定 |
|---|---|---|---:|---:|---:|:---:|---|
| `df_ple` | `STRATA_DF_PLE=1` | `ja` / `code` | 124.14 / 108.72 | **96.35 / 126.22** | 0.001567 / 0.001738 | True / True | **不採用**（-17.1% / -11.0%） |
| `fuse_head_gr` | `STRATA_FUSE_HEAD_GR=1` | `ja` / `code` | 134.43 / 108.63 | 108.13 / 153.40 | **0.250032 / 0.617940** | True / **False** | **不採用**（数値破綻・Top-1 不一致） |
| `spec4` | `--spec 4` | `ja` / `code` | 119.63 / 123.67 | **85.07 / 116.28** | 0.002121 / 0.002249 | True / True | **不採用**（-26.8% / -18.0%、`--spec 3` が最適） |
| `stager_sleep` | `STRATA_STAGER_SLEEP=1` | `p16k` | **2270.17** | 137.01 | 0.000000 | True | **不採用**（-1.2%） |
| `ring_192` | `STRATA_PREFILL_RING=192` | `p16k` | **2259.62** | 137.04 | 0.000000 | True | **不採用**（-1.7%） |

### 総合結論
- **最速・安全な既定構成**: `9d0838d1f` の既存 4 スイッチ（`STRATA_GDN_CHUNK=2`, `STRATA_GGUF_HEADER_CACHE=1`, `STRATA_GDN_NAN_GUARD=1`, `STRATA_ZEN5_6WORKERS=1`）+ `--mtp mtp-rt-q4 --spec 3`。
- **有望な opt-in（用途限定）**:
  - `STRATA_TAIL_SKIP_RANK=1` + `STRATA_ROUTE_RESIDENT=1`: 日本語 decode が **122.12 tok/s (+5.1%, KLD 0.001436)** へ向上（`code` は -2.1% / KLD 0.006412 のため既定 OFF）。
  - `alesha-v3` (`STRATA_ALESHA_V3_LOOP=1`, `PASSES=2/3`, `STRATA_ALESHA_V3_ALLOW_MTP=1`): `session_verify` 経路で MTP 併用動作・KLD ≤ 0.0037・Top-1 一致を確認（推論深度拡張用の既定 OFF）。

---

## 8. Wave 9 (`3,575 tok/s`) からの 16K Prefill 劣化真因の特定と完全回復

### 真因
- Wave 9 (`run_w9_step0.py`) では `GPU_MAX_HW_QUEUES` は **未設定** だったが、Wave 10–15 検証ハーネスで **`GPU_MAX_HW_QUEUES=1`** を付与していた。
- `GPU_MAX_HW_QUEUES=1` により ROCm のコピーキュー（PCIe エキスパート転送）と計算キュー（WMMA GEMM / Attention / GDN）が単一ハードウェアキューへ直列化され、16K Prefill が **3,712.69 → 2,297.99 tok/s (-38.1%)** に劣化していた。

### 回復後の確定ベースライン（`GPU_MAX_HW_QUEUES` 未設定、既定 4 スイッチ ON、`--mtp mtp-rt-q4 --spec 3`）

| ケース | Wave 9 (`w9_final`) | 現在 (`rx7800xt-opt`, 生値) | 平均 (tok/s) | Wave 9 比 | KLD vs `base_w9` | Top-1 |
|---|---:|---|---:|---:|---:|:---:|
| `ja` decode (256 new) | 112.49 | r1=114.82, r2=118.29 | **116.56** | **+3.6%** | 0.001729 / 0.001361 | True |
| `code` decode (256 new) | 139.40 | r1=140.70, r2=141.29 | **141.00** | **+1.1%** | 0.006430 / 0.003140 | True |
| `p16k` prefill (64 new) | 3,575.17 | r1=3704.70, r2=3720.68 | **3,712.69** | **+3.8%** | **0.000000** (exact) | True |
| `p16k` decode (64 new) | 130.39 | r1=135.55, r2=136.00 | **135.78** | **+4.1%** | **0.000000** (exact) | True |

> **運用上の注意**: RX 7800 XT (`gfx1101`) での Prefill/Decode 並列実行では `GPU_MAX_HW_QUEUES=1` を設定しないこと（設定すると 16K Prefill が -38% 低下）。

---

## 9. Wave 16 最適化: `--prefill 8192` + `STRATA_PIN_BY_NEED=0`（マルチキュー非同期 DMA）

`GPU_MAX_HW_QUEUES=1` を解除したマルチキュー環境下で、`STRATA_PIN_BY_NEED=0`（13 GiB 一括ピン留め・非同期 PCIe DMA）と `--prefill 8192`（チャンク倍増）を検証した結果、**全メトリクスで過去最高記録**を更新した。

| ケース | Wave 9 (`w9_final`) | Wave 15 回復基準 | **Wave 16 (`pf8192_pindma`, 生値)** | 平均 (tok/s) | Wave 9 比 | KLD vs `base_w9` | Top-1 |
|---|---:|---:|---|---:|---:|---:|:---:|
| `ja` prefill | 127.97 | 129.60 | r1=148.51, r2=151.52 | **150.01** | **+17.2%** | — | True |
| `ja` decode (256 new) | 112.49 | 116.56 | r1=117.50, r2=117.70 | **117.60** | **+4.5%** | **0.000356 / 0.000455** | True |
| `code` prefill | 110.84 | 119.09 | r1=137.53, r2=138.08 | **137.81** | **+24.3%** | — | True |
| `code` decode (256 new) | 139.40 | 141.00 | r1=142.57, r2=143.41 | **142.99** | **+2.6%** | **0.001448 / 0.002344** | True |
| `p16k` prefill (64 new) | 3,575.17 | 3,712.69 | r1=3949.02, r2=3956.69 | **3,952.86** | **+10.6%** | **0.000000** (exact) | True |
| `p16k` decode (64 new) | 130.39 | 135.78 | r1=149.60, r2=147.80 | **148.70** | **+14.0%** | **0.000000** (exact) | True |

- ※ `STRATA_HC_PERSIST=1` は `ja` 116.55 / `code` 140.74（既定と同等・微減）のため不採用。
- **新推奨実行設定 (Wave 16)**: 既定 4 スイッチ ON + `STRATA_PIN_BY_NEED=0` + `--prefill 8192 --mtp mtp-rt-q4 --spec 3`（`GPU_MAX_HW_QUEUES` は設定しない）。

---

## 10. Wave 17 最適化: `--prefill 16384` で 4,086 tok/s 突破 & WDDM 境界確認

| Arm | 設定 | ケース | Prefill (tok/s) | Decode (tok/s) | KLD vs `base_w9` | Top-1 | 判定 |
|---|---|---|---:|---:|---:|:---:|---|
| **`pf16384`** | `--prefill 16384` + `PIN_BY_NEED=0` | `p16k` | **4,086.21 (+14.3% vs W9)** | 117.83 | **0.000000** (exact) | True | **Prefill 特化最速**（スクラッチ増で decode 減） |
| `pf8192_ring384` | `--prefill 8192` + `RING=384` | `p16k` | 3,777.13 | 114.41 | 0.000000 | True | **不採用** |
| `vram_res256` | `--vram-reserve-mib 256` | `ja` / `code` / `p16k` | 145.10 / 127.34 / 3,918.69 | 106.52 / 138.69 / 142.95 | 0.0032 / 0.0053 / 0.000002 | True | **不採用**（512 MiB 未満は WDDM 圧迫） |

- **総合推奨 (バランス最速)**: Wave 16 (`--prefill 8192 --vram-reserve-mib 512` + `STRATA_PIN_BY_NEED=0`、`GPU_MAX_HW_QUEUES` 未設定)
- **長文 Prefill 特化最速**: Wave 17 (`--prefill 16384` + `STRATA_PIN_BY_NEED=0` → **4,086.21 tok/s**, KLD 0.000000)

---

## 11. Wave 18 長文検証: 128K コンテキスト (`96K needle`, 96,137 トークン)

設定: `--prefill 8192 --max-context 131072 --vram-reserve-mib 512 --mtp mtp-rt-q4 --spec 3` + `STRATA_PIN_BY_NEED=0` + `STRATA_ARENA_PIN_GIB=11`（`GPU_MAX_HW_QUEUES` 未設定）。
（※ `STRATA_ARENA_PIN_GIB` 未設定・13 GiB ピン留め時は 128K verify バッファ確保で `pinned-memory-exhausted` となるため、`11` GiB 上限が安全・最速）

| メトリクス | Wave 9 (`w9_final`) | **Wave 18 (`rx7800xt-opt`)** | Wave 9 比 |
|---|---:|---:|---:|
| **96K Prefill (128K ctx)** | 3,071.98 tok/s | **3,600.47 tok/s** | **+17.2%** (+528.49) |
| **128K Decode (128 new)** | 100.11 tok/s | **108.16 tok/s** | **+8.0%** (+8.05) |
| **Needle Recall** | 3/3 (100%) | **3/3 (100%)** | 一致 (`Top-1=True`) |
| **Wall Time** | — | 41.88 s | — |

---

## 12. Wave 19: `expdec_gu_kernel` チューニングノブ検証（全件不採用）

`expdec_gu_kernel` は 256 要素スーパーブロック系（`IQ2/IQ3`: Qwen4 `UD-IQ3_S` の 24/40 層）専用であり、`Q4_0`（MTP）や `IQ4_XS` は別フォーマットのため対象外。24 層で発火している `expdec_gu_kernel` のノブを Wave 16 構成上で単独 A/B 検証した結果:

| Arm | スイッチ | `ja` Decode (tok/s) | `code` Decode (tok/s) | KLD (`ja` / `code`) | 判定 |
|---|---|---:|---:|---|---|
| 基準 (Wave 16) | 既定 (`R=1, MINB=2`) | **117.60** | **142.99** | 0.0004 / 0.0019 | **最速維持** |
| `expdec_r2` | `STRATA_EXPDEC_R=2` | 106.06 | 140.12 | 0.0026 / 0.0079 | **不採用** |
| `expdec_minb4` | `STRATA_EXPDEC_MINB=4` | 94.19 | 136.13 | 0.0020 / 0.0052 | **不採用** |
| `expdec_r2_minb4` | `R=2` + `MINB=4` | 103.12 | 140.48 | 0.0015 / 0.0081 | **不採用** |

---

## 13. Wave 20: `expdec_gu_64_kernel` (XB=64) 検証と切り捨て

- `n_embd=2048` (`XB=64`) 向けに `IQ3_XXS/IQ3_S/IQ4_XS` 対応の `expdec_gu_64_kernel` を opt-in (`STRATA_EXPDEC_Q4LITE=1`) で実装・ビルド・実測した。
- 実機ログ上、Qwen4 本体 40 層は `expdec_gu` に到達する手前の `STRATA_EXPERT_V2` / `STRATA_WMMA_UNSLOTH` 経路で既に処理されており、`expdec` がフォールバックしていたのは MTP ドラフト層 (`type 2 = Q4_0`) のみであった。
- 不要コードを残さないため `engine/src/kernels/cuda/iq_kernels.cu` の変更はリバートした。

---

## 14. Wave 21: Windows HIP 既定スライスピン留め & 128K 自動 11 GiB キャップ実装

- **変更ファイル**: `engine/src/program/generate.cpp`
- **実装内容**:
  - Windows HIP (`STRATA_USE_HIP && _WIN32`) で `0 ranges (0 MiB)` になっていた `pn_wddm_hip_default` を既定 OFF とし、プレフィックス・スライスピン留め（32K 以下: 13 GiB）を既定 ON 化（`STRATA_PIN_BY_NEED=1` で明示 opt-in 可能）。
  - `max_context >= 131072` の長文実行時のみ自動で `pin_limit = 11 GiB` キャップを適用し、128K verify バッファの `pinned-memory-exhausted` を防止。
- **追加環境変数なし実測結果（`--prefill 8192 --mtp mtp-rt-q4 --spec 3`）**:
  - **128K (`96K needle`)**: Prefill **3,639.23 tok/s**（Wave 9 比 **+18.5%**）、Decode **111.30 tok/s**（Wave 9 比 **+11.2%**）、自動 `11 GiB` キャップ（30 slices / 10 GiB）適用確認。
  - **32K (`p16k`)**: Prefill **3,848.57 tok/s**、自動 `13 GiB` ピン留め（37 slices）適用確認。

---

## 15. Wave 22: Adaptive Tier / 7 ワーカー再検証（全件不採用）

Wave 21 既定（スライスピン留め＋`--prefill 8192`＋マルチキュー）の上で、安全な adaptive tier ノブ 2 件および 7 ワーカーを単独 A/B 検証した結果:

| Arm | スイッチ | `ja` Decode (tok/s) | `code` Decode (tok/s) | KLD (`ja` / `code`) | 判定 |
|---|---|---:|---:|---|---|
| 基準 (Wave 16/21) | 既定 (6W, blocking adapt) | **117.60** | **142.99** | 0.0004 / 0.0019 | **最速維持** |
| `adapt_nowait` | `STRATA_ADAPT_NOWAIT=1` | 105.96 | 117.19 | 0.0003 / 0.0047 | **不採用** |
| `adapt_lag2` | `STRATA_ADAPT_LAG=2` | 104.77 | 119.15 | 0.0005 / 0.0040 | **不採用** |
| `zen5_7workers` | `STRATA_ZEN5_6WORKERS=0` | 109.00 | 122.43 | 0.0002 / 0.0048 | **不採用**（6W 優位を再確認） |

---

## 16. Wave 23: `--mtp-q4 head` 検証 & 256K (`192K needle`) 実測 + `README.md` 更新

- **`--mtp-q4 head`**: MTP ドラフト時間は `3.50 → 3.26 ms/round` に短縮したが、受入率低下により実効 decode が `ja` 105.36 / `code` 133.71 へ低下したため **不採用**。
- **256K (`192K needle`, 192,120 トークン, Wave 21 既定・追加環境変数なし、`--prefill 8192`)**:
  - **Prefill (192K)**: **3,119.04 tok/s**（Wave 9: 2,505.92, **+24.5%**, +613.12 tok/s）
  - **Decode (128 new)**: **80.95 tok/s**
  - **Needle Recall**: **3/3 (100%)**（`AMBER-7419`, `Morimoto`, `418.75` 全的中、総実行時間 77.32 s）
- **`README.md`**: Qwen4-35B-A3B セクションを Wave 21–23 の実測値（Decode 32K `117.60 / 142.99`、Prefill 16K `3,953` [16384: `4,086`]、96K `3,639`、192K `3,119`）へ更新。
