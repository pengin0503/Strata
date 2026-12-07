# strata-RX7800XT — AMD Radeon RX 7800 XT (gfx1101) 専用フォーク

> **個人用フォーク（非汎用リリース）**: 下記の特定ハードウェア構成（16 GB VRAM / 32 GB RAM）向けに最適化した [Niko1221/Strata](https://github.com/Niko1221/Strata) のフォークです。他環境での動作は保証しません。

| 項目 | ターゲット環境 |
|---|---|
| GPU | AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs / 30 WGPs, Wave32, 16 GB VRAM, 64 MiB MALL) |
| CPU | AMD Ryzen 7 9700X (8C / 16T, Zen 5, AVX-512) |
| RAM | 32 GB DDR5-5600 |
| OS | **Linux Bare-Metal (ROCm 10.2 / KFD 推奨)** / Windows 11 (ROCm 10.2) |

## 1. Official Stack（公式ターゲット構成）

| コンポーネント | 採用アーティファクト | 仕様・役割 |
|---|---|---|
| **ベースモデル** | [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) **`IQ3_XXS`** | 3.25 bpw / 15.54 GB（内蔵 `blk.40` `Q4_K` MTP `--spec 3`、99.6% タスク精度、重み厳密 0-SSD） |
| **n-gram (PLE) テーブル** | **`Q5_1`** (`Qwen4-35B-A3B-engram-Q5_1.gguf_file`) | 15.36 GB（14.31 GiB）、Gold 基準 ΔKLD `+0.0006` vs BF16（`PleFormat::Q5_1` ネイティブ対応）。4-bit PLE は非推奨。 |
| **日本語出力安定化（推奨・0 ms）** | [`executionakata/Qwen4-35B-A3B-ja-kit`](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit) (`v0.4.0`) | `strata/output-head-ja-cond-a20-q6_k.gguf`（397.85 MiB、code KL `0.00097` Gold 級）を `--stream-token --native-head-gguf` で適用。 |
| **日本語・多言語 LoRA（任意）** | [`LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) (v3.0 Rank-37) | `tools/convert_lmhead_lora.py` で `.lhl` 化し `STRATA_LM_HEAD_LORA_PATH` で適用。 |

**サンプリング注意事項**: `presence_penalty=0.0` 必須。ゼロ化ヘッド使用時は `top_k <= 40`（推奨 `20`）または `min_p >= 0.01`（推奨 `0.05`）を維持してください。

## 2. Linux Bare-Metal (ROCm 10.2 / KFD) 最適起動 & 移行ゲイン

| 項目 | Windows 11 (WDDM) | Linux Bare-Metal (KFD) | 効果 |
|---|---|---|---|
| 実効 VRAM（iGPU 画面出力時） | `~13.8〜14.5 GiB` | **`~15.4〜15.6 GiB`** | **+1.0〜1.8 GiB 回収** |
| エキスパートキャッシュヒット率 | `97〜98%`（Anti-Sawtooth 後） | **`99.0〜100%`**（4K〜32K） | ホスト退避ほぼゼロ化 |
| HIP Graph (`STRATA_HIP_GRAPH`) | `0`（必須） | **`1`**（KFD AQL doorbell） | **+12%〜25% Decode 高速化** |
| 32 GB RAM での `Q5_1` PLE | `VirtualLock` 1453 制限あり | `mlock` + 2 MiB Hugepages 可 | PLE 参照 **15〜30% 高速化** |

```bash
# Ubuntu 24.04.5 LTS + ROCm 10.2.0 (gfx1101) — ビルド＆A/B 実行
chmod +x tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh
./tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh --build --ple-mode Q5_1 --preset LinuxFull --use-full-ram-ple
```

## 3. Bare-Metal Ubuntu 24.04.5 LTS + ROCm 10.2.0 + Antigravity (`agy`) Quick-Start

**主ターゲット `256K VRAM-Fast`（15.5 GiB VRAM 常駐・厳密 0-SSD）＋拡張ターゲット `512K Zero-SSD`（Host-RAM KV オフロード・20.3 GiB / 32 GB RAM）** を、Ubuntu 24.04.5 LTS + ROCm 10.2.0 環境へ最短で構築・検証・サービング起動するためのターンキー手順です。BIOS チェックリスト・Exact Acceptance Gates・`agy` ハンドオフ指示文の詳細は [`docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md`](docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md) を参照してください。

### 3.1 4-Step ターンキー導入・検証・起動

```bash
# 1) OS / ROCm 10.2.0 / render・video グループ / memlock unlimited 構築（実行後、再ログイン推奨）
chmod +x tools/*.sh
./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh

# 2) 公式スタック取得（IQ3_XXS + Q5_1 PLE + ja-kit を /models 配下へ配置）
./tools/DOWNLOAD-QWEN4-STACK-LINUX.sh

# 3) Antigravity (`agy`) 1コマンド自動検証（6 ステージ + Stage 05b_kld_gate）
./tools/AGY-VERIFY-RX7800XT-LINUX.sh --dry-run
./tools/AGY-VERIFY-RX7800XT-LINUX.sh

# 4) サービング起動（主: 256k-coding / 拡張: 512k-zero-ssd / 日本語: japanese-chat / 比較: baseline）
./tools/SERVE-RX7800XT-LINUX.sh 256k-coding
./tools/SERVE-RX7800XT-LINUX.sh 512k-zero-ssd
./tools/SERVE-RX7800XT-LINUX.sh japanese-chat
./tools/SERVE-RX7800XT-LINUX.sh baseline
```

- **Stage `05b_kld_gate`（自動 KLD ゲート）**: `tools/AGY-VERIFY-RX7800XT-LINUX.sh` 内で `tools/verify_kld_gate.py` を自動実行し、固定ベースライン `base_w9`（自動リベース厳禁）に対して **Gold `ΔKLD <= 0.001`** / **Silver `<= 0.005`** / **`> 0.005` 即 REJECT** を判定します。
- **環境ハイジーン**: ネイティブ `gfx1101` 運用のため `HSA_OVERRIDE_GFX_VERSION` と `GPU_MAX_HW_QUEUES` は必ず未設定を維持してください。

### 3.2 ターンキースクリプト・ランブック一覧

| ファイル | 対象 OS | 役割・主な用途 |
|---|---|---|
| `tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh` | Linux | Ubuntu 24.04.5 LTS + ROCm 10.2.0 (`gfx1101`)、依存パッケージ、`render`/`video` 権限、`memlock unlimited` 一括構築 |
| `tools/DOWNLOAD-QWEN4-STACK-LINUX.sh` | Linux | `Qwen4-35B-A3B-GSQ-RCO` (`IQ3_XXS`)・`Q5_1` PLE・`ja-kit` ヘッドを標準 `/models` 構成へ取得 |
| `tools/AGY-VERIFY-RX7800XT-LINUX.sh` | Linux | `agy` 向け 6 ステージ自動検証（Preflight → ビルド → `ctest` → hipBLASLt → 長文脈ベンチ → Stage `05b_kld_gate` via `tools/verify_kld_gate.py` → MD/JSON レポート） |
| `tools/SERVE-RX7800XT-LINUX.sh` | Linux | プリセット別サービング起動（`256k-coding` 主ターゲット / `512k-zero-ssd` 拡張ターゲット / `japanese-chat` / `baseline`） |
| `tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh` | Linux | `IQ3_XXS` + `Q5_1` PLE ビルド＆プリセット A/B 計測（`LinuxFull` / `256k_vram_fast` / `512k_zero_ssd`） |
| `tools/BENCH-LONGCTX-RX7800XT-LINUX.sh` | Linux | 32K〜512K 長文脈（Coding/NIAH・日本語）＋固定 `base_w9` KLD ゲート付きマトリクス計測（`--fail-on-reject`） |
| `tools/TUNE-HIPBLASLT-GFX1101-LINUX.sh` | Linux | `gfx1101` 専用 hipBLASLt チューニングテーブル生成（`gfx1101-hipblaslt-100500.txt`、プリフィル `+30〜80%`） |
| `tools/BENCH-GSQ-RCO-IQ3XXS-WIN11.ps1` | Win11 | Windows 11 ROCm 10.2 安全不変条件付き A/B ベンチ＆KLD ダンプ（`ABMatrix` / `Win11Full`） |
| [`docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md`](docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md) | Linux | BIOS 設定、`agy` ハンドオフ指示文、KLD / 0-SSD / 256K・512K 合否基準（Exact Acceptance Gates） |

## 4. 256K VRAM-Fast & 512K Zero-SSD 長文脈運用ガイド（Linux 15.5 GiB VRAM / 32 GB RAM）

Qwen4-35B-A3B（40 層 = 30 GDN + 10 QSA、2 KV heads、`head_dim=256`）のハイブリッド `K8V4`（`816 B/cell/layer` = `8,160 B/tok`）と `Q5_1` PLE（14.31 GiB）を組み合わせることで、**16 GB VRAM / 32 GB RAM のまま NVMe スワップ一切なし（厳密 0-SSD）**で 256K 全量 VRAM-Fast および 512K Host-RAM KV オフロード運用が可能です。

### 4.1 プリセット実行コマンド

```bash
# 256K VRAM-Fast（全量 256K K8V4 KV を Linux 15.5 GiB VRAM に常駐 + RAM PLE 0-SSD）
./tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh --ple-mode Q5_1 --preset 256k_vram_fast

# 512K Zero-SSD（32K VRAM アクティブ窓 + 512K K8V4 KV を Host RAM にオフロード、20.3 GiB / 32 GB RAM・0-SSD）
./tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh --ple-mode Q5_1 --preset 512k_zero_ssd
```

- **`256k_vram_fast` 主要スイッチ**: `STRATA_HIP_SAFE_CAP_MIB=15872`（15.5 GiB）、`--kv k8v4`、`STRATA_KV_ROT=1`（Hadamard 回転）、`STRATA_PF_VRAM_CAP_MIB=2048`、`STRATA_GDN_MMA=1`、`STRATA_QWEN4_SUBWARP=1`、`STRATA_QWEN4_DRAFT_HEAD2=1`、`--think-temp 0.9 --answer-temp 0.6`、`--ple-io ram`（`STRATA_PLE_RAM_NOPIN=1` + `STRATA_STRICT_ZERO_SSD=1`）。
- **`512k_zero_ssd` 追加スイッチ**: 上記に加え `--max-context 524288 --kv-resident 32768` で 512K KV（3.98 GiB）を Host RAM にオフロードし、VRAM 側の KV 窓を 255 MiB（0.25 GiB）へ圧縮してエキスパートキャッシュヒット率を維持します。

### 4.2 正確なメモリバジェット表（GSQ-RCO `IQ3_XXS` + `Q5_1` PLE + `K8V4`）

| コンポーネント | `256k_vram_fast` (262,144 tok) | `512k_zero_ssd` (524,288 tok) | 算出根拠・備考 |
|---|---:|---:|---|
| **VRAM: Dense / Shared / Embd / Head / MTP** | `2.05 GiB` | `2.05 GiB` | 常駐重み（`blk.40` `Q4_K` MTP 含む；ja-kit 併用時は `+0.39 GiB`） |
| **VRAM: K8V4 KV キャッシュ** | **`1.99 GiB`** (`2,040 MiB`) | **`0.25 GiB`** (`255 MiB`) | `816 B/cell × 10 QSA 層`（256K 全量 VRAM / 512K は `--kv-resident 32768` 窓） |
| **VRAM: QSA Indexer + GDN 状態** | `0.35 GiB` (`352 MiB`) | `0.66 GiB` (`672 MiB`) | FP32 Indexer `512 B/4-tok block × 10 層`（`320` / `640 MiB`）+ 30 GDN 状態 `32 MiB` |
| **VRAM: Prefill / HIP Graph 作業領域** | `≤ 2.00 GiB`（Decode `~0.40 GiB`） | `≤ 2.00 GiB`（Decode `~0.40 GiB`） | `STRATA_PF_VRAM_CAP_MIB=2048` でプリフィル上限を厳格固定 |
| **VRAM: Routed Expert キャッシュ** | **`9.11 GiB`**（Decode 時最大 `10.71 GiB`） | **`10.54 GiB`**（Decode 時最大 `12.14 GiB`） | 全 12.42 GiB 中 `73〜86%`（256K）/ `85〜97%`（512K）を VRAM 常駐 |
| **VRAM 合計（Linux 実効上限 `15.50 GiB`）** | **`15.50 GiB`** (`≤ 15,872 MiB`) | **`15.50 GiB`** (`≤ 15,872 MiB`) | `--vram-reserve-mib 512` 準拠・OOM ゼロ |
| **Host RAM: `Q5_1` PLE テーブル** | `14.31 GiB` (`15.36 GB`) | `14.31 GiB` (`15.36 GB`) | `--ple-io ram` + `STRATA_PLE_RAM_NOPIN=1`（SSD 読込ゼロ） |
| **Host RAM: K8V4 KV オフロード** | `0.00 GiB` | **`3.98 GiB`** (`4,080 MiB`) | 512K 全量 `524,288 × 816 B × 10 層`（非ピン留めページ可能 RAM） |
| **Host RAM: Expert Spillover + ランタイム** | `~2.20〜3.80 GiB` | **`~2.01 GiB`**（Spill `~1.50` + DMA/RT `~0.51`） | `STRATA_HOST_EXPERT_SPILLOVER_ONLY=1` により溢れ分のみ保持 |
| **Host RAM 合計（32.0 GiB DDR5）** | **`~16.5〜18.1 GiB`**（残 `~13.9〜15.5 GiB`） | **`20.30 GiB`**（残 **`11.70 GiB`**） | **厳密 0-SSD**（NVMe スワップ / ページフォールト退避ゼロ） |

## 5. Windows 11 (ROCm 10.2) ハード不変条件 & ベンチマーク

- **必須不変条件**: `GPU_MAX_HW_QUEUES` 未設定、`STRATA_HIP_GRAPH=0`、`STRATA_HIP_SAFE_CAP_MIB=14848`、`STRATA_WDDM_MARGIN_MIB=1024`（または `STRATA_WDDM_ANTI_SAWTOOTH=1`）、`STRATA_PREFILL_CPU_SHARE=0`、`STRATA_PLE_AUTO_RAM=0`、`STRATA_ARENA_RAM_FALLBACK=0`。
- 一括 A/B 検証: `tools/BENCH-GSQ-RCO-IQ3XXS-WIN11.ps1 -PleMode Q5_1 -Preset ABMatrix`

## 6. Complete Opt-In Flag Reference（全デフォルト OFF・ΔKLD = 0）

| 環境変数 / CMake / CLI | 対象 OS | 機能概要 |
|---|---|---|
| `STRATA_WDDM_ANTI_SAWTOOTH` | **Win11 専用** | 単一マージン `768 MiB` + `WddmDxgiReclaimTracker` で `~1.75 GiB` VRAM 回収 |
| `STRATA_PLE_Q5_1_SIMD` | Win / Linux | Zen 5 AVX-512F / AVX2 `Q5_1` PLE 逆量子化 |
| `STRATA_HOST_EXPERT_SPILLOVER_ONLY` | Win / Linux | VRAM 溢れ分のみホスト側へ保持（32 GB RAM 節約） |
| `STRATA_EXP8_DYN_LDS_NT` | Win / Linux | 単一トークン decode 時の動的 LDS チャンク幅縮小（LDS 1/4 化） |
| `STRATA_RDNA_Q6K_V2` | Win / Linux | RDNA3 Wave32 向け 64-bit VDR=2 `Q6_K` LM Head MMVQ |
| `STRATA_I8_IQ_DOWN` | Win / Linux | i-quant down 射影（`IQ3_XXS` 等）の int8 プリフィルカーネル化 |
| `STRATA_NATIVE_ROUTER_256` | Win / Linux | 256×8 バッチ化ネイティブルーター（`-240` launches/step @ `T=4`） |
| `STRATA_GDN_MMA` | Win / Linux | Wave32 BF16→FP32 16×16×16 WMMA チャンク化 GDN プリフィル |
| `STRATA_KV_ROT` | Win / Linux | `K8V4` / `INT8` KV キャッシュへの Hadamard 回転適用 |
| `STRATA_PF_VRAM_CAP_MIB` | Win / Linux | プリフィル作業領域の VRAM 上限キャップ（例: `2048` MiB） |
| `STRATA_QWEN4_SUBWARP` | Win / Linux | Qwen4 向けサブワープ分割カーネル最適化 |
| `STRATA_QWEN4_DRAFT_HEAD2` | Win / Linux | Qwen4 MTP ドラフトヘッド 2-way 最適化 |
| `-DSTRATA_IQ3_SWAR_NEG=ON` | CMake (GPU) | PR #8517 SWAR 符号反転（`IQ3_XXS` / `IQ3_S` デクォント最適化） |
| `STRATA_LM_HEAD_LORA_PATH` | Win / Linux | `.lhl` 形式 `output.weight` LoRA（LPFchan 等）の適用 |
| `--script-ban-file PATH` | Win / Linux | 静的 `-inf` `logit_bias` による `0.00 ms` 外国字混入ガード |
