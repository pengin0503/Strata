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

# 手動 CMake 構成時（Qwen4-35B-A3B では -DSTRATA_GEOMETRY=q4_lite が必須）
cmake -S engine -B build-gfx1101-linux -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1101 -DGPU_TARGETS=gfx1101 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON
```

## 3. Bare-Metal Ubuntu 24.04.5 LTS + ROCm 10.2.0 + Antigravity (`agy`) Quick-Start

**主ターゲット `256K VRAM-Fast`（15.25–15.50 GiB VRAM 常駐・厳密 0-SSD）＋拡張ターゲット `512K Zero-SSD`（Host-RAM KV オフロード・20.68 GiB / 32 GB RAM）** を、Ubuntu 24.04.5 LTS + ROCm 10.2.0 環境へ最短で構築・検証・サービング起動・常駐化するためのターンキー手順です。BIOS チェックリスト・Exact Acceptance Gates・`agy` ハンドオフ指示文の詳細は [`docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md`](docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md)、PR #20 同期状態と全 11 件の Wave O–W 分割大型パッチ一覧は [`docs/WAVE_OU_SYNC_MANIFEST.md`](docs/WAVE_OU_SYNC_MANIFEST.md) を参照してください。

### 3.1 ターンキー導入・パッチ適用・検証・常駐化フロー

```bash
# 0) Wave O–W 大型ファイルパッチ適用（PR #20 同期済みの patches/wave_ow/01..11*.patch を冪等適用）
chmod +x tools/*.sh
./tools/APPLY-WAVE-OW-LARGE-PATCHES.sh --check
./tools/APPLY-WAVE-OW-LARGE-PATCHES.sh --apply

# 1) OS / ROCm 10.2.0 / render・video グループ / memlock unlimited 構築（実行後、再ログイン推奨）
./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --dry-run
./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --apply

# 2) 公式スタック取得（IQ3_XXS + Q5_1 PLE + ja-kit を /models 配下へ配置）
./tools/DOWNLOAD-QWEN4-STACK-LINUX.sh

# 3) ホスト C++17 回帰テスト（CUDA/HIP ランタイム非依存、Wave S/T/U/V/W 不変条件＆0-SSD 検証）
g++ -std=c++17 -O2 -Iengine/include engine/tests/core/wave_vw_regression_test.cpp -o /tmp/wave_vw_regression_test
/tmp/wave_vw_regression_test

# 4) 並行テレメトリ監視 + Antigravity (`agy`) 6 ステージ自動検証（Stage 05b_kld_gate 含む）
./tools/ROCM-TELEMETRY-WATCH-LINUX.sh --interval 1.0 --format jsonl --out /tmp/rx7800xt_telemetry.jsonl &
TELEM_PID=$!
./tools/AGY-VERIFY-RX7800XT-LINUX.sh --dry-run
./tools/AGY-VERIFY-RX7800XT-LINUX.sh --write-report
kill "${TELEM_PID}" 2>/dev/null || true

# 5) サービング起動（主: 256k-coding / 拡張: 512k-zero-ssd / 日本語: japanese-chat / 比較: baseline）
./tools/SERVE-RX7800XT-LINUX.sh --profile 256k-coding --host 127.0.0.1 --port 8080
./tools/SERVE-RX7800XT-LINUX.sh --profile 512k-zero-ssd --host 127.0.0.1 --port 8080
./tools/SERVE-RX7800XT-LINUX.sh --profile japanese-chat --host 127.0.0.1 --port 8080
./tools/SERVE-RX7800XT-LINUX.sh --profile baseline --host 127.0.0.1 --port 8080

# 6) 日本語＋コーディング品質ベンチ（ja-kit 適用時の簡体字・キリル・ハングル混入 0% ＆ AST/JSON 検証）
./tools/BENCH-JAPANESE-QUALITY-LINUX.sh --self-test
./tools/BENCH-JAPANESE-QUALITY-LINUX.sh --server-url http://127.0.0.1:8080/v1 --model qwen4-35b-a3b

# 7) systemd ユーザーサービス常駐化（自動起動・LimitMEMLOCK=infinity・クラッシュ復帰）
./tools/INSTALL-SYSTEMD-USER-SERVICE.sh --profile 256k-coding --host 127.0.0.1 --port 8080 --dry-run
./tools/INSTALL-SYSTEMD-USER-SERVICE.sh --profile 256k-coding --host 127.0.0.1 --port 8080 --enable
```

- **Wave O–W 大型パッチ同期（PR #20）**: `patches/wave_ow/01_cmake_and_core_small.patch` 〜 `11_program_generate_part2.patch` の全 11 本は PR #20（`pengin0503/Strata#20`）へプッシュ済みです。`./tools/APPLY-WAVE-OW-LARGE-PATCHES.sh` は `--apply`（既定・冪等）・`--check`・`--dry-run`・`--reverse` に対応します。
- **Stage `05b_kld_gate`（自動 KLD ゲート）**: `tools/AGY-VERIFY-RX7800XT-LINUX.sh` 内で `tools/verify_kld_gate.py` を自動実行し、固定ベースライン `base_w9`（自動リベース厳禁）に対して **Gold `ΔKLD <= 0.001`** / **Silver `<= 0.005`** / **`> 0.005` 即 REJECT** を判定します。
- **環境ハイジーン**: ネイティブ `gfx1101` 運用のため `HSA_OVERRIDE_GFX_VERSION` と `GPU_MAX_HW_QUEUES` は必ず未設定を維持してください。

### 3.2 ターンキースクリプト・テスト・ランブック一覧

| ファイル | 対象 OS | 役割・主な用途 |
|---|---|---|
| `tools/APPLY-WAVE-OW-LARGE-PATCHES.sh` | Linux | `patches/wave_ow/01..11*.patch`（全 11 本・PR #20 同期済み）を辞書順で冪等適用・検証・ロールバック（`--apply` / `--check` / `--dry-run` / `--reverse`） |
| `tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh` | Linux | Ubuntu 24.04.5 LTS + ROCm 10.2.0 (`gfx1101`)、依存パッケージ、`render`/`video` 権限、`memlock unlimited` 一括構築 |
| `tools/DOWNLOAD-QWEN4-STACK-LINUX.sh` | Linux | `Qwen4-35B-A3B-GSQ-RCO` (`IQ3_XXS`)・`Q5_1` PLE・`ja-kit` ヘッドを標準 `/models` 構成へ取得 |
| `engine/tests/core/wave_vw_regression_test.cpp` | Linux / Host | CUDA/HIP 非依存のスタンドアロン C++17 回帰テスト（全 opt-in 既定 OFF / `ΔKLD=0`、`linux_mem_tune`、`photon_hip` Wave32 (`STRATA_QSA_PHOTON_HIP=1`)、`qsa_idx8` INT8、`kv_grow_rules` 256K/512K、0-SSD 不変条件） |
| `tools/ROCM-TELEMETRY-WATCH-LINUX.sh` | Linux | RX 7800 XT VRAM / GPU 使用率 / SCLK・MCLK / 温度・電力 / Host RAM・Swap 監視＋厳密 `zero_ssd_ok` (`SwapUsed == 0`) 判定（`table` / `csv` / `jsonl`） |
| `tools/AGY-VERIFY-RX7800XT-LINUX.sh` | Linux | `agy` 向け 6 ステージ自動検証（Preflight → ビルド → `ctest` → hipBLASLt → 長文脈ベンチ → Stage `05b_kld_gate` via `tools/verify_kld_gate.py` → MD/JSON レポート） |
| `tools/BENCH-JAPANESE-QUALITY-LINUX.sh` | Linux | OpenAI 互換 `/v1/chat/completions` に対する日本語自然さ・簡体字/キリル/ハングル混入 0%・Python AST / JSON / C++ / Rust 品質検証（`--self-test` / `--dry-run` 対応） |
| `tools/SERVE-RX7800XT-LINUX.sh` | Linux | プリセット別サービング起動（`256k-coding` 主ターゲット / `512k-zero-ssd` 拡張ターゲット / `japanese-chat` / `baseline`） |
| `tools/INSTALL-SYSTEMD-USER-SERVICE.sh` | Linux | `tools/strata-rx7800xt.service.template` から `~/.config/systemd/user/strata-rx7800xt.service` を生成・登録・有効化（`--enable` / `--dry-run` / `--uninstall`） |
| `tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh` | Linux | `IQ3_XXS` + `Q5_1` PLE ビルド＆プリセット A/B 計測（`LinuxFull` / `256k_vram_fast` / `512k_zero_ssd`） |
| `tools/BENCH-WAVE-XY-AB-LINUX.sh` | Linux | Wave X / Y / AA 交互 A/B/A/B ベンチ＋固定 `base_w9` KLD ゲート（`--arms WaveAA`、`--self-test`、`--dry-run` 対応） |
| `tools/BENCH-LONGCTX-RX7800XT-LINUX.sh` | Linux | 32K〜512K 長文脈（Coding/NIAH・日本語）＋固定 `base_w9` KLD ゲート付きマトリクス計測（`WaveAAMatrix`・`--fail-on-reject`） |
| `tools/TUNE-HIPBLASLT-GFX1101-LINUX.sh` | Linux | `gfx1101` 専用 hipBLASLt チューニングテーブル生成（`gfx1101-hipblaslt-100500.txt`、プリフィル `+30〜80%`） |
| `tools/BENCH-GSQ-RCO-IQ3XXS-WIN11.ps1` | Win11 | Windows 11 ROCm 10.2 安全不変条件付き A/B ベンチ＆KLD ダンプ（`ABMatrix` / `Win11Full`） |
| [`docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md`](docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md) | Linux | BIOS 設定、`agy` ハンドオフ指示文、KLD / 0-SSD / 256K・512K 合否基準（Exact Acceptance Gates） |
| [`docs/WAVE_OU_SYNC_MANIFEST.md`](docs/WAVE_OU_SYNC_MANIFEST.md) | Linux / PR #20 | Wave O–Y 同期マニフェスト、PR #20 反映状況、全 11 本の `patches/wave_ow/*.patch` ハッシュ・対象ファイル一覧 |

## 4. 256K VRAM-Fast & 512K Zero-SSD 長文脈運用ガイド（Linux 15.5 GiB VRAM / 32 GB RAM）

Qwen4-35B-A3B（40 層 = 30 GDN + 10 QSA、2 KV heads、`head_dim=256`）のハイブリッド `K8V4`（`816 B/cell/layer` = `8,160 B/tok`）と `Q5_1` PLE（14.31 GiB）を組み合わせることで、**16 GB VRAM / 32 GB RAM のまま NVMe スワップ一切なし（厳密 0-SSD）**で 256K 全量 VRAM-Fast および 512K Host-RAM KV オフロード運用が可能です。

### 4.1 プリセット実行コマンド

```bash
# 256K VRAM-Fast（全量 256K K8V4 KV を Linux 15.5 GiB VRAM に常駐 + RAM PLE 0-SSD）
./tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh --ple-mode Q5_1 --preset 256k_vram_fast

# 512K Zero-SSD（32K VRAM アクティブ窓 + 512K K8V4 KV を Host RAM にオフロード、20.68 GiB / 32 GB RAM・0-SSD）
./tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh --ple-mode Q5_1 --preset 512k_zero_ssd
```

- **`256k_vram_fast` 主要スイッチ**: `STRATA_HIP_SAFE_CAP_MIB=15616`（既定保守値 `15.25 GiB`；最大 `15872` = `15.50 GiB`）、`--kv k8v4`、`STRATA_KV_ROT=1`（Hadamard 回転）、`STRATA_PF_VRAM_CAP_MIB=2048`、`STRATA_GDN_MMA=1`、`STRATA_QWEN4_SUBWARP=1`、`STRATA_QWEN4_DRAFT_HEAD2=1`、`--think-temp 0.9 --answer-temp 0.6`、`--ple-io ram`（`STRATA_PLE_RAM_NOPIN=1` + `STRATA_STRICT_ZERO_SSD=1`）。
- **`512k_zero_ssd` 追加スイッチ**: 上記に加え `--max-context 524288 --kv-resident 32768` で 512K KV（3.98 GiB）を Host RAM にオフロードし、VRAM 側の KV 窓を 255 MiB（0.25 GiB）へ圧縮してエキスパートキャッシュヒット率を維持します。

### 4.2 正確なメモリバジェット表（GSQ-RCO `IQ3_XXS` + `Q5_1` PLE + `K8V4`）

| コンポーネント | `256k_vram_fast` (262,144 tok) | `512k_zero_ssd` (524,288 tok) | 算出根拠・備考 |
|---|---:|---:|---|
| **VRAM: Dense / Shared / Embd / Head / MTP** | `2.05 GiB` | `2.05 GiB` | 常駐重み（`blk.40` `Q4_K` MTP 含む；`--native-head-gguf` 併用時は `+0.39 GiB`、その分 Expert キャッシュが縮小） |
| **VRAM: K8V4 KV キャッシュ** | **`1.99 GiB`** (`2,040 MiB`) | **`0.25 GiB`** (`255 MiB`) | `816 B/cell × 10 QSA 層`（256K 全量 VRAM / 512K は `--kv-resident 32768` 窓） |
| **VRAM: QSA Indexer + GDN 状態** | `0.35 GiB` (`352 MiB`) | `0.66 GiB` (`672 MiB`) | FP32 Indexer `512 B/4-tok block × 10 層`（`320` / `640 MiB`）+ 30 GDN 状態 `32 MiB` |
| **VRAM: Prefill / HIP Graph 作業領域** | `≤ 2.00 GiB`（Decode `~0.40 GiB`） | `≤ 2.00 GiB`（Decode `~0.40 GiB`） | `STRATA_PF_VRAM_CAP_MIB=2048` でプリフィル上限を厳格固定 |
| **VRAM: Routed Expert キャッシュ** | **`9.11 GiB`**（Decode 時最大 `10.71 GiB`） | **`10.54 GiB`**（Decode 時最大 `12.14 GiB`） | 全 12.42 GiB 中 `73〜86%`（256K）/ `85〜97%`（512K）を VRAM 常駐 |
| **VRAM 合計（Linux 上限 `15.25–15.50 GiB`）** | **`15.50 GiB`** (`≤ 15,872 MiB`) | **`15.50 GiB`** (`≤ 15,872 MiB`) | `STRATA_HIP_SAFE_CAP_MIB=15616`（既定保守値 `15.25 GiB`、Expert `-0.25 GiB`）/ `15872`（最大 `15.50 GiB`）、`--vram-reserve-mib 512` 準拠 |
| **Host RAM: `Q5_1` PLE テーブル** | `14.31 GiB` (`15.36 GB`) | `14.31 GiB` (`15.36 GB`) | `--ple-io ram` + `STRATA_PLE_RAM_NOPIN=1`（SSD 読込ゼロ） |
| **Host RAM: K8V4 KV オフロード** | `0.00 GiB` | **`3.98 GiB`** (`4,080 MiB`) | 512K 全量 `524,288 × 816 B × 10 層`（非ピン留めページ可能 RAM） |
| **Host RAM: Expert Spillover + ランタイム** | `~2.20〜3.80 GiB` | **`2.39 GiB`**（Spill `1.88` + DMA/RT `0.51`） | `STRATA_HOST_EXPERT_SPILLOVER_ONLY=1` により溢れ分のみ保持（`12.42 - 10.54 = 1.88 GiB`） |
| **Host RAM 合計（32.0 GiB DDR5）** | **`~16.5〜18.1 GiB`**（残 `~13.9〜15.5 GiB`） | **`20.68 GiB`**（残 **`11.32 GiB`**） | `14.31 + 3.98 + 2.39 = 20.68 GiB`、**厳密 0-SSD**（32 GB RAM 内に十分な余裕あり） |

## 5. Windows 11 (ROCm 10.2) ハード不変条件 & ベンチマーク

- **必須不変条件**: `GPU_MAX_HW_QUEUES` 未設定、`STRATA_HIP_GRAPH=0`、`STRATA_HIP_SAFE_CAP_MIB=14848`、`STRATA_WDDM_ANTI_SAWTOOTH=1` / `STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB=1024`（および `--vram-reserve-mib`）、`STRATA_PREFILL_CPU_SHARE=0`、`STRATA_PLE_AUTO_RAM=0`、`STRATA_ARENA_RAM_FALLBACK=0`。
- 一括 A/B 検証: `tools/BENCH-GSQ-RCO-IQ3XXS-WIN11.ps1 -PleMode Q5_1 -Preset ABMatrix`

## 6. Complete Opt-In Flag Reference（全デフォルト OFF・ΔKLD = 0）

### 6.1 Wave X & Wave Y RDNA3 (`gfx1101`) Opt-In Speed Flags

> すべて未設定時はデフォルト OFF（`ΔKLD = 0.0` 保証）。Ubuntu 24.04.5 + ROCm 10.2.0 環境では Stage `05b_kld_gate` 付きで個別 A/B 計測し、`ΔKLD > 0.005` または速度後退時は即 OFF に戻してください。

| 環境変数 | 実装ファイル | 対象 OS | 機能概要・A/B 留意点 |
|---|---|---|---|
| `STRATA_ROUTE_WIN=1` | `engine/src/core/verify.cpp` | Win / Linux (HIP) | 検証ウィンドウ単位のバッチ化 MoE ルーター（bitwise 一致・HIP 既定 OFF；長文脈で中立・後退する場合は `=0` を維持） |
| `STRATA_Q4_HC_WAVE32_FUSE=1` | `engine/src/q4lite/q4_hc.cu` | Win / Linux (`gfx1101`) | Wave X8 融合 4-stream Gated Residual：`N=1` 2-launch 融合（低 VGPR `k_hc_nd_w32`＋`k_hc_up_mix_r_w32<4>`）、XOR スウィズル 0-bank-conflict LDS、非テンポラル `S8_K` ストリーミング読込、`N=2..16` 向けゼロタイル `k_hc_norm_rot_w32`（LDS 32 B・単一パス `float4`） |
| `STRATA_Q4_MIXERS_WAVE32=1` | `engine/src/q4lite/q4_mixers_fn.cu` | Win / Linux (`gfx1101`) | 小バッチ向け 1-Wave32/block `fwht128_wave32_kernel`（`n128 <= 256` で 60 CU へ分散）＋ `gdn` / `gdn_batch` / `gdn_seg` の `gemv_f32_pair` 融合上限を `N/B <= 16` へ拡張 |
| `STRATA_Q4_MTP_WAVE32=1` | `engine/src/q4lite/q4_mtp.cu` | Win / Linux (`gfx1101`) | MTP 向け Wave32 ベクトル化 `float4` カーネル群（`dim=2048` ゼロスピル単一パス RMSNorm、broadcast add、SwiGLU、融合 `hc_down_act` + `w_up` GEMV + `hc_mix`） |
| `STRATA_QSA_ROWS=1` | `engine/src/kernels/cuda/qsa_select.cu` | Win / Linux (HIP/CUDA) | QSA 検証ウィンドウ（最大 4 クエリ）のブロックスコア計算でクエリをレジスタ常駐化する `block_scores_rows_kernel`（bitwise 一致） |
| `STRATA_MTP_HIP_PRIO=1` | `engine/src/core/mtp.cpp` | Win / Linux (HIP) | MTP ドラフトストリームへ高優先度 HIP ストリームを割り当て（`gfx1200`/`gfx1201` 既定 ON、`gfx1101` は `=1` で opt-in、`=0` で無効） |
| `STRATA_ATTN_PRE75=1` | `engine/src/kernels/cuda/qsa_decode_attn.cu` | Win / Linux (HIP/CUDA) | PR #540 の Wave32 DPP チャンク化 QSA Decode/Verify Attention カーネル（シャッフル削減・bit-exact；`=0` で標準カーネルへ復帰） |

### 6.2 Wave AA Opt-In Optimizations & Best Practices（全デフォルト OFF・固定 `base_w9` KLD ゲート対象）

> Wave AA の全フラグは既定 OFF（`base_w9` / `--baseline` では明示 `0` 強制・`ΔKLD = 0.0`）。交互 A/B 計測は `./tools/BENCH-WAVE-XY-AB-LINUX.sh --arms WaveAA`、長文脈検証は `./tools/BENCH-LONGCTX-RX7800XT-LINUX.sh --arms WaveAAMatrix` で実行してください。

| 最適化領域 / アーム | 環境変数 / CMake / CLI | 機能概要・設計根拠 |
|---|---|---|
| **KV FP8 ビルド指針（#8089）** | `-DSTRATA_ENABLE_KV_FP8=OFF`（CMake） | `gfx1101`（RDNA3）にはハードウェア FP8 演算器がないため `#8089` に従い FP8 KV を無効化し、`K8V4` / `INT8` KV のネイティブ経路へ集約 |
| **Zen 5 AVX-512 & PLE（#8515/#8526/#7842）** | Zen 5 AVX-512 経路 + `MADV_HUGEPAGE`（2 MiB） | Ryzen 7 9700X 向け `#8515`/`#8526` AVX-512 最適化および PLE `#7842`＋Linux 2 MiB `MADV_HUGEPAGE` による TLB ミス削減 |
| **QSA Wave32 / `NQ=16` (`waa_qsa_nq16`)** | `STRATA_SCORES_DX_NQ16=1`, `STRATA_QSA_PATTN_W32=1`, `STRATA_QSA_DECODE_PERMLANE=1` | `NQ=16` ブロックスコア計算、Wave32 Prompt Attention、および `permlane` 活用 QSA Decode Attention |
| **RDNA3 WMMA Swizzle (`waa_wmma_swizzle`)** | `STRATA_RDNA3_WMMA_SWIZZLE=1` | RDNA3 WMMA `GroupSize=8` スウィズル＋`s_setprio` による LDS バンク競合回避と wave スケジューリング優先度制御 |
| **GDN VGPR & ReplaySSM (`waa_gdn_vgpr`)** | `STRATA_GDN_VGPR_VERIFY=1`, `STRATA_GDN_REPLAY_SSM=1` | GDN 検証ステップの VGPR 常駐化および ReplaySSM 経路による MTP 検証時の状態再計算コスト削減 |
| **`q4lite` Router/MTP + Mira/sysfs (`waa_q4_vram_pack`)** | `STRATA_Q4_BF16_ROUTER=1`, `STRATA_Q4_ELASTIC_MTP=1`, `STRATA_SYSFS_VRAM_ACCOUNTING=1` | `q4lite` BF16 Router（`#8284`）・Elastic MTP（`#8285`）・Mira `HOT+STAGE` キャッシュ配置と Linux sysfs 基準の精密 VRAM アカウンティング |
| **Hybrid MoE/PLE Overlap (`waa_hybrid_overlap`)** | `STRATA_MOE_SHEXP_EARLY=1`, `STRATA_PLE_PREFETCH_OVERLAP=1`, `STRATA_PLE_PREFETCH_LOOKAHEAD=8` | Shared Expert 先行発行と先読み長 `8` の非同期 PLE プリフェッチ重畳によるレイテンシ隠蔽 |
| **日本語推論ベストプラクティス** | `--spec 2` + `top_k=20` + `DRY`（`presence_penalty=0.0`） | 日本語生成では MTP 窓を `--spec 2` に抑えて受理率と実効 tok/s を両立し、`top_k=20` と `DRY` 反復抑制で自然な日本語品質を維持 |

### 6.3 Core / Memory / Platform Opt-In Flags

| 環境変数 / CMake / CLI | 対象 OS | 機能概要 |
|---|---|---|
| `STRATA_WDDM_ANTI_SAWTOOTH` / `STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB` | **Win11 専用** | 単一リザーブ（既定 `768 MiB`、`=1024` 推奨；`--vram-reserve-mib` 併用可）+ `WddmDxgiReclaimTracker` で `~1.75 GiB` VRAM 回収 |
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
| `STRATA_QSA_PHOTON_HIP=1` | Linux / Win (`gfx1101`) | Wave32 PHOTON-Hopfield 残差フック（実際の C++ 環境変数名は `STRATA_QSA_PHOTON_HIP`；`QsaAttnPools` への永続 Hopfield atom bank 配線待ちのため、現在はアームログを 1 回出力して標準マージへ安全フォールバック、`ΔKLD=0.0`） |
| `--script-ban-file PATH` | Win / Linux | 静的 `-inf` `logit_bias` による `0.00 ms` 外国字混入ガード |
