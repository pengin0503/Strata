# strata-RX7800XT — AMD Radeon RX 7800 XT (`gfx1101`) 専用フォーク

> **個人用フォーク（非汎用リリース）**: 下記の特定ハードウェア構成（Windows 11 主ターゲット / 16 GB VRAM / 32 GB RAM / `K:\Strata`）向けに最適化した [Niko1221/Strata](https://github.com/Niko1221/Strata) のフォークです。他環境での動作は保証しません。

| 項目 | ターゲット環境 |
|---|---|
| GPU | AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs / 30 WGPs, Wave32, 16 GB VRAM, 64 MiB MALL) |
| CPU | AMD Ryzen 7 9700X (8C / 16T, Zen 5, AVX-512) |
| RAM | 32 GB DDR5-5600（Win11 安全上限 `25.50 GiB`、厳密 0-SSD） |
| OS | **Windows 11 24H2+ (WDDM + AMD HIP SDK / ROCm 10.2・主ターゲット)** / Linux Bare-Metal (ROCm 10.2 / KFD・セカンダリ/任意) |
| ローカル構成 | リポジトリ: `K:\Strata`（PR #20 `feat/rx7800xt-breakthrough-phase-abc`） / モデル既定: `D:\Models\Qwen4-35B-A3B-GSQ-RCO\` |

## 1. Official Stack（公式ターゲット構成）

| コンポーネント | 採用アーティファクト | 仕様・役割 |
|---|---|---|
| **ベースモデル** | [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) **`IQ3_XXS`** | 3.25 bpw / 15.54 GB（内蔵 `blk.40` `Q4_K` MTP `--spec 3`、99.6% タスク精度、重み厳密 0-SSD） |
| **n-gram (PLE) テーブル** | **`Q5_1`** (`Qwen4-35B-A3B-engram-Q5_1.gguf_file`) | 15.36 GB（14.31 GiB）、Gold 基準 ΔKLD `+0.0006` vs BF16（`PleFormat::Q5_1` ネイティブ対応）。4-bit PLE は非推奨。 |
| **日本語出力安定化（推奨・0 ms）** | [`executionakata/Qwen4-35B-A3B-ja-kit`](https://huggingface.co/executionakata/Qwen4-35B-A3B-ja-kit) (`v0.4.0`) | `strata/output-head-ja-cond-a20-q6_k.gguf`（397.85 MiB、code KL `0.00097` Gold 級）を `--stream-token --native-head-gguf`（`-NativeHeadPath`）で適用。 |
| **日本語・多言語 LoRA（任意）** | [`LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) (v3.0 Rank-37) | `tools/convert_lmhead_lora.py` で `.lhl` 化し `STRATA_LM_HEAD_LORA_PATH` で適用。 |

**サンプリング注意事項**: `presence_penalty=0.0` 必須。ゼロ化ヘッド（`ja-kit`）使用時は `top_k <= 40`（推奨 `20`）または `min_p >= 0.01`（推奨 `0.05`）を維持してください。

## 2. Windows 11 (`K:\Strata`) ターンキー導入・検証・常駐化フロー（主ワークフロー）

**主ターゲット `256k_vram_fast`（262,144 tok・`14.50 GiB` WDDM VRAM 常駐・厳密 0-SSD）＋拡張ターゲット `512k_zero_ssd`（524,288 tok・Host-RAM KV オフロード・`<= 25.50 GiB` / 32 GB RAM）** を、Windows 11 ネイティブの PowerShell スクリプト群（`tools\*-WIN11.ps1`）のみで構築・検証・常駐化します。詳細手順（AMD HIP SDK / Ninja + `clang-cl` / Large Pages `SeLockMemoryPrivilege` / WDDM TDR / EcoQoS OFF / Task Scheduler / トラブルシューティング）は **[`docs/WIN11_ROCM_RX7800XT_RUNBOOK.md`](docs/WIN11_ROCM_RX7800XT_RUNBOOK.md)**、ワンクリック Antigravity (`agy`) プロンプトは **[`tools/ANTIGRAVITY-ONECLICK-PROMPT.md`](tools/ANTIGRAVITY-ONECLICK-PROMPT.md)** を参照してください。

### 2.1 Windows 11 WDDM ハード不変条件（絶対厳守）

- **環境ハイジーン**: `GPU_MAX_HW_QUEUES`、`HSA_OVERRIDE_GFX_VERSION`、`STRATA_LINUX_PLE_MLOCK` は**常に未設定**（ネイティブ `gfx1101` 運用）。
- **WDDM ＆ 0-SSD 上限**: `STRATA_HIP_GRAPH=0`、`STRATA_HIP_SAFE_CAP_MIB=14848`（**`14.50 GiB`**）、`STRATA_RAM_SAFE_CAP_MIB=26112`（**`25.50 GiB`**）、`STRATA_WDDM_ANTI_SAWTOOTH=1` / `STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB=1024`（`--vram-reserve-mib 1024`）、`STRATA_PREFILL_CPU_SHARE=0`、`STRATA_PLE_AUTO_RAM=0`（Error 1453 回避）、`STRATA_PLE_RAM_NOPIN=1`、`STRATA_STRICT_ZERO_SSD=1`、`STRATA_ARENA_RAM_FALLBACK=0`、`STRATA_SSD_KEEPALIVE=0`。
- **KLD ゲート不変ルール**: 固定ベースライン `bench-results\opt_sweep_phase2\base_w9` の自動リベース・上書き厳禁（Gold **`ΔKLD <= 0.001`** / Silver **`<= 0.005`** / **`> 0.005` 即 REJECT**）。

### 2.2 PowerShell ターンキー実行手順（`K:\Strata`）

```powershell
Set-Location K:\Strata

# 1) OS 監査・チューニング（HAGS OFF / WDDM TDR 60s / SeLockMemoryPrivilege / EcoQoS OFF）＋ Ninja/clang-cl ビルド
.\tools\SETUP-WIN11-ROCM-RX7800XT.ps1 -Mode Check -SkipBuild
.\tools\SETUP-WIN11-ROCM-RX7800XT.ps1 -Mode DryRun
.\tools\SETUP-WIN11-ROCM-RX7800XT.ps1 -Mode Apply -SkipBuild   # 管理者 PowerShell で実行後、再起動推奨
.\tools\SETUP-WIN11-ROCM-RX7800XT.ps1 -Mode Check -BuildDir K:\Strata\build-win11-gfx1101 -Jobs 8

# 2) 公式スタック一括取得（IQ3_XXS + Q5_1 PLE + ja-kit；空き容量 >= 36 GB 事前確認）
.\tools\DOWNLOAD-QWEN4-STACK-WIN11.ps1 -ModelDir D:\Models\Qwen4-35B-A3B-GSQ-RCO -DryRun
.\tools\DOWNLOAD-QWEN4-STACK-WIN11.ps1 -ModelDir D:\Models\Qwen4-35B-A3B-GSQ-RCO -PleRepo "<your-ple-hf-repo>"

# 3) 並行 WDDM テレメトリ監視 + Antigravity (`agy`) 6 ステージ自動検証（Stage 05b_kld_gate ＆ 0-SSD 判定含む）
Start-Process powershell -ArgumentList @(
  '-NoProfile','-ExecutionPolicy','Bypass','-File','K:\Strata\tools\ROCM-TELEMETRY-WATCH-WIN11.ps1',
  '-IntervalSec','1','-Format','jsonl','-CsvOut','K:\Strata\bench-results\rx7800xt_telemetry.csv',
  '-VramAlertGiB','14.50','-RamAlertGiB','25.50'
)
.\tools\AGY-VERIFY-RX7800XT-WIN11.ps1 -DryRun -WriteReport
.\tools\AGY-VERIFY-RX7800XT-WIN11.ps1 -WriteReport -UseFullRamPle -StrictNvmeZero

# 4) サービング起動（主: 256k_vram_fast / 拡張: 512k_zero_ssd / 日本語: ja_quality / コーディング: coding_agent / 比較: zero_kld）
.\tools\SERVE-RX7800XT-WIN11.ps1 -Profile 256k_vram_fast -HostAddr 127.0.0.1 -Port 8080 -PinZen5Cores
.\tools\SERVE-RX7800XT-WIN11.ps1 -Profile 512k_zero_ssd  -HostAddr 127.0.0.1 -Port 8080
.\tools\SERVE-RX7800XT-WIN11.ps1 -Profile ja_quality -NativeHeadPath 'D:\Models\Qwen4-35B-A3B-ja-kit\strata\output-head-ja-cond-a20-q6_k.gguf' -HostAddr 127.0.0.1 -Port 8080
.\tools\SERVE-RX7800XT-WIN11.ps1 -Profile zero_kld       -HostAddr 127.0.0.1 -Port 8080 -DryRun

# 5) 日本語＋コーディング品質ベンチ（簡体字・キリル・ハングル混入 0% ＆ AST/JSON 検証）
.\tools\BENCH-JAPANESE-QUALITY-WIN11.ps1 -SelfTest
.\tools\BENCH-JAPANESE-QUALITY-WIN11.ps1 -ServerUrl 'http://127.0.0.1:8080/v1' -Model 'qwen4-35b-a3b' -FailOnKldReject

# 6) Windows Task Scheduler 常駐化（対話 WDDM GPU セッション維持・ログオン自動起動）
.\tools\INSTALL-WIN11-TASK-SERVICE.ps1 -Action install -RepoDir K:\Strata -Profile 256k_vram_fast -Port 8080 -PinZen5Cores -DryRun
.\tools\INSTALL-WIN11-TASK-SERVICE.ps1 -Action install -RepoDir K:\Strata -Profile 256k_vram_fast -Port 8080 -PinZen5Cores -StartNow
.\tools\INSTALL-WIN11-TASK-SERVICE.ps1 -Action status
```

### 2.3 個別ベンチマーク・チューニング・回帰テスト（Windows 11）

```powershell
# hipBLASLt gfx1101 安全チューニング（1 ケース 1 プロセス隔離で #1233 回避、プリフィル +30〜80%）
.\tools\TUNE-HIPBLASLT-GFX1101-WIN11.ps1 -Build -Mode isolated -WorkspaceMiB 32 -InstallToRepo -StageToBuild

# Wave X / Y / AA / AB 交互 A/B/A/B ベンチ＋固定 base_w9 KLD ゲート
.\tools\BENCH-WAVE-XY-AB-WIN11.ps1 -Arms WaveX,WaveY,WaveAA,WaveAB -Pairs 2 -UseFullRamPle -StrictNvmeZero

# 16K〜256K / 512K 長文脈（Coding/NIAH・日本語）マトリクス
.\tools\BENCH-LONGCTX-RX7800XT-WIN11.ps1 -Contexts 16k,64k,128k,256k -Workloads code_niah,ja_long -Arms LongCtxMatrix -UseFullRamPle -FailOnReject

# IQ3_XXS + Q5_1 PLE A/B 計測 & KLD ダンプ
.\tools\BENCH-GSQ-RCO-IQ3XXS-WIN11.ps1 -PleMode Q5_1 -Preset ABMatrix -UseFullRamPle -DryRun
```

## 3. 256K VRAM-Fast & 512K Zero-SSD 正確なメモリバジェット（Windows 11 `14.50 GiB` VRAM / `25.50 GiB` RAM）

Qwen4-35B-A3B（40 層 = 30 GDN + 10 QSA、2 KV heads、`head_dim=256`）のハイブリッド `K8V4`（`816 B/cell/layer` = `8,160 B/tok`）と `Q5_1` PLE（14.31 GiB）により、**Windows 11 WDDM（16 GB VRAM / 32 GB RAM）のまま NVMe スワップ一切なし（厳密 0-SSD）**で 256K 全量 VRAM-Fast および 512K Host-RAM KV オフロードを安定運用します。

| コンポーネント | **`256k_vram_fast`** (`262,144 tok`, 主) | **`512k_zero_ssd`** (`524,288 tok`, 拡張) | 算出根拠・Win11 WDDM 運用メモ |
|---|---:|---:|---|
| **VRAM: Dense / Shared / Embd / Head / MTP** | `2.05 GiB` | `2.05 GiB` | 常駐重み（`blk.40` `Q4_K` MTP 含む；`-NativeHeadPath` 併用時は `+0.39 GiB`、Expert 枠から吸収） |
| **VRAM: K8V4 KV キャッシュ** | **`1.99 GiB`** (`2,040 MiB`) | **`0.25 GiB`** (`255 MiB`) | `816 B/cell × 10 QSA 層`（256K 全量 VRAM / 512K は `--kv-resident 32768` 窓） |
| **VRAM: QSA Indexer + GDN 状態** | `0.35 GiB` (`352 MiB`) | `0.66 GiB` (`672 MiB`) | FP32/INT8 Indexer + 30 GDN 状態（`STRATA_QSA_INDEXER_INT8=1` でさらに圧縮可） |
| **VRAM: Prefill 作業領域キャップ** | `≤ 2.00 GiB`（Decode `~0.40 GiB`） | `≤ 2.00 GiB`（Decode `~0.40 GiB`） | `STRATA_PF_VRAM_CAP_MIB=2048` 固定（`STRATA_HIP_GRAPH=0` でグラフ作業領域ゼロ） |
| **VRAM: Routed Expert キャッシュ** | **`8.11 GiB`**（Decode 時最大 `9.71 GiB`） | **`9.54 GiB`**（Decode 時最大 `11.14 GiB`） | `STRATA_WDDM_ANTI_SAWTOOTH=1` + `--vram-reserve-mib 1024` で `65〜78%`（256K）/ `77〜90%`（512K）常駐 |
| **VRAM 合計（Win11 上限 `14.50 GiB`）** | **`≤ 14.50 GiB`** (`14,848 MiB`) | **`≤ 14.50 GiB`** (`14,848 MiB`) | `STRATA_HIP_SAFE_CAP_MIB=14848` 厳守（残り `~1.50 GiB` は WDDM/DWM マージン） |
| **Host RAM: `Q5_1` PLE テーブル** | `14.31 GiB` (`15.36 GB`) | `14.31 GiB` (`15.36 GB`) | `--ple-io ram` + `STRATA_PLE_RAM_NOPIN=1` + `STRATA_PLE_AUTO_RAM=0`（SSD 読込ゼロ） |
| **Host RAM: K8V4 KV オフロード** | `0.00 GiB` | **`3.98 GiB`** (`4,080 MiB`) | 512K 全量 `524,288 × 816 B × 10 層`（非ピン留めページ可能 RAM） |
| **Host RAM: Expert Spillover + ランタイム** | `~3.20〜4.80 GiB` | `~3.40〜4.00 GiB` | `STRATA_HOST_EXPERT_SPILLOVER_ONLY=1`（`STRATA_WIN32_LARGE_PAGES=1` 対応） |
| **Host RAM 合計（上限 `25.50 GiB` / 32 GB）** | **`~17.5〜19.1 GiB`**（余裕 `~6.4〜8.0 GiB`） | **`~21.7〜22.3 GiB`**（余裕 `~3.2〜3.8 GiB`） | OS 常駐（`~4–6 GiB`）を含めても 32 GB DDR5 内に収まり **Pagefile 増分 = 0（厳密 0-SSD）** |

## 4. ターンキースクリプト・テスト・ランブック一覧

### 4.1 Windows 11 主ワークフロー (`tools\*-WIN11.ps1` / `docs\WIN11_*`)

| ファイル | 役割・主な用途 |
|---|---|
| [`docs/WIN11_ROCM_RX7800XT_RUNBOOK.md`](docs/WIN11_ROCM_RX7800XT_RUNBOOK.md) | **主ランブック（日英）**: AMD HIP SDK/ROCm、Ninja+`clang-cl`、Large Pages (`SeLockMemoryPrivilege`)、WDDM TDR、EcoQoS OFF、256K/512K 0-SSD、Task Scheduler、トラブルシューティング |
| [`tools/ANTIGRAVITY-ONECLICK-PROMPT.md`](tools/ANTIGRAVITY-ONECLICK-PROMPT.md) | **Google Antigravity (`agy`) ワンクリック検証プロンプト集**（Windows 11 `K:\Strata` 主体＋Linux セカンダリ付録） |
| `tools\SETUP-WIN11-ROCM-RX7800XT.ps1` | Windows 11 OS・HIP SDK・環境ハイジーン監査、`SeLockMemoryPrivilege`・WDDM TDR 60s・HAGS OFF・EcoQoS OFF 適用＆Ninja ビルド（`-Mode Check\|DryRun\|Apply`） |
| `tools\DOWNLOAD-QWEN4-STACK-WIN11.ps1` | `IQ3_XXS`・`Q5_1` PLE・`ja-kit` ヘッド（任意 `-WithJaLora`）を `D:\Models` / `K:\models` へ一括取得（`-DryRun` 対応） |
| `tools\AGY-VERIFY-RX7800XT-WIN11.ps1` | `agy` 向け 6 ステージ自動検証（Preflight → ビルド → `ctest` → hipBLASLt → WDDM 0-SSD ベンチ → Stage `05b_kld_gate` via `verify_kld_gate.py` → MD/JSON レポート） |
| `tools\SERVE-RX7800XT-WIN11.ps1` | OpenAI 互換 API サービング起動（`-Profile 256k_vram_fast\|512k_zero_ssd\|ja_quality\|coding_agent\|balanced\|zero_kld`、EcoQoS 自動解除、`-PinZen5Cores`） |
| `tools\INSTALL-WIN11-TASK-SERVICE.ps1` | Windows Task Scheduler 常駐サービス管理（`-Action install\|uninstall\|status\|start\|stop`、対話 WDDM GPU セッション維持） |
| `tools\ROCM-TELEMETRY-WATCH-WIN11.ps1` | WDDM Dedicated/Shared VRAM・GPU 使用率・Host RAM・Pagefile 増分リアルタイム監視＋`zero_ssd_ok` 判定（`14.50 GiB` / `25.50 GiB` アラート） |
| `tools\BENCH-JAPANESE-QUALITY-WIN11.ps1` | `/v1/chat/completions` 日本語自然さ・簡体字/キリル/ハングル混入 0%・Python AST / JSON・MTP 受理率・KLD ゲート検証（`-SelfTest` 対応） |
| `tools\BENCH-WAVE-XY-AB-WIN11.ps1` | Wave X / Y / AA / AB 交互 A/B/A/B ベンチ＋固定 `base_w9` KLD ゲート＆0-SSD 検証 |
| `tools\BENCH-LONGCTX-RX7800XT-WIN11.ps1` | 16K〜256K/512K 長文脈（Coding/NIAH・日本語）＋固定 `base_w9` KLD ゲート付きマトリクス計測 |
| `tools\BENCH-GSQ-RCO-IQ3XXS-WIN11.ps1` | `IQ3_XXS` + `Q5_1`/`Q8_0` PLE の安全不変条件付き A/B ベンチ＆KLD ダンプ（`ABMatrix` / `Win11Full`） |
| `tools\TUNE-HIPBLASLT-GFX1101-WIN11.ps1` / `tools\tune_hipblaslt_safe.ps1` | `gfx1101` 専用 hipBLASLt チューニングテーブル生成（`-Mode isolated` で Strata #1233 回避、プリフィル `+30〜80%`） |
| `tools\IMPORT-AND-BUILD-Q4LITE-WIN11.ps1` / `tools\strata_win11_os_tune.ps1` | サイドバイサイド `strata-q4-lite.exe` ビルド / 軽量レジストリ OS チューナー（`-Mode Check\|Apply\|Rollback`） |
| `engine\tests\core\wave_vw_regression_test.cpp` | HIP/CUDA 非依存のスタンドアロン C++17 回帰テスト（全 opt-in 既定 OFF / `ΔKLD=0`、Wave S–W、0-SSD 不変条件） |
| [`docs/WAVE_OU_SYNC_MANIFEST.md`](docs/WAVE_OU_SYNC_MANIFEST.md) | PR #20 同期マニフェスト・Wave O–Y 反映状況一覧 |

### 4.2 Linux Bare-Metal セカンダリ／任意 (`tools/*-LINUX.sh`)

| ファイル | 役割・主な用途 |
|---|---|
| [`docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md`](docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md) | Linux Bare-Metal (Ubuntu 24.04.5 LTS + ROCm 10.2.0 / KFD) 検証ランブック（セカンダリ） |
| `tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh` / `DOWNLOAD-QWEN4-STACK-LINUX.sh` | Ubuntu 24.04.5 + ROCm 10.2.0 初期構築 / モデル取得 |
| `tools/AGY-VERIFY-RX7800XT-LINUX.sh` / `ROCM-TELEMETRY-WATCH-LINUX.sh` | Linux 6 ステージ自動検証 / `rocm-smi` テレメトリ監視 |
| `tools/SERVE-RX7800XT-LINUX.sh` / `INSTALL-SYSTEMD-USER-SERVICE.sh` | Linux サービング起動 / `systemd` ユーザーサービス常駐化 |
| `tools/BENCH-GSQ-RCO-IQ3XXS-LINUX.sh` / `BENCH-WAVE-XY-AB-LINUX.sh` / `BENCH-LONGCTX-RX7800XT-LINUX.sh` / `BENCH-JAPANESE-QUALITY-LINUX.sh` / `TUNE-HIPBLASLT-GFX1101-LINUX.sh` | Linux 側 A/B・長文脈・日本語品質・hipBLASLt ベンチマーク群 |

## 5. Complete Opt-In Flag Reference（全デフォルト OFF・`ΔKLD = 0`）

### 5.1 Wave X & Wave Y RDNA3 (`gfx1101`) Opt-In Speed Flags

> すべて未設定時はデフォルト OFF（`ΔKLD = 0.0` 保証）。Stage `05b_kld_gate` 付きで個別 A/B 計測し、`ΔKLD > 0.005` または速度後退時は即 OFF に戻してください。

| 環境変数 | 実装ファイル | 対象 OS | 機能概要・A/B 留意点 |
|---|---|---|---|
| `STRATA_ROUTE_WIN=1` | `engine/src/core/verify.cpp` | Win / Linux (HIP) | 検証ウィンドウ単位のバッチ化 MoE ルーター（bitwise 一致・HIP 既定 OFF；長文脈で中立・後退する場合は `=0` を維持） |
| `STRATA_Q4_HC_WAVE32_FUSE=1` | `engine/src/q4lite/q4_hc.cu` | Win / Linux (`gfx1101`) | Wave X8 融合 4-stream Gated Residual：`N=1` 2-launch 融合（低 VGPR `k_hc_nd_w32`＋`k_hc_up_mix_r_w32<4>`）、XOR スウィズル 0-bank-conflict LDS、非テンポラル `S8_K` ストリーミング読込、`N=2..16` 向けゼロタイル `k_hc_norm_rot_w32`（LDS 32 B・単一パス `float4`） |
| `STRATA_Q4_MIXERS_WAVE32=1` | `engine/src/q4lite/q4_mixers_fn.cu` | Win / Linux (`gfx1101`) | 小バッチ向け 1-Wave32/block `fwht128_wave32_kernel`（`n128 <= 256` で 60 CU へ分散）＋ `gdn` / `gdn_batch` / `gdn_seg` の `gemv_f32_pair` 融合上限を `N/B <= 16` へ拡張 |
| `STRATA_Q4_MTP_WAVE32=1` | `engine/src/q4lite/q4_mtp.cu` | Win / Linux (`gfx1101`) | MTP 向け Wave32 ベクトル化 `float4` カーネル群（`dim=2048` ゼロスピル単一パス RMSNorm、broadcast add、SwiGLU、融合 `hc_down_act` + `w_up` GEMV + `hc_mix`） |
| `STRATA_QSA_ROWS=1` | `engine/src/kernels/cuda/qsa_select.cu` | Win / Linux (HIP/CUDA) | QSA 検証ウィンドウ（最大 4 クエリ）のブロックスコア計算でクエリをレジスタ常駐化する `block_scores_rows_kernel`（bitwise 一致） |
| `STRATA_MTP_HIP_PRIO=1` | `engine/src/core/mtp.cpp` | Win / Linux (HIP) | MTP ドラフトストリームへ高優先度 HIP ストリームを割り当て（`gfx1200`/`gfx1201` 既定 ON、`gfx1101` は `=1` で opt-in、`=0` で無効） |
| `STRATA_ATTN_PRE75=1` | `engine/src/kernels/cuda/qsa_decode_attn.cu` | Win / Linux (HIP/CUDA) | PR #540 の Wave32 DPP チャンク化 QSA Decode/Verify Attention カーネル（シャッフル削減・bit-exact；`=0` で標準カーネルへ復帰） |

### 5.2 Wave AA Opt-In Optimizations & Best Practices（全デフォルト OFF・固定 `base_w9` KLD ゲート対象）

> Wave AA の全フラグは既定 OFF（`base_w9` / `zero_kld` では明示 `0` 強制・`ΔKLD = 0.0`）。交互 A/B 計測は `.\tools\BENCH-WAVE-XY-AB-WIN11.ps1 -Arms WaveAA`、長文脈検証は `.\tools\BENCH-LONGCTX-RX7800XT-WIN11.ps1 -Arms WaveAAMatrix` で実行してください。

| 最適化領域 / アーム | 環境変数 / CMake / CLI | 機能概要・設計根拠 |
|---|---|---|
| **KV FP8 ビルド指針（#8089）** | `-DSTRATA_ENABLE_KV_FP8=OFF`（CMake） | `gfx1101`（RDNA3）にはハードウェア FP8 演算器がないため `#8089` に従い FP8 KV を無効化し、`K8V4` / `INT8` KV のネイティブ経路へ集約 |
| **Zen 5 AVX-512 & Large Pages** | Zen 5 AVX-512 + `STRATA_WIN32_LARGE_PAGES=1`（Win11）/ `MADV_HUGEPAGE`（Linux） | Ryzen 7 9700X 向け AVX-512 最適化および 2 MiB Large Pages による TLB ミス削減 |
| **QSA Wave32 / `NQ=16` (`waa_qsa_nq16`)** | `STRATA_SCORES_DX_NQ16=1`, `STRATA_QSA_PATTN_W32=1`, `STRATA_QSA_DECODE_PERMLANE=1` | `NQ=16` ブロックスコア計算、Wave32 Prompt Attention、および `permlane` 活用 QSA Decode Attention |
| **RDNA3 WMMA Swizzle (`waa_wmma_swizzle`)** | `STRATA_RDNA3_WMMA_SWIZZLE=1` | RDNA3 WMMA `GroupSize=8` スウィズル＋`s_setprio` による LDS バンク競合回避と wave スケジューリング優先度制御 |
| **GDN VGPR & ReplaySSM (`waa_gdn_vgpr`)** | `STRATA_GDN_VGPR_VERIFY=1`, `STRATA_GDN_REPLAY_SSM=1` | GDN 検証ステップの VGPR 常駐化および ReplaySSM 経路による MTP 検証時の状態再計算コスト削減 |
| **`q4lite` Router/MTP + Mira (`waa_q4_vram_pack`)** | `STRATA_Q4_BF16_ROUTER=1`, `STRATA_Q4_ELASTIC_MTP=1`（Linux のみ `STRATA_SYSFS_VRAM_ACCOUNTING=1`） | `q4lite` BF16 Router（`#8284`）・Elastic MTP（`#8285`）・Mira `HOT+STAGE` キャッシュ配置 |
| **Hybrid MoE/PLE Overlap (`waa_hybrid_overlap`)** | `STRATA_MOE_SHEXP_EARLY=1`, `STRATA_PLE_PREFETCH_OVERLAP=1`, `STRATA_PLE_PREFETCH_LOOKAHEAD=8` | Shared Expert 先行発行と先読み長 `8` の非同期 PLE プリフェッチ重畳によるレイテンシ隠蔽 |
| **日本語推論ベストプラクティス** | `--spec 2` + `top_k=20` + `DRY`（`presence_penalty=0.0`） | 日本語生成では MTP 窓を `--spec 2` に抑えて受理率と実効 tok/s を両立し、`top_k=20` と `DRY` 反復抑制で自然な日本語品質を維持 |

### 5.3 Core / Memory / Platform Opt-In Flags

| 環境変数 / CMake / CLI | 対象 OS | 機能概要 |
|---|---|---|
| `STRATA_WDDM_ANTI_SAWTOOTH` / `STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB` | **Win11 専用** | 単一リザーブ（既定 `768 MiB`、`=1024` 推奨；`--vram-reserve-mib 1024` 併用可）+ `WddmDxgiReclaimTracker` で `~1.75 GiB` VRAM 回収 |
| `STRATA_WIN32_LARGE_PAGES` | **Win11 専用** | `SeLockMemoryPrivilege` 付与時に 2 MiB Large Pages で MoE アリーナ確保（TLB 圧力 1/512、権限不足時は安全フォールバック） |
| `STRATA_PLE_Q5_1_SIMD` | Win / Linux | Zen 5 AVX-512F / AVX2 `Q5_1` PLE 逆量子化 |
| `STRATA_HOST_EXPERT_SPILLOVER_ONLY` | Win / Linux | VRAM 溢れ分のみホスト側へ保持（32 GB RAM 節約） |
| `STRATA_EXP8_DYN_LDS_NT` | Win / Linux | 単一トークン decode 時の動的 LDS チャンク幅縮小（LDS 1/4 化） |
| `STRATA_RDNA_Q6K_V2` | Win / Linux | RDNA3 Wave32 向け 64-bit VDR=2 `Q6_K` LM Head MMVQ |
| `STRATA_I8_IQ_DOWN` | Win / Linux | i-quant down 射影（`IQ3_XXS` 等）の int8 プリフィルカーネル化 |
| `STRATA_NATIVE_ROUTER_256` | Win / Linux | 256×8 バッチ化ネイティブルーター（`-240` launches/step @ `T=4`） |
| `STRATA_GDN_MMA` | Win / Linux | Wave32 BF16→FP32 16×16×16 WMMA チャンク化 GDN プリフィル |
| `STRATA_KV_ROT` | Win / Linux | `K8V4` / `INT8` KV キャッシュへの Hadamard 回転適用 |
| `STRATA_PF_VRAM_CAP_MIB` | Win / Linux | プリフィル作業領域の VRAM 上限キャップ（例: `2048` MiB） |
| `STRATA_QWEN4_SUBWARP` / `STRATA_QWEN4_DRAFT_HEAD2` | Win / Linux | Qwen4 サブワープ分割カーネル最適化 / MTP ドラフトヘッド 2-way 最適化 |
| `-DSTRATA_IQ3_SWAR_NEG=ON` | CMake (GPU) | PR #8517 SWAR 符号反転（`IQ3_XXS` / `IQ3_S` デクォント最適化） |
| `STRATA_LM_HEAD_LORA_PATH` | Win / Linux | `.lhl` 形式 `output.weight` LoRA（LPFchan 等）の適用 |
| `STRATA_QSA_PHOTON_HIP=1` | Win / Linux (`gfx1101`) | Wave32 PHOTON-Hopfield 残差フック（`QsaAttnPools` 永続 atom bank 配線待ちのため現在は標準マージへ安全フォールバック、`ΔKLD=0.0`） |
| `--script-ban-file PATH` | Win / Linux | 静的 `-inf` `logit_bias` による `0.00 ms` 外国字混入ガード |

## 6. Secondary / Optional: Linux Bare-Metal (Ubuntu 24.04.5 LTS + ROCm 10.2.0 / KFD)

Linux Bare-Metal デュアルブート環境は**セカンダリ／任意**として引き続きサポートしています。詳細は [`docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md`](docs/AGY_LINUX_ROCM102_VERIFICATION_RUNBOOK.md) を参照してください。

| 項目 | **Windows 11 (WDDM・主)** | Linux Bare-Metal (KFD・任意) |
|---|---|---|
| 実効 VRAM 上限（iGPU 出力時） | **`14.50 GiB`** (`STRATA_HIP_SAFE_CAP_MIB=14848`) | `15.25〜15.50 GiB` (`15616` / `15872`) |
| 実効 Host RAM 上限（32 GB DDR5） | **`25.50 GiB`** (`STRATA_RAM_SAFE_CAP_MIB=26112`) | `~20.68 GiB`（512K 時） |
| HIP Graph (`STRATA_HIP_GRAPH`) | **`0`**（WDDM 必須） | `1`（KFD AQL doorbell） |
| 32 GB RAM での `Q5_1` PLE | `--ple-io ram` + `STRATA_PLE_RAM_NOPIN=1` + `SeLockMemoryPrivilege` | `mlock` + 2 MiB `MADV_HUGEPAGE` |
| 常駐化 | **`INSTALL-WIN11-TASK-SERVICE.ps1`**（Task Scheduler） | `INSTALL-SYSTEMD-USER-SERVICE.sh`（`systemd`） |

```bash
# (Optional) Ubuntu 24.04.5 LTS + ROCm 10.2.0 Quick-Start
chmod +x tools/*.sh
./tools/SETUP-UBUNTU2404-ROCM102-RX7800XT.sh --apply
./tools/DOWNLOAD-QWEN4-STACK-LINUX.sh
./tools/AGY-VERIFY-RX7800XT-LINUX.sh --write-report
./tools/SERVE-RX7800XT-LINUX.sh --profile 256k-coding --host 127.0.0.1 --port 8080
./tools/INSTALL-SYSTEMD-USER-SERVICE.sh --profile 256k-coding --host 127.0.0.1 --port 8080 --enable
```

## 7. Tier S/A Universal Core & Dual-OS (Win11 / Ubuntu ROCm)

Qwen4-35B-A3B 向け最適化資産を 2027 年以降の次世代モデル（Gemma 5 / Qwen 5 等）へそのまま継承するための **Tier S（モデル非依存 100% 汎用）/ Tier A（アーキテクチャ系汎用）コア群** および **Win11 / Ubuntu ROCm Dual-OS 運用索引** です（全エンジンヘッダは opt-in 既定 OFF）。

| 区分 | ファイル | 役割・対象 |
|---|---|---|
| **設計・ガバナンス** | [`docs/RX7800XT_COMMON_CORE_ARCHITECTURE.md`](docs/RX7800XT_COMMON_CORE_ARCHITECTURE.md) | Tier S / A / B 3 階層ポータビリティ基準・Stop-Line 定義 |
| **統合ブループリント** | [`docs/RX7800XT_WORLD_COMBINATION_SYNTHESIS_R32.md`](docs/RX7800XT_WORLD_COMBINATION_SYNTHESIS_R32.md) | Round 32 最適化合成ブループリント（TurboQuant / DuoAttention / SpecVocab / MoE 先読み） |
| **Dual-OS 移行ガイド** | [`docs/research/rx7800xt-linux-rocm-vs-win11-migration-2026-12-09.md`](docs/research/rx7800xt-linux-rocm-vs-win11-migration-2026-12-09.md) | Native Ubuntu 24.04.5 + ROCm 10.2.0 (KFD) vs Win11 WDDM 3.2 比較・`D:`/`K:` モデル共有移行ガイド |
| **Tier S (L1–L5)** | [`engine/src/kernels/hip/gfx1101_fused_dequant_gemv.cuh`](engine/src/kernels/hip/gfx1101_fused_dequant_gemv.cuh) / [`gfx1101_universal_wmma_prefill.cuh`](engine/src/kernels/hip/gfx1101_universal_wmma_prefill.cuh) / [`gfx1101_kv_k8v4_hadamard.cuh`](engine/src/kernels/hip/gfx1101_kv_k8v4_hadamard.cuh) / [`gfx1101_spec_verify_smallbatch.cuh`](engine/src/kernels/hip/gfx1101_spec_verify_smallbatch.cuh) / [`win11_wddm_fixed_arena.hpp`](engine/src/platform/win11_wddm_fixed_arena.hpp) | `gfx1101` Wave32 融合 dequant-GEMV、ダブルバッファ WMMA プリフィル、汎用 `k8v4` Hadamard KV & 60-CU Split-KV、`K=2..4` 投機検証、Win11 WDDM 3.2 固定プールアリーナ |
| **Tier A (L7–L8)** | [`engine/src/ngram/zen5_avx512_table_lookup.hpp`](engine/src/ngram/zen5_avx512_table_lookup.hpp) / [`engine/src/kernels/hip/gfx1101_hybrid_attn_traits.cuh`](engine/src/kernels/hip/gfx1101_hybrid_attn_traits.cuh) | Zen 5 AVX-512 汎用 RAM テーブル & CP-DMA、ハイブリッド Linear (GDN/Mamba-2/GLA) + Sparse (QSA/CSA2) Wave32 `v_dot4_i32_i8` トレイト |
| **自動パッカー (L6)** | [`tools/universal_rx7800xt_packer.py`](tools/universal_rx7800xt_packer.py) | モデル非依存 `14.50 GiB` VRAM / `25.50 GiB` RAM 厳密 0-SSD 自動バジェット算出・検証 |
| **Day-0 評価・CI (L9–L10)** | [`tools/day0_universal_eval_harness.py`](tools/day0_universal_eval_harness.py) / [`tools/verify_hip_prototypes.py`](tools/verify_hip_prototypes.py) / [`tools/ci_hardware_free_all.py`](tools/ci_hardware_free_all.py) | Day-0 KLD/Roofline/電力評価、Tier S/A/B ガバナンス検証、統一ハードウェア非依存 CI オーケストレータ |
| **シミュレータ・ログ** | [`tools/spec_vocab_optimizer.py`](tools/spec_vocab_optimizer.py) / [`tools/ddr5_moe_prefetch_sim.py`](tools/ddr5_moe_prefetch_sim.py) / [`PROGRESS.md`](PROGRESS.md) | SpecVocab 検証コスト最適化、DDR5→VRAM MoE 先読みシミュレータ、Wave 1〜Round 33 全開発履歴 |
