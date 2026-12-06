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

## 3. Windows 11 (ROCm 10.2) ハード不変条件 & ベンチマーク

- **必須不変条件**: `GPU_MAX_HW_QUEUES` 未設定、`STRATA_HIP_GRAPH=0`、`STRATA_HIP_SAFE_CAP_MIB=14848`、`STRATA_WDDM_MARGIN_MIB=1024`（または `STRATA_WDDM_ANTI_SAWTOOTH=1`）、`STRATA_PREFILL_CPU_SHARE=0`、`STRATA_PLE_AUTO_RAM=0`、`STRATA_ARENA_RAM_FALLBACK=0`。
- 一括 A/B 検証: `tools/BENCH-GSQ-RCO-IQ3XXS-WIN11.ps1 -PleMode Q5_1 -Preset ABMatrix`

## 4. Complete Opt-In Flag Reference（全デフォルト OFF・ΔKLD = 0）

| 環境変数 | 対象 OS | 機能概要 |
|---|---|---|
| `STRATA_WDDM_ANTI_SAWTOOTH` | **Win11 専用** | 単一マージン `768 MiB` + `WddmDxgiReclaimTracker` で `~1.75 GiB` VRAM 回収 |
| `STRATA_PLE_Q5_1_SIMD` | Win / Linux | Zen 5 AVX-512F / AVX2 `Q5_1` PLE 逆量子化 |
| `STRATA_HOST_EXPERT_SPILLOVER_ONLY` | Win / Linux | VRAM 溢れ分のみホスト側へ保持（32 GB RAM 節約） |
| `STRATA_EXP8_DYN_LDS_NT` | Win / Linux | 単一トークン decode 時の動的 LDS チャンク幅縮小（LDS 1/4 化） |
| `STRATA_RDNA_Q6K_V2` | Win / Linux | RDNA3 Wave32 向け 64-bit VDR=2 `Q6_K` LM Head MMVQ |
| `STRATA_I8_IQ_DOWN` | Win / Linux | i-quant down 射影（`IQ3_XXS` 等）の int8 プリフィルカーネル化 |
| `STRATA_NATIVE_ROUTER_256` | Win / Linux | 256×8 バッチ化ネイティブルーター（`-240` launches/step @ `T=4`） |
| `STRATA_GDN_MMA` | Win / Linux | Wave32 BF16→FP32 16×16×16 WMMA チャンク化 GDN プリフィル |
| `STRATA_LM_HEAD_LORA_PATH` | Win / Linux | `.lhl` 形式 `output.weight` LoRA（LPFchan 等）の適用 |
| `--script-ban-file PATH` | Win / Linux | 静的 `-inf` `logit_bias` による `0.00 ms` 外国字混入ガード |
