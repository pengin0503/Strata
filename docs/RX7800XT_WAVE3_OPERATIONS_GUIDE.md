# RX 7800 XT (`gfx1101`) Wave 3 Linux 運用ランブック（Day-1 → Priority 5）

**対象環境**: AMD Radeon RX 7800 XT (`gfx1101`) + Ryzen 7 9700X (iGPU `gfx1036` 表示分離) + 32 GB DDR5-5600 / Ubuntu 24.04.5 LTS + apt ROCm 10.2 (`amdrocm10.2-gfx1101`, `amdrocm-core-sdk10.2-gfx1101`)

> **Dual-OS 厳格分離ルール**: 本ランブックは Ubuntu 24.04.5 LTS 向けです。Windows 11 (`[Win11-WDDM-ROCm10.2]`, `14848 MiB`, `STRATA_HIP_GRAPH=0`) の `2026-12-07` 実測アンカーを上書きせず、必ず `[Linux-ROCm10.2-headless]` (`15872 MiB`) または `[Linux-ROCm10.2-display]` (`15360 MiB`) タグで比較記録します。`amdgpu-install` および `HSA_OVERRIDE_GFX_VERSION` は使用禁止です。

## 1. Pre-Flight（環境診断と Headless 15872 MiB 確認）

```bash
bash tools/ROCM-ENV-DOCTOR-LINUX.sh --json
bash tools/DETECT-GFX1101-HEADLESS-LINUX.sh
```

Ryzen 7 9700X iGPU (`gfx1036`) に Linux 画面出力を分離することで、RX 7800 XT は Headless `STRATA_HIP_SAFE_CAP_MIB=15872` (`15.50 GiB`, Display 構成比 `+512 MiB` / Win11 比 `+1,024 MiB`) が解放されます。配線・BIOS 手順は [`RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`](./RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md) を参照してください。

## 2. Day-1 一括オーケストレータ（Priority 1 → 4）

まずは安全な `--dry-run` で全ステージの実行計画を確認し、問題なければ `--execute --stage all` で一括実行します。

```bash
bash tools/LINUX-DAY1-FULL-SUITE.sh --dry-run --stage all
bash tools/LINUX-DAY1-FULL-SUITE.sh --execute --stage all --profile headless
```

- **Stage 1**: Headless `gfx1101` 検出 + ROCm 10.2 Env Doctor
- **Stage 2**: クリーン Linux ROCm 10.2 ビルド確認（`engine/src/q4lite/*.cu` 無変更）
- **Stage 3**: `STRATA_HIP_GRAPH=0` vs `1` A/B スイープ (`tools/ROCM-HIPGRAPH-AB-LINUX.sh`)
- **Stage 4**: 40 層 Verify Window プロファイリング + 電力・温度・電気代 + Win11 A/B レポート + セッション記録

## 3. 電力・温度サーマルゲート＆電気代計算（31 JPY/kWh）

ROCm 10.2 の `amd-smi` ([AMD SMI CLI Docs](https://rocm.docs.amd.com/projects/amdsmi/en/latest/how-to/amdsmi-cli-tool.html)) と `lm-sensors` (`sensors -j`, [sensors-linux-cpu-temperature](https://www.linuxmaster.jp/linux_skill/2026/12/sensors-linux-cpu-temperature.html)) を統合解析し、`31 JPY/kWh` 基準で 1 時間・24 時間・月間・100 万トークンあたりの電気代と `tok/J` を算出します。

```bash
python3 tools/rocm_power_thermal_cost.py --live --tok-s 135.0 --jpy-per-kwh 31
```

- **安全温度上限（超過で exit 2）**: 9700X `Tctl <= 90°C` / iGPU `edge <= 80°C` / RX 7800 XT `edge <= 85°C`, `junction <= 105°C`, `mem <= 95°C`

## 4. Priority 5 長文コンテキスト（96K / 192K / 256K + Needle 3/3）

```bash
bash tools/LINUX-LONGCTX-NEEDLE-BENCH.sh \
  --execute --contexts 96k,192k,256k \
  --vram-cap-mib 15872 --needles 3 \
  --json-out /tmp/longctx_summary.json
```

各コンテキスト前後で `/proc/vmstat` の `pswpin`/`pswpout` 差分を監視し、**Swap 差分 = 0（厳格 0-SSD）** を強制します。

## 5. KLD / Needle 回帰ガードと Linux vs Win11 自動 A/B レポート

```bash
python3 tools/agy_kld_regression_guard.py \
  --kld 0.0018 --needle-passed 3 --needle-total 3 \
  --swap-in-delta 0 --swap-out-delta 0 \
  --os-tag "[Linux-ROCm10.2-headless]" --context-len 256k

python3 tools/linux_vs_win11_ab_reporter.py --input /tmp/linux_runs.jsonl --format markdown
```

## 6. PR #24 準備状況ダッシュボード

```bash
python3 tools/agy_pr24_readiness_report.py --format markdown
```

関連ドキュメント: [`NEXT_ACTION.md`](./NEXT_ACTION.md) / [`AGY_LINUX_COLDSTART_PLAYBOOK.md`](./AGY_LINUX_COLDSTART_PLAYBOOK.md) / [`RX7800XT_MEASURED_LEDGER.md`](./RX7800XT_MEASURED_LEDGER.md)
