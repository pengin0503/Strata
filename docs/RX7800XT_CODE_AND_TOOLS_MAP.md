# `strata-RX7800XT` コード・スクリプト・テスト・スキル統合マップ（SSOT）

- **最終更新**: `2026-12-10`
- **対象環境**: AMD Radeon RX 7800 XT（`gfx1101`, 16 GiB VRAM）+ Ryzen 7 9700X + **Ubuntu 24.04.5 LTS + apt ROCm 10.2**
- **方針**: 既存の履歴・実験ファイルは**一切削除せず保持**しつつ、将来のセッション（`agy` 等）が重複スクリプトや巨大ファイルを開いてトークンを浪費しないよう、**「今使う正本」「重複スクリプトの使い分け」「保護パス」「Win11 専用」「実験アーカイブ」「上流専用（読まない）」**を 1 枚に整理する。
- **姉妹ドキュメント**: ドキュメント分類は `docs/RX7800XT_MASTER_INDEX.md` を参照。

---

## 0. 巨大ファイル・トークン消費トラップ（全読込禁止）

以下のファイルは単体で数万〜数十万トークンを消費するため、必要な関数・キーのみ局所検索（grep）し、**丸ごと読込しないこと**：

| ファイル | サイズ | 理由・扱い |
| --- | --- | --- |
| `terminal/setup.py` | **800 KB** | 上流ビルド定義の塊。全読込厳禁 |
| `docs/DETAILS.md` | **207 KB** | 上流一般仕様。RX 7800 XT 最適化では不要 |
| `tools/cuda_spill_baseline.json` | **108 KB** | NVIDIA CUDA 専用スピル基準値。読込不要 |
| `docs/research/rx7800xt-qwen4-optimization-master-guide.md` | **94 KB** | 旧世代マスターガイド（知見は SSOT へ統合済み） |
| `docs/RX7800XT_WORLD_BEST_OPTIMIZATION_BLUEPRINT.md` | **91 KB** | 旧統合設計（知見は SSOT へ統合済み） |
| `patches/rx7800xt_breakthrough_phase_*.patch`（計 4 本） | **157 KB** | 過去フェーズの履歴パッチ。適用済み・アーカイブ |
| `PROGRESS.md` | **55 KB** | 累積作業ログ。末尾の直近エントリのみ参照 |
| `configs/rx7800xt_universal_presets.json` | **48 KB** | プリセット定義 JSON。該当モデルキーのみ参照 |

---

## 1. ディレクトリ別ステータス早見表（リポジトリ全体）

| パス | 区分 | RX 7800 XT Ubuntu での扱い |
| --- | --- | --- |
| `engine/src/mix/`, `kernels/`, `q4lite/`, `split/`, `inkling2/` | **保護カーネルパス** | **許可なく改変禁止**（実測検証済みコアおよび不変ガード対象） |
| `engine/src/prefill/`, `core/`, `spec/`, `plan/`, `quant/`, `ngram/`, `program/`, `platform/`, `artifact/` | **現役エンジン層** | Phase C（Prefill WMMA/LDS、GDN、投機復号、60-CU 自動チューニング）の設計・拡張対象 |
| `engine/src/ling32/`, `image/`, `qwen35/`, `tp/` | **上流専用 / 非対象** | マルチ GPU（`tp/`）・画像生成・旧モデル専用。原則触れない |
| `terminal/serve/`, `terminal/strata_cli/`, `terminal/strata_control/`, `terminal/bench/` | **現役 CLI / Serve 層** | `--serve` 連携（`server.py` の `import random` 修正、PR #25 `mix_serve_adapter.py` 等） |
| `terminal/setup.py`, `terminal/requirements-nvfp4-local.txt`, `terminal/crates/`, `terminal/ref/` | **上流ビルド / 非対象** | NVFP4（NVIDIA 専用）や上流パッケージ構成。原則触れない |
| `app/host/src/components/rx7800xt/`, `app/host/src/lib/`, `app/host/src/screens/` | **現役 Desktop UI 層** | Ubuntu Tauri デスクトップアプリ本体（PR #25 でバー/スライダー/再ロード/思考パネル実装済み） |
| `tools/`（約 175 ファイル） | **混在（下記 §2 で厳密分類）** | 現役 Ubuntu コア約 25 本のみ使用。重複・Win11・上流ツールに注意 |
| `tests/`（約 100 ファイル） | **混在（下記 §3 で厳密分類）** | ハードウェア非依存 CI + Desktop `.test.mjs` が現役。`test_hip_proto_*` 16 本は実験履歴 |
| `.agents/rules/`, `.agents/skills/` | **エージェント規約・スキル** | 下記 §4 で Ubuntu 現役 vs Win11 専用を分離 |
| `patches/`（4 `.patch` + `wave_aa/ow/y/z/`） | **履歴アーカイブ** | 過去の突破パッチ群。**削除せず保持**、新規適用は不要 |
| `bench-results/` | **実測履歴アーカイブ** | 過去実測の一次データ。新規比較時のみ該当 JSON を参照 |
| ルート直下の旧レポート 2 本（`agy_rx7800xt_wave15_followup_report.md` 21 KB, `agy_wave10_to_wave15_bench_report.md` 11 KB） | **履歴アーカイブ** | Wave 10–15 完了記録。削除不要だが通常探索では開かない |
| ルート直下の Win11 バッチ 2 本（`START-HERE.bat`, `UPDATE.bat`） | **Win11 専用** | Ubuntu では実行・読込不要 |

---

## 2. `tools/`（約 175 ファイル）の完全仕分けと「正本」ガイド

### 2.1 現役 Ubuntu RX 7800 XT コア（今使う最小セット）

| 用途 | 正本ファイル |
| --- | --- |
| **環境構築・診断** | `SETUP-UBUNTU2404-ROCM102-RX7800XT.sh`, `SETUP-LINUX-ZERO-SSD-SYSCTL.sh`, `ROCM-ENV-DOCTOR-LINUX.sh`, `CHECK-TELEMETRY-DEPS-LINUX.sh`, `DETECT-GFX1101-HEADLESS-LINUX.sh`, `MOUNT-WIN-K-MODELS-RO-LINUX.sh`, `AGY-LINUX-ONECLICK-BOOTSTRAP.sh` |
| **ビルド・起動** | `BUILD-STRATA-LINUX-ROCM102.sh`, `BUILD-TAURI-DESKTOP-LINUX.sh`, `LAUNCH-TAURI-DESKTOP-LINUX.sh`, `SERVE-RX7800XT-LINUX.sh` |
| **実測・A/B・ゲート** | `BENCH-XESTRATA-MIX-S-AB.sh`, `BENCH-SUSTAINED-10M-RX7800XT-LINUX.sh`, `LINUX-LONGCTX-NEEDLE-BENCH.sh`, `ZERO-SPILL-AUDIT-LINUX.sh`, `ROCM-HIPGRAPH-AB-LINUX.sh`, `TUNE-HIPBLASLT-SAFE-LINUX.sh` |
| **ハードウェア非依存 CI・監査** | `ci_hardware_free_all.py`, `agy_bottleneck_hunter.py`, `agy_dead_end_checker.py`, `agy_kld_regression_guard.py`, `audit_rdna3_roofline.py`, `sync_lgplv3_licenses.py`, `rocm_verify_window_profiler.py`, `rocm_power_thermal_cost.py`, `strata_zero_config_autotuner.py`, `think_budget_sweep.py` |

### 2.2 重複・機能被りスクリプトの「正本 vs 旧版」使い分け（削除せず迷いをなくす）

| 機能領域 | 正本（こちらを使う） | 併存している旧版・別系統（履歴保持） | 使い分け理由 |
| --- | --- | --- | --- |
| **Linux Desktop 起動** | `tools/LAUNCH-TAURI-DESKTOP-LINUX.sh`（1.6 KB） | `tools/LAUNCH-STRATA-DESKTOP-LINUX.sh`（22 KB） | Tauri 本番ランチャーを正本に統一。22 KB 版は旧多機能ラッパーとして履歴保持 |
| **hipBLASLt チューニング** | `tools/TUNE-HIPBLASLT-SAFE-LINUX.sh`（1.9 KB） | `tools/TUNE-HIPBLASLT-GFX1101-LINUX.sh`（29 KB） | 安全キャップ付き軽量版を正本とし、29 KB 版は詳細ベンチ参照時のみ使用 |
| **VRAM / Dual-OS プロファイル計算** | `tools/strata_zero_config_autotuner.py`（および `rx7800xt_dual_os_profile.py`） | `rx7800xt_dual_os_ab.py`, `rx7800xt_dual_os_vram_packer.py`, `rx7800xt_first_boot_ab.py`, `rx7800xt_os_profile_generator.py`, `universal_rx7800xt_packer.py`, `vram_planner_rx7800xt.py`, `vram_ram_packer_512k.py`（計 7 本） | 計算ロジックが複数ファイルに分散しているため、新規参照・改修は `strata_zero_config_autotuner.py` を単一正本にする |

### 2.3 Win11 専用ツール（Ubuntu では実行・読込不要）
- `.ps1` / `.bat` 群（20+ 本）: `AGY-BENCH-PR12-PR18-WIN11.ps1`, `APPLY-PHASE-BC-PATCH-WIN11.ps1`, `BENCH-*-WIN11.ps1`, `BUILD-TAURI-DESKTOP-WIN11.ps1`, `LAUNCH-QWEN4-*.ps1`, `RUN-PR11-THINK-PRESETS-WIN11.ps1`, `RUN-THINK-BUDGET-SWEEP-WIN11.ps1`, `strata_win11_os_tune.ps1`, `zero_spill_audit.ps1`, `ci_phase0_invariants.ps1`, `BENCH.bat`, `BUILD-CUSTOM-APP.bat`
- Python: `win11_hwinfo_telemetry.py`

### 2.4 実験・非 `mix-s`・履歴プロトタイプ（削除せずアーカイブ扱い）
- 旧 Wave パッチ適用: `APPLY-WAVE-AA-PATCHES.sh`, `APPLY-WAVE-OW-PATCHES.sh`, `APPLY-WAVE-Z-PATCHES.sh`
- 非対象モデル・研究試作: `plamo3_translation_proxy.py`, `strata_gemma4_profile.py`, `qwen4_27b_day0_setup.py`, `frontier_200b_benchmark_gate.py`, `rlm_10m_context_runner.py`, `wudi_harc_moe_merge.py`, `ddr5_moe_prefetch_sim.py`, `ple_moe_bus_coprefetch.py`, `deepconf_v1_infer.py`, `tts_best_of_n.py`, `tts_ttrsi.py`, `shinkaevolve_gfx1101_eval.py`

### 2.5 上流メンテナンス専用（RX 7800 XT 最適化では触れない）
- `check`, `check_cuda_spills.py`, `cuda_spill_baseline.json`（108 KB）, `check_no_ggml.py`, `check_no_mmq.py`, `check_vendored.py`, `check_isa_guard.py`, `check_links.py`, `capability_table.py`, `release_manifest.py`, `settings_register.py`, `hy4/`, `hy4_flash/`, `kvq-*`, `nix/`, `docker/`, `packaging/`, `squant/`

---

## 3. `tests/`（約 100 ファイル）の分類

| 区分 | 対象ファイル | 扱い |
| --- | --- | --- |
| **現役ハードウェア非依存 CI テスト** | `test_ci_hardware_free_all.py`, `test_rx7800xt_repo_invariants.py`, `test_lgplv3_notice_and_sync.py`, `test_agy_dead_end_checker.py`, `test_agy_kld_regression_guard.py`, `test_audit_rdna3_roofline.py`, `test_strata_zero_config_autotuner.py`, `test_thinking_budget_v2.py`, `test_core_thinking_budget_v2_wiring.py`（＋PR #25 の `test_mix_serve_adapter.py`, `test_phase_c_wave8_11_gates.py`, `test_mix_serve_desktop_parity.py`） | PR マージ前に常時パス必須 |
| **現役 Desktop UI テスト（23 本）** | `rx7800xt-*.test.mjs`, `store-raf-flush.test.mjs` | Ubuntu Desktop UI 変更時に実行 |
| **Win11 専用テスト（1 本）** | `wddm_vram_supervisor_test.mjs` | Windows WDDM 専用。Ubuntu 改修時は対象外 |
| **実験 HIP プロトタイプ仕様テスト（16 本）** | `test_hip_proto_*.py`（16 ファイル） | 過去のカーネル試作・失敗知見の記録。**削除せずアーカイブ扱い**（現行 `mix-s` ランタイムとは独立） |

---

## 4. `.agents/`（ルール・スキル）の整理

| パス | 区分 | 扱い |
| --- | --- | --- |
| `.agents/rules/dual-os-invariants.md`, `.agents/rules/gfx1101-kernels.md` | **現役必須ルール** | 毎セッション厳守（0-SSD、Dual-OS VRAM 分離、保護カーネルパス） |
| `.agents/skills/linux-*`, `dead-end-audit`, `log-result`, `rx7800xt-real-hw-autofix`, `session-resume`, `zero-config-autotune`（計 13 スキル） | **現役 Ubuntu スキル** | Ubuntu 24.04 + ROCm 10.2 作業時に使用 |
| `.agents/skills/win11-bench`, `.agents/skills/win11-build`（計 2 スキル） | **Win11 専用** | Ubuntu 作業時はスキップ |
