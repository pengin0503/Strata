# RX 7800 XT (`gfx1101`) Wave 25 メガスプリント 実装＆検証レポート

- **実施日**: 2026-12-05
- **ベースブランチ**: `rx7800xt-opt` (`6c0b1bb9`, Wave 24)
- **統合PRブランチ**: `feat/wave25-rx7800xt-mega-sprint`
- **ターゲット構成**: Windows 11 / AMD Ryzen 7 9700X (Zen 5, AVX-512) / 32 GB DDR5-5600 / AMD Radeon RX 7800 XT (16 GB VRAM, `gfx1101`, 定格動作・OCなし)
- **厳守ルール**: 全新規スイッチは既定 OFF (opt-in)、`ink_*` 一切非改変、Zero-Spill、0 B 追加 SSD I/O、リリース/タグなし、`GPU_MAX_HW_QUEUES` は設定しない（`1` は 16K Prefill -38%、`6` は TheRock #9306 ハング）。

---

## 1. 実装トラック一覧（全 10 トラック）

| Track | カテゴリ | 主な変更ファイル / パッチ | 狙い・精度 |
| :---: | :--- | :--- | :--- |
| **1** | **Qwen4-35B-A3B DFlash 2 受入率 0/1275 完全修正** | `engine/include/strata/core/tap_plan.hpp`, `patches/wave25_dflash2_qwen4_parity.patch`, `patches/wave25_core_headers_and_tools.patch` | 3大 FATAL バグ（① `attn_part_*` の `kDf2Kv`→`nkv` VRAM OOB 修正、② `record_block()` の `dyn_cols=512`/`dyn_half=256` 化、③ `--draft-tap block-input` の Verifier＋Prefill 両対応）＋パッカー `conv` バグ修正。上流 PR #8115/#8149 相当の 4.47 tok/round（受入率 55–70%+）回復を狙う。 |
| **2** | **上流 PR #8139 移植 (`STRATA_GFX1101_DECODE_BUNDLE=1`)** | `patches/wave25_core_headers_and_tools.patch` (`gfx11_extra.hpp`, `gfx11_extra_test.cpp`) | `gfx1101` 専用 opt-in バンドル（`STRATA_QSA_ROWS=1` + `STRATA_VERIFY_QDEDUP=1`）。Windows 危険な `ADAPT_OVERLAP` と 60-CU 非互換 `GR_FUSED` は除外。**Bitwise-exact (`ΔKLD = 0`)**。 |
| **3** | **上流 PR #8123 (`STRATA_MMVF_WAVE=1`) & #8122 (`STRATA_Q8_WAVE=1`)** | `patches/wave25_rdna3_wave32_and_kernels.patch`, `engine/src/kernels/{mmvf,q8}_wave_parity.cpp` | 1 Wave32 / 行（LDS 0 B・バリア 0 回）の BF16 / Dense Q8_0 GEMV。Wave64 安全ガード＆Windows パリティテスト修正込み。**Bitwise-exact (`ΔKLD = 0`)**。 |
| **4** | **RDNA3 (`gfx1101`) 深層カーネル最適化群** | `patches/wave25_rdna3_wave32_and_kernels.patch`, `patches/wave25_core_headers_and_tools.patch` | `STRATA_ATTN_RDNA3_DPP=1` (NC=4 DPP QSA attn, `ΔKLD=0`)、`STRATA_KV_Q8_RDNA3_WIDE=1` (8-wide gather, `ΔKLD=0`)、`STRATA_DP4A_R2=1` (2-rows/wave, `ΔKLD=0`)、`STRATA_DP4A_K_USE_DSY=1` (Q4_K/Q5_K `ds.y` 経路, `ΔKLD ≤ 0.0005`)。 |
| **5** | **SAM ドラフタ修正 & 不偏 EMA 動的 spec 制御** | `engine/include/strata/spec/sam_drafter.hpp`, `engine/src/spec/sam_drafter_test.cpp`, `engine/src/spec/adaptive_spec_test.cpp` | `SamDrafter` の `advance_match` 先行順序修正・`prev_pos` 退避・`propose_after()`・`SamLookupSource`・65K スライディング上限、および `ja` (~49%) → `k=1..2` / `code` (~76%) → `k=4` へ収束する `UnbiasedAdaptiveSpecController`（`min_dwell=8`, `gamma=0.90`）。 |
| **6** | **PLE ホットトークン RAM キャッシュ & Zen 5 整列** | `patches/wave25_rdna3_wave32_and_kernels.patch` (`ple_reader.cpp`), `patches/wave25_core_headers_and_tools.patch` (`kq_avx512.cpp`) | `STRATA_PLE_HOT_CACHE_MB`（最大 512 MiB ハードキャップ、2の冪乗マスク＋8-way Tree-PLRU＋2-bit 頻度保護）＋ `STRATA_PLE_HOT_SCAN_GUARD=1`。`Q51Exp` / `Q80Exp` の 64B 整列。 |
| **7** | **Qwen4-27B Day-0 Ready アーキテクチャ一式** | `engine/include/strata/core/geometries/q4_27b_dense.hpp`, `patches/wave25_core_headers_and_tools.patch`, `tools/qwen4_27b_day0_setup.py`, `tools/LAUNCH-QWEN4-27B.ps1`, `strata-qwen4-27b-day0.template.json`, `tools/test_qwen4_27b_day0.py` | Qwen4-27B Dense リリース当日に即稼働できる 3モード自動検出（`HYBRID_GDN_QSA` / `HYBRID_GDN_FULL` / `PURE_DENSE_FULL`）、`attn_output_gate` & FP8 ガード、16GB VRAM Zero-Spill プランナー、Day-0 ランチャー。 |
| **8** | **上流 PR #8118 (`run_context.py` 統一)** | `terminal/strata_control/run_context.py`, `patches/wave25_pr8118_run_context.patch`, `terminal/tests/terminal/test_run_context.py` | `--max-context` / `--max-ctx` / `--ctx` / `--context` の読取を統一し、Desktop App の設定不一致による再インストールループを解消。 |
| **9** | **Windows 11 ランチャー・テンプレート・レジストリ統合** | `strata-qwen4-balanced.template.json`, `tools/LAUNCH-QWEN4-BALANCED.ps1`, `tools/launch-strata-desktop-qwen4.bat`, `patches/wave25_settings_register.patch` | `GPU_MAX_HW_QUEUES` 汚染を完全除去、`--prefill 8192/16384`・256K・DFlash2 `block-input`・`alesha-v3` 環境変数制御・Wave 25 opt-in 13スイッチをレジストリ登録。 |
| **10** | **Wave 25 統合検証ハーネス** | `tools/test_wave25_invariants.py`, `engine/tests/wave25_all_features_test.cpp`, `tools/apply_wave25_patches.ps1`, `tools/VERIFY-WAVE25-RX7800XT.ps1`, `bench-results/run_wave25_mega_sweep.py` | サンドボックス即時テスト群＋Windows 11 実機ワンコマンド（パッチ自動適用→ビルド→Zero-Spill監査→A/Bメガスイープ）。 |

---

## 2. Windows 11 + RX 7800 XT 実機での次の一手（ワンコマンド検証）

```powershell
# 1. パッチ自動適用 + テスト + Zero-Spill監査 + HIPビルド + Wave 25 A/Bメガスイープを一括実行
pwsh -ExecutionPolicy Bypass -File K:\Strata\tools\VERIFY-WAVE25-RX7800XT.ps1 -BuildHip -RunSweep

# 2. DFlash2 パリティ修正の即効確認（Wave 24 再現コマンド）
python K:\Strata\bench-results\run_wave24_dflash2.py

# 3. Qwen4-27B リリース当日（Day-0）の事前チェック＆起動設定生成
pwsh -ExecutionPolicy Bypass -File K:\Strata\tools\LAUNCH-QWEN4-27B.ps1 -ModelPath "K:\Qwen4-27B\qwen4-27b-iq3s.gguf" -MaxContext 131072 -DryRun
```
