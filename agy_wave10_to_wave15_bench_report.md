# Antigravity (`agy`) 実機ビルド＆実測レポート（Wave 10〜15 / PR #3〜PR #7 全統合）

- 実施日: 2026-12-05
- 対象リポジトリ: `pengin0503/Strata`（検証ブランチ: `verify/wave10-to-wave15-rx7800xt`, ベース: `origin/rx7800xt-opt`）
- 実機環境: Windows 11 / Radeon RX 7800 XT (`gfx1101`, 16 GB VRAM, 定格クロック厳守) / Ryzen 7 9700X / 32 GB DDR5 / ROCm 10.2 (`K:\Strata\.rocm-win`)
- 厳守環境変数: `HIP_VISIBLE_DEVICES=0`, `GPU_MAX_HW_QUEUES=1`, `STRATA_PARTIAL_PIN_GIB=13.42`

---

## 1. PR #3〜#7 マージ・6 パッチ適用・Phase 2 単体テスト・Phase 3 Ninja ビルド成否

| 項目 | 結果 | 詳細・備考 |
|---|---|---|
| **PR #3〜#7 マージ** | **PASS (5/5)** | `feat/qwen4-v7-master-wave10-plus`, `feat/qwen4-v7-batch2-native-router-and-phase-x`, `feat/qwen4-v7-batch3-quality-gate-and-l24-probe`, `feat/qwen4-v7-engine-deep-and-phase-xz`, `feat/wave15-rx7800xt-fusions-and-wddm-supervisor` をコンフリクト 0 で統合 |
| **6 統合パッチ適用** | **PASS (6/6)** | Wave 10 (3本)・Wave 13 (1本)・`alesha_v3_session_and_cmake_wiring.patch` (1本) はそのまま適用成功。`patches/rx7800xt_gdn_chunk_hip_64kb_xor.patch` のみ末尾 hunk 行数ズレ (`@@ -632,7 +649,6 @@`, `corrupt patch at line 133`) があったため `git apply --recount` でクリーン適用 |
| **Phase 2: Node.js テスト** | **PASS** | `tests/wddm_vram_supervisor_test.mjs` 全 4 項目 PASS |
| **Phase 2: C++17 ホスト単体テスト** | **PASS (9/9)** | `alesha_v3_loop_test` (13/13), `rx7800xt_gdn_xor_swizzle_test` (3/3), `rx7800xt_qsa_decode_fusion_test` (3/3), `gfx11_extra_test` (`arch_defaults.cpp` リンク要), `v7_all_optimizations_test` (8/8), `v8_multimodel_geometry_test`, `v9_kernels_test`, `v11_gemma4_and_shifter_test`, `v12_gfx1101_hipfire_verify_test` 全 PASS（※MSVC UCRT 下では `-D_CRT_SECURE_NO_WARNINGS` が必要） |
| **Phase 2: Python セルフテスト** | **PASS** | `tools/verify/verify_qwen4_suites.py --self-test` PASS（指示書の `--selftest` ではなく `--self-test`）、`tools/build_qwen4_ja_head_q8_0.py --self-test` PASS |
| **Phase 3: `generate.cpp` 配線 & Ninja ビルド** | **PASS** | `engine/src/program/generate.cpp` へ `alesha-v3` 起動配線を実装後、`build-gfx1101-verify`（`STRATA_ENABLE_HIP=ON`, `CMAKE_HIP_ARCHITECTURES=gfx1101`, `STRATA_GEOMETRY=q4_lite`）で `strata.exe`（実ターゲット名は `strata`）と `alesha_v3_loop_test` を 0 エラーでビルド成功。`ctest -R alesha_v3_loop_test` PASS (0.56s) |

---

## 2. `ckpt_best_alesha_v3.safetensors` SHA-256 照合結果

- 配置先: `K:\Models\Qwen4-35B-A3B-Balanced\ckpt_best_alesha_v3.safetensors` (+ `ckpt_best_alesha_v3.json`)
- 取得元: HuggingFace `sliderforthewin/Looped-Qwen4-35B-A3B`
- 期待値: `cd1328a223cf9e8b30da5f44c8b051d909de5a1e7e6abf6f1cc3fb963c968494`
- 実測値: `cd1328a223cf9e8b30da5f44c8b051d909de5a1e7e6abf6f1cc3fb963c968494`
- 判定: **EXACT MATCH (完全一致)**

---

## 3. 実機ベンチマーク実測値テーブル（RX 7800 XT / `build-gfx1101-verify/strata.exe`）

共通設定: `pack-trunk40` (`qwen4-35b-a3b-iq3s-trunk40.gguf`) + `PLE` + `expert-profile-q4lite-freq.bin` + `--kv int8 --prefill 4096 --vram-reserve-mib 512 --max-context 32768 --greedy`。MTP ありは `--mtp mtp-rt-q4 --spec 3`、MTP なし（C2）は `--spec 2 --suffix-draft 0`。

| Arm | ケース | 追加スイッチ | Prefill (tok/s) | Decode (tok/s) | Expert Cache (slots / GiB) | KLD vs 基準 | Top-1 一致 | バイト一致 | 備考 |
|---|---|---|---:|---:|---|---:|---|---|---|
| **Arm A (W9基準)** | `ja` (256 new) | なし (既定) | 133.33 | 113.04 | 6809 / 9.58 GiB | 0.000000 | True | True | 基準出力 |
| **Arm A (W9基準)** | `code` (256 new) | なし (既定) | 106.11 | 137.66 | 6809 / 9.58 GiB | 0.000000 | True | True | 基準出力 |
| **Arm A (W9基準)** | `p16k` (64 new) | なし (既定) | 2298.72 | 137.94 | 6809 / 9.58 GiB | 0.000000 | True | True | 16K Prefill 基準 |
| **Arm B (HDR)** | `code` (128 new) | `STRATA_GGUF_HEADER_CACHE=1` | 99.40 | 136.08 | 6809 / 9.58 GiB | 0.001361 | True | False | 起動時間短縮狙い (`14.63s` vs `15.91s`※128new) |
| **Arm B (L2 PF2)** | `code` (256 new) | `STRATA_L2_PF=2` | 113.97 | 137.92 | 6809 / 9.58 GiB | 0.006608 | True | False | 僅増 (+0.26 tok/s), KLD > 0.004 要確認 |
| **Arm B (QSA64)** | `p16k` (64 new) | `STRATA_QSA_SEL_BATCH=64` | 2285.75 | 139.26 | 6809 / 9.58 GiB | **0.000000** | **True** | **True** | Decode +1.32 tok/s、完全一致 |
| **Arm B (Zen5 6W)** | `code` (256 new) | `STRATA_ZEN5_6WORKERS=1` | **120.16** | **139.65** | 6809 / 9.58 GiB | 0.002398 | True | False | **Decode +1.99 tok/s (+1.45%)** |
| **Arm B (全合成)** | `p16k` (64 new) | HDR+L2PF2+QSA64+ZEN5_6W | 2291.99 | 139.02 | 6809 / 9.58 GiB | **0.000000** | **True** | **True** | Decode +1.08 tok/s、完全一致 |
| **Arm B (全合成)** | `code` (256 new) | HDR+L2PF2+QSA64+ZEN5_6W | 110.06 | 137.87 | 6809 / 9.58 GiB | 0.007346 | True | False | 単独 Zen5_6W より低い |
| **Arm C1 (GDN XOR)** | `p16k` (64 new) | `STRATA_GDN_CHUNK=2` | 2294.31 | **140.05** | 6809 / 9.58 GiB | **0.000000** | **True** | **True** | **Decode +2.11 tok/s (+1.53%)、完全一致** |
| **Arm A (no-MTP)** | `code` (128 new) | `--spec 2 --suffix-draft 0` | 141.39 | 64.23 | 7195 / 10.12 GiB | 0.000000 | True | True | C2 基準 |
| **Arm C2 (T=1)** | `code` (128 new) | `ALESHA_V3_LOOP=1, PASSES=1` | 138.74 | 64.72 | 7195 / 10.12 GiB | 0.003187 | True | False | GPU アリーナ未確保 (`nullptr`) 確認 |
| **Arm C2 (T=2)** | `code` (128 new) | `ALESHA_V3_LOOP=1, PASSES=2` | 121.97 | 64.84 | 7161 / 10.08 GiB | 0.002281 | True | False | `gpu_arena=49.03 MiB` 確保 (-34 slots) |
| **Arm C2 (T=3)** | `code` (128 new) | `ALESHA_V3_LOOP=1, PASSES=3` | 141.52 | 64.73 | 7161 / 10.08 GiB | 0.001852 | True | False | `gpu_arena=49.03 MiB` 確保 (-34 slots) |
| **Arm D (JA Head + PLaMo 3)** | 未実施 | — | — | — | — | — | — | — | `output-head-ja-q8_0.gguf` / PLaMo 3 モデル未導入のためスキップ（`build_qwen4_ja_head_q8_0.py --self-test` は PASS） |
| **Arm E (Gemma 4 + WDDM)** | 未実施 | — | — | — | — | — | — | — | Gemma 4 モデル未導入のためスキップ（`wddm_vram_supervisor_test.mjs` 全 4 テスト PASS） |

> 注: `tools/zero_spill_audit.ps1` は実行時にハングしたためユーザー指示により停止した。

---

## 4. 採用候補 vs 見送り・修正候補の切り分け

### 採用候補（実測で効果・安全性あり）
1. **`STRATA_ZEN5_6WORKERS=1`（Wave 13 Zen 5 6W プール）**: `code` Decode が `137.66 -> 139.65 tok/s` (+1.99 tok/s / +1.45%)、Prefill も `106.11 -> 120.16 tok/s` に改善し、`Top-1=True`・`KLD=0.002398` (≤ 0.004)。
2. **`STRATA_GDN_CHUNK=2`（PR #7 64KiB XOR GDN）**: `p16k` で `KLD=0.000000`・**バイト完全一致**を保ちつつ Decode が `137.94 -> 140.05 tok/s` (+2.11 tok/s / +1.53%)。
3. **`STRATA_QSA_SEL_BATCH=64`（Wave 10 QSA batch64）**: `p16k` で `KLD=0.000000`・**バイト完全一致**、Decode が `137.94 -> 139.26 tok/s` (+1.32 tok/s)。

### 修正候補・要調査（不具合・未配線・注意点）
1. **`patches/rx7800xt_gdn_chunk_hip_64kb_xor.patch` の hunk 行数修正**: 126 行目の `@@ -632,7 +649,6 @@` が `git apply` で `corrupt patch at line 133` になるため、再生成または行カウント修正が必要。
2. **`alesha-v3` の verify-window 経路未配線（重要）**: `generate.cpp` 配線により `ckpt_best_alesha_v3.safetensors`（46 テンソル）のロードと `49.03 MiB` GPU アリーナ確保（expert cache `7195 -> 7161` slots）は正常動作したが、ネイティブ IQ パックは `--spec >= 2` を必須とするため `session_verify` 経路を通り、`session_loop` 側のループ実行が呼ばれていない（`T=1/2/3` とも `~64.7 tok/s` で変化なし）。実機で `T=2/3` のループ推論を効かせるには `session_verify` 側への配線、または非ネイティブ / `--spec 1` 経路の許可が必要。
3. **`STRATA_L2_PF=2`（Wave 10 L2 PF2）**: `code` の Decode 効果は誤差範囲 (`+0.26 tok/s`) かつ `KLD=0.006608` (> 0.004) とやや大きいため、既定 `STRATA_L2_PF=1` 維持を推奨。
4. **`tools/zero_spill_audit.ps1`**: 実行中にハングしたため、サンプリングループまたは終了条件の確認が必要。
5. **`tools/VERIFY-PR6-PR7-RX7800XT.ps1`**: Windows MSVC/Clang 環境では `-D_CRT_SECURE_NO_WARNINGS` を付けないと `-Werror` 下で `std::getenv` がコンパイルエラーになる点、また `strata-generate` ではなく実ターゲット名は `strata` である点の修正を推奨。

---

## 5. 採用候補 3 件の現在状態（既定設定への反映有無）

すべて **「採用候補（opt-in 既定 OFF）」止まり** であり、既定設定（デフォルト ON）にはまだ反映していない。

- `STRATA_GDN_CHUNK=2`: 既定 OFF（環境変数による opt-in のみ）
- `STRATA_ZEN5_6WORKERS=1`: 既定 OFF（環境変数による opt-in のみ）
- `STRATA_QSA_SEL_BATCH=64`: 既定 OFF（環境変数による opt-in のみ）

---

## 6. 未完タスク一覧（次回・別タスク扱い）

1. **`tools/zero_spill_audit.ps1` のハング調査**: 実行中にハングした原因（サンプリングループ・終了条件等）の調査と修正。
2. **`patches/rx7800xt_gdn_chunk_hip_64kb_xor.patch` の末尾 hunk 行数修正**: 126 行目 `@@ -632,7 +649,6 @@` の行カウントズレ（`git apply` で `corrupt patch at line 133`）の修正。
3. **`alesha-v3` の `session_verify` / `session_loop` 配線（別タスク扱い）**: ネイティブ IQ パック（`--spec >= 2` 必須）の検証ウィンドウ経路（`session_verify`）でも `T=2/3` ループ推論が発火するようにする配線、または `--spec 1` 経路の許可。
4. **（任意）Arm D / E の実機計測**: `output-head-ja-q8_0.gguf` / PLaMo 3 / Gemma 4 モデル導入後の実測。

---

## 7. 現在の `git status`（`verify/wave10-to-wave15-rx7800xt`）

```text
## verify/wave10-to-wave15-rx7800xt...origin/rx7800xt-opt [ahead 37]
 M engine/CMakeLists.txt
 M engine/cmake/strata_gpu_engine.cmake
 M engine/include/strata/artifact/gguf_reader.hpp
 M engine/include/strata/core/session.hpp
 M engine/include/strata/kernels/cpu/pool_plan.hpp
 M engine/src/core/session.cpp
 M engine/src/kernels/cuda/verify_kernels.cu
 M engine/src/prefill/gdn_chunk.cu
 M engine/src/prefill/prefill.cpp
 M engine/src/program/generate.cpp
?? agy_wave10_to_wave15_bench_report.md
?? bench-results/
?? implementation.patch
```
