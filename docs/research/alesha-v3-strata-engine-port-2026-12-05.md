# Jason Titus `Looped-Qwen4-35B-A3B` (`alesha-v3`) エンジン実装レポート（`pengin0503/Strata`）

作成日: 2026-12-05  
対象リポジトリ / ブランチ: `pengin0503/Strata` (`feat/qwen4-v7-engine-deep-and-phase-xz`, PR #6)  
一次資料:
- アダプタ本体 (HF): https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B (`ckpt_best_alesha_v3.safetensors`, 104.6 MB, `sha256=cd1328a223cf9e8b30da5f44c8b051d909de5a1e7e6abf6f1cc3fb963c968494`)
- 著者ブログ: https://blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth/
- トレーナー / vLLM プラグイン / 完全スコアカード: https://github.com/jasontitus/loopedqwen (`docs/SCORECARD_QWEN4_35B.md`)
- サイドカー形式 & `loop_ops` 数式仕様: https://github.com/jasontitus/loopedqwen-next/blob/main/docs/SUSHI_QWEN4_35B.md
- 移植元フォーク: https://github.com/aiordanescu/Strata/tree/qwen4-titus-loop
- 本家 Issue: https://github.com/Niko1221/Strata/issues/8066

## 1. 移植元 `aiordanescu/Strata@qwen4-titus-loop` の全量差分解剖

`aiordanescu/Strata` の `qwen4-titus-loop` ブランチ（HEAD `34c1dd2a0233d3e78bb8b43d34ed505dd2228b86`）は、本家 `Niko1221/Strata` v0.2.27（ベース `117c554a8`）から **6コミット・16ファイル** の差分を持つ。

| 層 | ファイル | 差分概要 |
|---|---|---|
| Desktop App (`app/`) | なし（0ファイル） | UI・Electron 側の変更なし |
| Python 制御 (`terminal/`) | `terminal/strata_control/qwen4_family.py` | `--loop-expert-weight`（1引数フラグ）を追加 |
| エンジン (`engine/src/q4lite/`) | `q4_loop.hpp` (+33) | `LoopAdapter` 構造体に `alesha-v3` 用の 10＋36 テンソルおよび `entry3()` / `mixer3()` 宣言を追加 |
| エンジン (`engine/src/q4lite/`) | `q4_loop.cu` (+304/-3) | `k_gnorm`, `k_proj_a_tile`, `k_proj_b_tile`, `k_stream_combine<ENTRY>` の4カーネルと `.safetensors` ローダを実装 |
| エンジン (`engine/src/q4lite/`) | `q4_engine.hpp` (+2), `q4_engine.cu` (+11/-2) | PLE のコア内再実行ガードおよび L12 入口の `LA.entry3()`、L15/19/23/27 の `LA.mixer3()` 呼び出しを配線 |
| エンジン (`engine/src/q4lite/`) | `q4_main.cpp` (+8/-2) | `--loop-expert-weight` CLI パーサ追加 |
| エンジン (`engine/src/q4lite/`) | `q4_tier.hpp`, `q4_tier.cpp` (+12/-5) | `L12..27` コア層の STRP エキスパート常駐スコアにループ倍率を乗算 |
| エンジン（RDNA2 補助） | `q4_attn.cu`, `qsa_decode_attn.{hpp,cu}` | RDNA2 向けプロンプトアテンション修正（ループ本体とは独立） |
| エンジン（未変更） | `q4_mixers_fn.cu`, `q4_serve.hpp` | v0.2.27 本家から変更なし |
| ドキュメント / ビルド | その他 5 ファイル | ビルド・ドキュメント更新 |

## 2. `ckpt_best_alesha_v3.safetensors` の仕様と厳密数式

### 2.1 テンソル一覧（全 730 テンソル・26,133,120 パラメータ・100% `F32`・104,617,112 bytes）
- **ヘッダ**: `{"__metadata__": {"format": "alesha-v3"}}`（`version=3`, Step 40）
- **有効テンソル（46個）**:
  - `workspace_entry.*`（10個）: `entry_a [128, 16384]`, `entry_b [8192, 128]`, `g_mix_base [8192]`, `g_mix_pass [7, 8192]`, `g_mix_rem [7, 8192]`, `g_state_base [8192]`, `g_state_pass [7, 8192]`, `g_state_rem [7, 8192]`, `norm_a.weight [8192]`, `norm_s.weight [8192]`
  - `core_steps.{3,7,11,15}.mixer.*`（4 × 9 = 36個、グローバル層 `L15, 19, 23, 27`）: `delta_kappa [8192]`, `dkappa_pass [7, 8192]`, `dkappa_rem [7, 8192]`, `gamma [8192]`, `gamma_pass [7, 8192]`, `gamma_rem [7, 8192]`, `mix_a [128, 8192]`, `mix_b [8192, 128]`, `norm.weight [8192]`
- **ゼロ LoRA プレースホルダ（684個）**: Core 560個 + Coda 124個。すべての `*.lora_b` は厳密に `0.0`（本実装のローダは `fabsf(v) > 0.0f` を検出した場合に読み込みを拒否する）。

### 2.2 厳密演算仕様（$\varepsilon = 10^{-6}$, $H=4, D=2048, S=8192, \text{rank}=128$）
- **パス埋め込みクランプ**: $\text{max\_trained\_slot} = \max(0, \text{max\_trained\_passes} - 2) = 1$ として、$p \ge 1$ で $p_{\text{eff}} = \text{clamp}(p - 1, 0, \min(6, \text{max\_trained\_slot}))$, $r_{\text{eff}} = \text{clamp}(T - 1 - p, 0, \min(6, \text{max\_trained\_slot}))$。
- **Per-stream `GroupedRMSNorm`**: 各ストリーム $h \in \{0..3\}$ 独立に $\text{GNorm}(u)_{h,d} = \frac{u_{h,d}}{\sqrt{\frac{1}{D}\sum_{j} u_{h,j}^2 + \varepsilon}} w_{h,d}$。
- **`HCWorkspaceEntry`（L12 入口、$p \ge 1$）**:
  - $n_s = \text{GNorm}_s(s_{\text{prev}})$, $n_a = \text{GNorm}_a(a)$, $\Delta = ([n_s \| n_a] W_{\text{entry},a}^\top) W_{\text{entry},b}^\top$
  - `s_hat_mode`: `"rms_match"` では $\hat{s}_{h,d} = n_{s,h,d} \cdot \text{rms}(a_h) / \text{rms}(n_{s,h})$、`"mul_ref_rms"`（`sushi v1.9.1`）では $\hat{s}_{h,d} = n_{s,h,d} \cdot \text{rms}(a_h)$。
  - $\text{mixed} = a + \tanh(g_s) \odot (\hat{s} - a)$
  - **`delta_rms_match = true`（`ckpt_best_alesha_v3.json` / v4 / MLX / vLLM 既定）**: $\text{out}_{h,d} = \text{mixed}_{h,d} + \tanh(g_m)_{h,d} \cdot \Delta_{h,d} \cdot \frac{\text{rms}(a_h)}{\text{rms}(\Delta_h)}$
  - **`delta_rms_match = false`（`sushi v1.9.1` `OP==1`）**: $\text{out} = \text{mixed} + g_m \odot \Delta$（約20倍のストリーム別 RMS 比率スケーリングと $\tanh$ が省かれる）
- **`HCCrossPassMixer`（L15, 19, 23, 27 出口、`mixer_source="core_exit"`, $p \ge 1$）**:
  - $u = \text{GNorm}(m_{\text{prev}})$, $\Delta = (u W_{\text{mix},a}^\top) W_{\text{mix},b}^\top$
  - **`delta_rms_match = true`**: $\text{out}_{h,d} = (1 + \tanh(\delta\kappa)_{h,d}) x_{h,d} + \tanh(\gamma)_{h,d} \cdot \Delta_{h,d} \cdot \frac{\text{rms}(x_h)}{\text{rms}(\Delta_h)}$
  - **`delta_rms_match = false`**: $\text{out} = (1 + \delta\kappa) \odot x + \gamma \odot \Delta$

## 3. 移植先経路の判断と実装スライス

- **実コード確認に基づく判断**: `pengin0503/Strata`（本線 `rx7800xt-opt` / PR #6 とも）には本家 v0.2.27 の **`engine/src/q4lite/` ディレクトリが存在しない**。Qwen4-35B-A3B (`qwen4exp`) は `-DSTRATA_GEOMETRY=q4_lite` でビルドされる共有ネイティブ / GGUF エンジン（`engine/src/core/{layer,session}.cpp`）上で 4 ストリーム HC 状態 `SessionState::R` (`4 × 2048 = 8192` FP32) を用いて実行される。
- **実装した最小動作スライス**:
  1. `engine/include/strata/core/alesha_v3_loop.hpp` / `engine/src/core/alesha_v3_loop.cpp`: 外部依存ゼロの `.safetensors` (`F32`/`BF16`) + サイドカー `.json` パーサ、46 テンソル形状・欠落検査、`lora_b == 0` 厳格検査、`loop_cd_omega == 0` ガード、FP32 `HCWorkspaceEntry` / `HCCrossPassMixer`、40 層ループ実行ドライバ `execute_40_layers` を実装。
  2. `patches/alesha_v3_session_and_cmake_wiring.patch`: `SessionState::alesha_loop`（既定 `nullptr`）と `session_loop` への `L12..27` ループ配線、`strata_engine` / CTest 登録（`patch --dry-run -p1` 検証済み）。
- **残件（次段階 / 実機最適化向け）**:
  - `HCWorkspaceEntry` / `HCCrossPassMixer` の HIP デバイスカーネル化（現在は層境界の 32 KB `s.R` D2H/H2D を経由する最小動作スライス）
  - パス別 GDN / QSA 状態アリーナの拡張とパス別 HIP Graph キャプチャ（`state_slot_for(l, pass)` の GPU アリーナ実体化）
  - Prefill 経路（`engine/src/prefill/prefill.cpp`）のバッチ `[T_seq, 8192]` ループ対応
  - `engine/src/program/generate.cpp` への CLI 引数（`--alesha-v3-adapter`, `--alesha-v3-passes`）配線
  - 将来 `pengin0503/Strata` を本家 v0.2.27 (`q4lite`) へリベースする場合は `aiordanescu/Strata` の `q4_loop.cu` 経路へ合流可能

## 4. スイッチ設計（既定 OFF・MTP 排他・`STRATA_LOOP_LAYER_K2` と完全分離）

- 既存の自家製 `STRATA_LOOP_LAYER_K2`（`engine/include/strata/core/v7_think_controls.hpp`, `strata::core::V7LoopConfig`）とは **名前空間・ヘッダ・環境変数ともに完全分離**（`strata::loop::alesha_v3`）。
- 環境変数: `STRATA_ALESHA_V3_LOOP=0`（既定 OFF）、`STRATA_ALESHA_V3_ADAPTER=<path>`、`STRATA_ALESHA_V3_PASSES=1|2|3`（実行時 `set_passes(T, mtp_enabled, err)` で再読込なし切替可）、`STRATA_ALESHA_V3_DELTA_RMS_MATCH=0|1`（任意上書き）、`STRATA_ALESHA_V3_S_HAT_MODE=rms_match|mul_ref_rms`（任意上書き）。
- OFF および `T=1` 時はアダプタ演算を一切通らず素の 40 層と **バイト同一**。`T > 1` かつ MTP 有効時は `check_mtp_exclusivity` で起動・切替を拒否（本家 Strata 0.2.27 仕様準拠）。

## 5. 自己検証結果（Linux サンドボックス `g++ -std=c++17 -O2 -Wall -Wextra -Werror`）

`engine/tests/alesha_v3_loop_test.cpp` をビルド・実行し、全 8 項目に合格:
1. 正常な `alesha-v3` `.safetensors` + `.json` の読み込み（有効 46 テンソル + ゼロ `lora_b` 検証）
2. 欠落テンソル検出・拒否
3. 形状不一致検出・拒否
4. 非ゼロ `lora_b` 検出・拒否
5. `loop_cd_omega != 0` 拒否および MTP 排他制御の検証
6. OFF および `T=1` 時の素の 40 層との **バイト同一性**（全 8192 float で `memcmp == 0`）
7. `HCWorkspaceEntry` の独立 FP64 スカラ参照との一致（`delta_rms_match={true,false}` × `s_hat_mode={rms_match,mul_ref_rms}` 全 4 組合せで最大誤差 `< 1e-5`）
8. `T=2`（56 層ステップ）および `T=3`（72 層ステップ）のループ実行スモークテストと、実行時 `T=1 → 2 → 3 → 1` 切替後のバイト同一性復帰

※ Windows 11 + ROCm 10.2 (`gfx1101`) での `strata-generate` ビルドおよび実モデル重みでの実機ベンチマークは未実施（ユーザー側 PC にて実施予定）。
