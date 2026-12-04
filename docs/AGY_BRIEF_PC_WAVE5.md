# AGY BRIEF — Qwen4-35B-A3B Wave 5（MTP 調律＋スイッチ総ざらい＋残ハードコード修正）

作成: 2026-12-04（Muse）。対象リポジトリ: `pengin0503/Strata`（PC: `K:\Strata`）。
作業ブランチ: **`rx7800xt-opt` に統一**。新規ブランチは作らないこと。
根拠: Wave 5 計画（`WAVE5_PLAN.md`、Muse 作成）、マスターガイド §8〜§10、
Wave 4 実測（`docs/research/qwen4-wave4-results.md`、着地 `eef5608f8`）。

**進め方（重要）**: ステップ間では止まらず、確認待ちもせず、最後まで通しで進めること。
Budget: max 2 fix rounds per step. When the budget for a step is exhausted, record the
findings in `PROGRESS.md`, leave the feature OFF (fail closed), and move to the next step.
End the run with `TASK_DONE` or `TASK_BLOCKED: <reason>` plus an up-to-date
`PROGRESS.md` / `SUMMARY.md` / `implementation.patch`.

**計測計画（全ステップ共通・重複計測の禁止）**:
- 各ステップ中は単体パリティ／単体テストのみで前進する（フルスイートは回さない）。
- フル計測スイート（基準対比の A/B・ΔKLD・needle）は **Step 0 終了時（MTP 構成の
  確定）と全ステップ完了時の2回だけ**実行する。Step 1 のスイープは1変数 A/B の
  性質上、各アームの簡易計測（対象指標＋ΔKLD＋greedy 確認）を伴うが、フル
  スイートの反復はしないこと。
- 最終計測で問題が出たら、env スイッチの組み合わせで原因ステップを切り分けること。

## 0. 前提（着手前に確認、無ければ TASK_BLOCKED）
- 先端に Wave 4 が入っている（`eef5608f8` 以降）: qwen4exp MTP が
  `mtp_rt.py` の canonical マッピング経由で動作し、パック
  `K:\Qwen4-35B-A3B\strata-iq3s\mtp-rt-q4`（544 MiB VRAM）が使える。
- **計測の基準設定（Wave 4 確定の本線 `w4_base`）**:
  `STRATA_WMMA_GEMM=1 STRATA_GDN_CHUNKED=1 STRATA_VERIFY_DEVICE_HITS=1
  STRATA_GDN_FUSE_GFX11=1 STRATA_WMMA_GEMM_V2=1 STRATA_QSA_PREFILL_FUSE_GFX11=1`
  ＋頻度プロファイル＋`--expert-cache auto`＋`--mtp mtp-rt-q4 --spec 2`（d=1）、
  `--kv int8 --prefill 2048 --vram-reserve-mib 512`、32K。
  参考実測: decode 日本語 97.47（probe 105.79）/ コード 105.19 tok/s、
  16K prefill 2,351.39 tok/s、MTP 受理率 JA 84.1% / code 91.0%。
- **KLD ゲート（全ステップ共通）**: ΔKLD = `KL(w4_base || arm)` を
  `terminal/tools/par/kl_logits.py` で測る。**ΔKLD ≤ 0.006 採用、0.006–0.010 は
  記録して pen 判断待ち（既定 OFF のまま）、> 0.010 は恒久 OFF**。bit 一致を謳う
  変更・スイッチは Δ=0 が条件。top-1 一致・greedy 崩壊なしを毎回併記。
- 量子化非依存を維持（UD-IQ3_S 固有の細工は入れない）。`ink_*` には触れない。
  新規スイッチは既定 OFF。既存スイッチの評価は「本線への追加」で行う。

## Step 0. MTP の調律（最優先・1セッション）→ チェックポイント1
Wave 4 の残課題は「どの MTP 構成を本線にするか」の確定である。
- 窓スイープ: `--spec 2`（d=1）/ `--spec 3`（d=2）/ `--spec 4`（d=3）を、
  動的打ち切り（`STRATA_SPEC_COST=1`、`--spec-min-p` の 2〜3 水準）と組み合わせて
  日本語・コードの自然文（各 256 tok 以上）で測る。受理率・tok/s・ΔKLD・
  greedy 一致を記録する。
- **要再確認**: Wave 4 で d=2 の日本語 greedy が lookup 比 15/32 にとどまった
  （ΔKLD は 0.001261 と小さい）。長めのサンプルで再測し、「日本語は d=1、
  コードは d=2」のような用途別推奨が妥当か、単一推奨に寄せられるかを確定する。
- 確率的検証: `STRATA_SPEC_PROB=1`＋`--coupled-draft` を、実用サンプリング
  （Thinking: temp=1.0 / top_p=0.95、Non-thinking: temp=0.7 / top_p=0.80）で
  評価する。greedy 検証との実効受理率・tok/s の差と、出力分布が歪んでいない
  こと（ΔKLD で確認）を記録する。
- チェックポイント1（フルスイート1回目）: 上記の勝者構成を本線として固定し、
  以降のステップはその構成の上で評価する。推奨構成は results に明記する。

## Step 1. 未評価スイッチの一括スイープ（1〜2セッション）
マスターガイド §8〜§10 の発掘分。Step 0 で固定した本線に1変数ずつ追加し、
対象指標（decode 系は MTP 有効のまま）＋ΔKLD＋greedy で判定する。
bit 一致主張のものは Δ=0 でなければ不合格として記録する。
- MoE / decode 系: `STRATA_EXP_MODE=8`＋`STRATA_GFX11_EXP8=1`、
  `STRATA_Q80_ROWS1=1`、`STRATA_ONE_TOKEN_COMMIT=1`、`STRATA_VERIFY_QDEDUP=1`
- GR / HC 系: `STRATA_GR_NORM_FAST=1`、`STRATA_GR_Q8_DOWN_MODE=2` /
  `STRATA_GR_Q8_UP_MODE=2`、`STRATA_QFUSE_HC=1`、`STRATA_GR_V3_PF=133`
- QSA 系: `STRATA_QSA_ROWS=1`（verify 窓の indexer）
- CPU expert 系: `STRATA_IQ512_FUSED_MAX=3`（Zen 5 AVX-512 融合 IQ3_S。
  丸め順が変わるため ΔKLD 必須）、`STRATA_KQ512_MIN=2`、`STRATA_IQ_PREFETCH=4096`
- 先読み・転送系: `STRATA_L3_PF=1`＋`STRATA_L3_PF_TOP=4`、
  `STRATA_PREFILL_ROUTED_STREAM=1`（prefill 指標で判定）、
  `STRATA_FS_SLOTS=2`＋`STRATA_FS_AHEAD=1`（WDDM 長時間安定性も併せて確認）
- その他: `STRATA_DF_BRANCH=1`、`STRATA_DEFERRED_REGISTER=1`（起動時間で判定）
- 採用したスイッチは「新本線」として results に一覧化する。負けたものは
  理由と共に記録し、既定 OFF のままにする。

## Step 2. 残ハードコード脱落の修正（1セッション）
Wave 1 で直し切れなかった幾何固定の残件（Muse が repo で実在を確認済み）:
- `engine/src/kernels/cuda/fused_gr.cu:1561` の `if (LR != 320) return false;`
  → q4_lite の `LR=256`（端数ゼロ）を通す分岐を追加する。
- `engine/src/kernels/cuda/native_flash_attn.cu:196` の `n_head != 24` 固定
  → `kCompiledGeometry.n_head` 基準へ汎用化する。
- `engine/src/prefill/wmma_gemm.cu:603` の `HX_N=320, HX_K=10240` 固定
  → q4_lite 用 `HX_N=256, HX_BN=128, HX_K=8192` テンプレートを追加する。
- （任意）`STRATA_Q8_INPLACE=1` の HIP 解放（`native_mmvq.cu` の
  `#if defined(__HIPCC__) return false;`）と、gfx1101 専用ビルドの HIPCC
  フラグ／VGPR スピル監査（`-Rpass-analysis=kernel-resource-usage`）。
- いずれも bit 一致が前提。パリティで Δ=0 を確認してから計測に含める。

## Step 3. 中規模の移植・有効化（1〜2セッション、優先順）
1. **`hip_unsloth_wmma.cu` の 128×128 BK=64 grouped-tile GEMM 評価**:
   tree に実在する RDNA3 専用 WMMA 群。現行の勝者 GEMM 経路と代表形状で
   比較し、勝つ形状があれば prefill 経路へ opt-in で組み込む（新規スイッチ、
   既定 OFF）。負ければ記録のみ。
2. **`STRATA_L2_PF` の HIP 移植**: 次層 dense 重みを 64 MB Infinity Cache へ
   先読みする CUDA 側機構（`verify.cpp` で HIP が除外されている）の移植。
   1層分の dense が 20〜30 MiB で Infinity Cache に収まる前提で、decode
   （MTP 有効）で評価する。新規スイッチ既定 OFF、bit 一致が条件。

## Step 4.（任意・予算が余れば）GDN 小物3点
Wave 3/4 からの引き継ぎ。各々に新規スイッチ（既定 OFF）:
- GDN 状態の gather/scatter 融合、conv1d＋post-conv 融合、多行 gated RMSNorm。
  1点ずつパリティ確認後に最終計測へ。付けない場合は「未着手」と記録。
（QSA Phase 2 は長文脈専用ブリーフに分離済みなので本ブリーフには含めない。）

## 成果物・終了条件
- `docs/research/qwen4-wave5-results.md`（新規）: Step 0 の推奨 MTP 構成、
  全スイープの合否一覧、全ステップの生数値・ΔKLD を記録。
- `PROGRESS.md` / `SUMMARY.md` を更新し、`implementation.patch` を生成すること。
- 完了したら変更一式をコミットし、`rx7800xt-opt` へ push すること。
- 終了宣言は `TASK_DONE`、致命的な前提不足のみ `TASK_BLOCKED: <理由>`。
  個別ステップの失敗は BLOCKED ではなく「OFF のまま記録して前進」で処理すること。
