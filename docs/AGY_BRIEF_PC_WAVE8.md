# AGY BRIEF — Qwen4-35B-A3B Wave 8（長文脈の仕上げ：QSA Phase 2 の要否判定と実装）

作成: 2026-12-04（Muse）。対象リポジトリ: `pengin0503/Strata`（PC: `K:\Strata`）。
作業ブランチ: **`rx7800xt-opt` に統一**。新規ブランチは作らないこと。
根拠: Wave 7 実測（`docs/research/qwen4-wave7-results.md`、着地 `55b59e6c7`）。

**進め方（重要）**: ステップ間では止まらず、確認待ちもせず、最後まで通しで進めること。
Budget: max 2 fix rounds per step. When the budget for a step is exhausted, record the
findings in `PROGRESS.md`, leave the feature OFF (fail closed), and move to the next step.
End the run with `TASK_DONE` or `TASK_BLOCKED: <reason>` plus an up-to-date
`PROGRESS.md` / `SUMMARY.md` / `implementation.patch`.

**計測計画（全ステップ共通・重複計測の禁止）**:
- 各ステップ中は単体パリティ／単体テストのみで前進する（フルスイートは回さない）。
- フル計測スイートは **Step 0（基準の固定）と全ステップ完了時の2回だけ**。

## 0. 前提と基準（着手前に確認、無ければ TASK_BLOCKED）
- 先端に Wave 7 が入っている（`55b59e6c7` 以降）。
- **本線 `w7_base`**（11スイッチ）:
  `STRATA_WMMA_GEMM=1 STRATA_GDN_CHUNKED=1 STRATA_VERIFY_DEVICE_HITS=1
  STRATA_GDN_FUSE_GFX11=1 STRATA_WMMA_GEMM_V2=1 STRATA_QSA_PREFILL_FUSE_GFX11=1
  STRATA_GR_Q8_DOWN_MODE=2 STRATA_GR_Q8_UP_MODE=2 STRATA_VERIFY_QDEDUP=1
  STRATA_WMMA_UNSLOTH=1 STRATA_L2_PF=1`
  ＋頻度プロファイル＋`--expert-cache auto`＋`--mtp mtp-rt-q4 --spec 3`、
  `--kv int8 --prefill 2048 --vram-reserve-mib 512`。
  参考実測: 32K decode 日本語 114.19 / コード 136.57、16K prefill 2,661.37。
  128K: decode 101.92 / 130.26、96,137 tok needle で prefill 1,994.97 /
  decode 104.77、needle 3/3。256K: ロード可、decode 87.40。
- Step 0 として 32K 本線と 128K needle 構成を各1回再計測し、比較基準を固定する。
- **KLD ゲート（全ステップ共通）**: ΔKLD = `KL(w7_base || arm)`（文脈長ごとに
  同条件で比較）。**ΔKLD ≤ 0.006 採用、0.006–0.010 は pen 判断待ち（既定 OFF）、
  > 0.010 は恒久 OFF**。bit 一致を謳う変更は Δ=0 が条件。
- 量子化非依存を維持。`ink_*` には触れない。新規スイッチは既定 OFF。

## Step 1. 128K prefill の内訳プロファイル（Phase 2 の要否判定）
- 96K〜128K 級の prefill について、処理時間の内訳を取る（QSA indexer 経路 /
  GEMM / MoE / その他）。既存の計測フックやタイマで取れる範囲でよい。
- 判定: **QSA indexer 経路が prefill 全体の 10% 以上**を占める場合のみ Step 2 へ。
  10% 未満なら Phase 2 は「費用対効果なし」として恒久クローズし、根拠数値を
  results に記録して Step 3 へ進む。

## Step 2.（条件付き）QSA Phase 2 の実装
Step 1 で実施判定が出た場合のみ:
- `qsa_block_scores_topk_fused_gfx11`: QSA indexer のブロック・スコア計算と
  topk 選択の融合カーネル（Wave 2 で Phase 1 として入れた
  `STRATA_QSA_PREFILL_FUSE_GFX11` の後段）。新規スイッチ（既定 OFF）で導入する。
- パリティ: 選択されるトークン集合が従来経路と一致すること（または ΔKLD
  ゲート内であること）を 32K / 128K の両方で確認する。
- 計測: prefill（32K / 96K needle 構成）＋ decode（32K / 128K）＋ needle 3/3 の
  再確認。勝てば採用候補として results に明記し、既定 OFF のまま pen 判断を待つ
  形でもよい（本線への組み込みは最終計測の結果で判断）。

## Step 3. 256K の仕上げ計測
- 256K で needle（3点配置）を実施し、想起の成否を記録する。
- 256K の prefill 速度（実測可能な長さで）と decode 速度を記録する。
- 取れない場合は理由（メモリ・時間）を記録して閉じる。

## 成果物・終了条件
- `docs/research/qwen4-wave8-results.md`（新規）: prefill 内訳、Phase 2 の
  要否判定と根拠、実装した場合はその A/B、256K の結果を記録。
- `PROGRESS.md` / `SUMMARY.md` を更新し、`implementation.patch` を生成すること。
- 完了したら変更一式をコミットし、`rx7800xt-opt` へ push すること。
- 終了宣言は `TASK_DONE`、致命的な前提不足のみ `TASK_BLOCKED: <理由>`。
  個別ステップの失敗は BLOCKED ではなく「OFF のまま記録して前進」で処理すること。
