# AGY BRIEF — Qwen4-35B-A3B Wave 7（本線の確定＋日常利用の整備＋長文脈スコープ計測）

作成: 2026-12-04（Muse）。対象リポジトリ: `pengin0503/Strata`（PC: `K:\Strata`）。
作業ブランチ: **`rx7800xt-opt` に統一**。新規ブランチは作らないこと。
根拠: Wave 6 実測（`docs/research/qwen4-wave6-results.md`、着地 `611b09175`）。

**進め方（重要）**: ステップ間では止まらず、確認待ちもせず、最後まで通しで進めること。
Budget: max 2 fix rounds per step. When the budget for a step is exhausted, record the
findings in `PROGRESS.md`, leave the feature OFF (fail closed), and move to the next step.
End the run with `TASK_DONE` or `TASK_BLOCKED: <reason>` plus an up-to-date
`PROGRESS.md` / `SUMMARY.md` / `implementation.patch`.

**計測計画（全ステップ共通・重複計測の禁止）**:
- 各ステップ中は単体パリティ／単体テストのみで前進する（フルスイートは回さない）。
- フル計測スイートは **Step 0（新本線の確定計測）と全ステップ完了時の2回だけ**。

## 0. 前提と新本線（着手前に確認、無ければ TASK_BLOCKED）
- 先端に Wave 6 が入っている（`611b09175` 以降）。
- **新本線 `w7_base`**（Wave 6 の統合コンボ `w6_final` をそのまま本線化する）:
  `STRATA_WMMA_GEMM=1 STRATA_GDN_CHUNKED=1 STRATA_VERIFY_DEVICE_HITS=1
  STRATA_GDN_FUSE_GFX11=1 STRATA_WMMA_GEMM_V2=1 STRATA_QSA_PREFILL_FUSE_GFX11=1
  STRATA_GR_Q8_DOWN_MODE=2 STRATA_GR_Q8_UP_MODE=2 STRATA_VERIFY_QDEDUP=1
  STRATA_WMMA_UNSLOTH=1 STRATA_L2_PF=1`
  ＋頻度プロファイル＋`--expert-cache auto`＋`--mtp mtp-rt-q4 --spec 3`（d=2）、
  `--kv int8 --prefill 2048 --vram-reserve-mib 512`、32K。
  参考実測: decode 日本語 113.46 / コード 135.82 tok/s、16K prefill 2,579.90 tok/s。
- Step 0 として新本線を1回計測し、以降の比較基準として固定する。
- **運用知見（コード変更なし・results に明記すること）**: サンプリング時は
  Non-thinking（temp=0.7 / top_p=0.80）でのみ `STRATA_SPEC_PROB=1 --coupled-draft`
  が得（コード +18.8%）。Thinking（temp=1.0 / top_p=0.95）では OFF が正解。
- **KLD ゲート（全ステップ共通）**: ΔKLD = `KL(w7_base || arm)`。
  **ΔKLD ≤ 0.006 採用、0.006–0.010 は記録して pen 判断待ち（既定 OFF のまま）、
  > 0.010 は恒久 OFF**。bit 一致を謳う変更は Δ=0 が条件。
- 量子化非依存を維持。`ink_*` には触れない。新規スイッチは既定 OFF。

## Step 1. デスクトップアプリへの Qwen4 登録（日常利用の整備）
目的: CLI ではなく Strata デスクトップアプリから Qwen4 を日常利用できるようにする。
- アプリのモデル実行設定（`app/host` の `user_args` 機構）に、Qwen4 用の
  手動オプションを登録する: `--ple-gguf <shard2 のパス>`、`--mtp <mtp-rt-q4 のパス>`、
  `--spec 3`、expert プロファイル指定など、CLI 本線と等価になる組み合わせ。
- STRATA_* env スイッチ（w7_base の11件）をアプリ起動環境に渡す方法を確立し、
  起動用スクリプト（.bat 等）として repo に残す。アプリが env を子プロセスへ
  継承することを、設定ファイル／起動ログの範囲で可能な限り裏付けること。
- アプリ本体の起動と生成の最終確認は pen の手動チェック事項として
  results に明記する（agy 側では設定の妥当性検証までを行う）。

## Step 2. GDN 小物3点（最終試行・タイムボックス付き）
Wave 3〜6 で繰り返し未着手だった項目。本 Wave で決着させる:
- GDN 状態の gather/scatter 融合、conv1d＋post-conv 融合、多行 gated RMSNorm。
  各々に新規スイッチ（既定 OFF）、1点ずつパリティ確認後に計測する。
- **制限時間の目安は1セッション分**。時間内に終わらない項目は「効果見込みに
  対して工数が見合わない」として恒久クローズし、その旨を results に記録する
  （次 Wave へは持ち越さない）。

## Step 3. 長文脈のスコープ計測（QSA Phase 2 専用ブリーフの準備）
実装はしない。次ブリーフの設計材料として実測だけ取る:
- 128K コンテキストでのロード可否、VRAM/RAM 使用量、expert スロット数の変化。
- 128K での prefill 速度と decode 速度（日本語・コード、MTP 有効）。
- needle 検索（長文脈の数点に埋めた事実の想起）が成立するか。
- QSA の sparse 予算（2,048 tok）が長文脈でどう効いているかの観測値
  （indexer のヒット状況が取れる範囲で）。
- 256K はロード可否だけ確認し、不可なら理由を記録する。

## 成果物・終了条件
- `docs/research/qwen4-wave7-results.md`（新規）: Step 0 の新本線実測、
  アプリ登録の設定内容と起動方法、GDN 小物の決着、長文脈の実測値を記録。
- `PROGRESS.md` / `SUMMARY.md` を更新し、`implementation.patch` を生成すること。
- 完了したら変更一式をコミットし、`rx7800xt-opt` へ push すること。
- 終了宣言は `TASK_DONE`、致命的な前提不足のみ `TASK_BLOCKED: <理由>`。
  個別ステップの失敗は BLOCKED ではなく「OFF のまま記録して前進」で処理すること。
