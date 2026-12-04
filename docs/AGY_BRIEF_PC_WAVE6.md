# AGY BRIEF — Qwen4-35B-A3B Wave 6（SPEC_PROB 評価＋残中規模項目）

作成: 2026-12-04（Muse）。対象リポジトリ: `pengin0503/Strata`（PC: `K:\Strata`）。
作業ブランチ: **`rx7800xt-opt` に統一**。新規ブランチは作らないこと。
根拠: Wave 5 実測（`docs/research/qwen4-wave5-results.md`、着地 `75ca16733`）と
pen の判断（2026-12-04、STRATA_VERIFY_QDEDUP=1 採用）。

**進め方（重要）**: ステップ間では止まらず、確認待ちもせず、最後まで通しで進めること。
Budget: max 2 fix rounds per step. When the budget for a step is exhausted, record the
findings in `PROGRESS.md`, leave the feature OFF (fail closed), and move to the next step.
End the run with `TASK_DONE` or `TASK_BLOCKED: <reason>` plus an up-to-date
`PROGRESS.md` / `SUMMARY.md` / `implementation.patch`.

**計測計画（全ステップ共通・重複計測の禁止）**:
- 各ステップ中は単体パリティ／単体テストのみで前進する（フルスイートは回さない）。
- フル計測スイートは **Step 0（新本線コンボの確定計測）と全ステップ完了時の2回だけ**。
- 最終計測で問題が出たら、env スイッチの組み合わせで原因ステップを切り分けること。

## 0. 前提と新本線（着手前に確認、無ければ TASK_BLOCKED）
- 先端に Wave 5 が入っている（`75ca16733` 以降）。
- **新本線 `w6_base`**（Wave 5 の勝者構成＋pen 採用判断を反映）:
  `STRATA_WMMA_GEMM=1 STRATA_GDN_CHUNKED=1 STRATA_VERIFY_DEVICE_HITS=1
  STRATA_GDN_FUSE_GFX11=1 STRATA_WMMA_GEMM_V2=1 STRATA_QSA_PREFILL_FUSE_GFX11=1
  STRATA_GR_Q8_DOWN_MODE=2 STRATA_GR_Q8_UP_MODE=2 STRATA_VERIFY_QDEDUP=1`
  ＋頻度プロファイル＋`--expert-cache auto`＋`--mtp mtp-rt-q4 --spec 3`（d=2）、
  `--kv int8 --prefill 2048 --vram-reserve-mib 512`、32K。
  参考実測（個別計測）: 日本語 109.41 / コード 129.86 tok/s（QDEDUP アーム）。
- Step 0 として、この新本線コンボをそのまま1回計測し（日本語・コードの
  自然文 256 tok、16K prefill、ΔKLD は Wave 5 の `s0_d2` 本線比）、
  以降の全ステップの比較基準として results に固定する。
- **KLD ゲート（全ステップ共通）**: ΔKLD = `KL(w6_base || arm)`。
  **ΔKLD ≤ 0.006 採用、0.006–0.010 は記録して pen 判断待ち（既定 OFF のまま）、
  > 0.010 は恒久 OFF**。bit 一致を謳う変更は Δ=0 が条件。top-1 一致・greedy
  崩壊なしを毎回併記。
- 量子化非依存を維持（UD-IQ3_S 固有の細工は入れない）。`ink_*` には触れない。
  新規スイッチは既定 OFF。

## Step 1. SPEC_PROB＋coupled-draft の評価（Wave 5 の積み残し）
Wave 5 で `strata.exe` の CLI フラグ不整合（`--top-p` 構文、rc=2）のため未評価。
- まず CLI の正しい引数形をソース／ヘルプで特定し、確率的検証が起動できる
  状態にする（フラグ追加が必要なら最小限の変更で）。
- `STRATA_SPEC_PROB=1`＋`--coupled-draft` を実用サンプリングで評価する:
  Thinking（temp=1.0 / top_p=0.95）と Non-thinking（temp=0.7 / top_p=0.80）。
  実効受理率・tok/s・出力分布の歪み（greedy 検証パスとの ΔKLD）を記録し、
  「サンプリング時は SPEC_PROB が得か」を結論付ける。

## Step 2. hip_unsloth_wmma 128×128 GEMM の評価（Wave 5 Step 3 前半）
- tree に実在する RDNA3 専用 WMMA 群（`hip_unsloth_wmma.cu`、128×128 BK=64
  grouped-tile）を、現行の勝者 GEMM 経路と代表形状（prefill の実形状）で比較する。
- 勝つ形状があれば prefill 経路へ opt-in で組み込む（新規スイッチ、既定 OFF）。
  全形状で負ければ記録のみで閉じる。

## Step 3. STRATA_L2_PF の HIP 移植（Wave 5 Step 3 後半）
- 次層 dense 重みを 64 MB Infinity Cache へ先読みする CUDA 側機構
  （`verify.cpp` で HIP が除外されている）の移植。
- 前提: 1層分の dense が 20〜30 MiB で Infinity Cache に収まること。
  decode（MTP 有効の新本線）で評価する。新規スイッチ既定 OFF、bit 一致が条件。

## Step 4.（任意・予算が余れば）GDN 小物3点
Wave 3〜5 からの引き継ぎ。各々に新規スイッチ（既定 OFF）:
- GDN 状態の gather/scatter 融合、conv1d＋post-conv 融合、多行 gated RMSNorm。
  1点ずつパリティ確認後に最終計測へ。付けない場合は「未着手」と記録。
（QSA Phase 2 は長文脈専用ブリーフに分離済みなので本ブリーフには含めない。）

## 成果物・終了条件
- `docs/research/qwen4-wave6-results.md`（新規）: Step 0 の新本線実測、
  SPEC_PROB の結論、全ステップの生数値・ΔKLD を記録。
- `PROGRESS.md` / `SUMMARY.md` を更新し、`implementation.patch` を生成すること。
- 完了したら変更一式をコミットし、`rx7800xt-opt` へ push すること。
- 終了宣言は `TASK_DONE`、致命的な前提不足のみ `TASK_BLOCKED: <理由>`。
  個別ステップの失敗は BLOCKED ではなく「OFF のまま記録して前進」で処理すること。
