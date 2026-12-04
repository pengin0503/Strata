# AGY BRIEF — Qwen4-35B-A3B Wave 9（MoE prefill 攻め：dequant 融合ほか）

作成: 2026-12-04（Muse）。対象リポジトリ: `pengin0503/Strata`（PC: `K:\Strata`）。
作業ブランチ: **`rx7800xt-opt` に統一**。新規ブランチは作らないこと。
根拠: Wave 8 実測（`docs/research/qwen4-wave8-results.md`、着地 `6b3de3d19`）。

**進め方（重要）**: ステップ間では止まらず、確認待ちもせず、最後まで通しで進めること。
Budget: max 2 fix rounds per step / per candidate. When the budget is exhausted,
record the findings in `PROGRESS.md`, leave the feature OFF (fail closed), and move on.
End the run with `TASK_DONE` or `TASK_BLOCKED: <reason>` plus an up-to-date
`PROGRESS.md` / `SUMMARY.md` / `implementation.patch`.

**計測計画（全ステップ共通・重複計測の禁止）**:
- 各ステップ中は単体パリティ／単体テスト／単変数 A/B のみ（フルスイートは回さない）。
- フル計測スイートは **Step 0（基準の固定）と最終 Step 3 の2回だけ**。

## 0. 前提と基準（着手前に確認、無ければ TASK_BLOCKED）
- 先端に Wave 8 が入っている（`6b3de3d19` 以降）。エンジンバイナリは w7_base と同一。
- **本線 `w8_base`（= w7_base、11スイッチ）**:
  `STRATA_WMMA_GEMM=1 STRATA_GDN_CHUNKED=1 STRATA_VERIFY_DEVICE_HITS=1
  STRATA_GDN_FUSE_GFX11=1 STRATA_WMMA_GEMM_V2=1 STRATA_QSA_PREFILL_FUSE_GFX11=1
  STRATA_GR_Q8_DOWN_MODE=2 STRATA_GR_Q8_UP_MODE=2 STRATA_VERIFY_QDEDUP=1
  STRATA_WMMA_UNSLOTH=1 STRATA_L2_PF=1`
  ＋頻度プロファイル＋`--expert-cache auto`＋`--mtp mtp-rt-q4 --spec 3`、
  `--kv int8 --prefill 2048 --vram-reserve-mib 512`。
  参考実測（Wave 8）: 32K decode 日本語 111.43 / コード 139.87、
  16K prefill 2,673.71、96K needle prefill 2,009.00 / decode 105.09（3/3）、
  256K needle（192,120 tok）prefill 1,883.07 / decode 87.83（3/3）。
- **Wave 8 の prefill 内訳（96K、GPU timeline 56,142 ms）が今回の標的**:
  MoE 系 **67.0%**（gemm gate/up 24.8%、gemm down 18.9%、**dequant 14.6%**、
  wait copy 2.6%、router+shared 2.6%、combine 1.7%、gather 1.1%、
  host grouping 0.7%）。HC 9.3%、GDN 8.9%、QSA attn 5.5%、QSA select 4.0%。
  QSA Phase 2 は恒久クローズ済み — 触らないこと。
- Step 0 として 32K（ja/code）＋16K prefill＋96K needle prefill を各1回再計測し、
  `w9_base` として固定する。
- **KLD ゲート（全ステップ共通）**: ΔKLD = `KL(w9_base || arm)`（同条件比較）。
  **ΔKLD ≤ 0.006 採用、0.006–0.010 は pen 判断待ち（既定 OFF）、> 0.010 は恒久 OFF**。
  bit 一致を謳う変更は Δ=0 が条件。greedy top-1 一致も必須。
- **decode を壊さないこと**: prefill 改善のための変更でも、32K decode の
  悪化が 1% を超えたら不採用（本線は decode 主体の運用）。
- 量子化非依存を維持（対象はエンジン内部の q4_lite 形式であり、特定の
  ソース量子化に依存する最適化はしない）。`ink_*` には触れない。
  新規スイッチは既定 OFF。

## Step 1. 監査＋コード変更ゼロのスイープ（設計はコード事実で決める）
1. **dequant 経路の監査**: prefill の dequant（14.6%）は独立パスとして
   中間バッファ（FP16/BF16 等）へ書き出してから WMMA GEMM が読む構造か、
   それとも既に GEMM 内包か。該当ファイル／カーネル名、層あたり呼び出し回数、
   中間バッファのサイズと読み書き量を results に記録する。
   - 独立パスなら Step 2 の第1候補 = **dequant 融合 GEMM** で確定。
   - 既に融合済みなら、その旨を根拠つきで記録し dequant はクローズ。
     Step 2 は第2候補のみに集中する。
2. **コード変更ゼロの単変数 A/B**（prefill 16K / 96K のみで判定、パリティ確認つき）:
   - `--prefill` チャンク長: 1024 / 2048（基準）/ 4096。
   - 96K で expert 常駐スロットが 7,005 → 6,153 に減る件:
     `--vram-reserve-mib` や expert-cache 予算の範囲でスロット回復が
     prefill に効くか（256K の RAM 上限 24.6 GB 級を壊さない範囲で）。
3. **tail 監査（Wave 5 Tier C 残件: small-chunk MoE topup）**: prefill の
   expert GEMM に、トークン数が少なくタイルが埋まらない tail / underfill が
   MoE 時間の 5% 以上あるかを grouping 統計から見積もる。5% 未満なら
   恒久クローズを記録。

## Step 2. 実装（監査の根拠で最大2候補まで、各2 fix rounds まで）
- **候補1: dequant 融合 GEMM**（Step 1-1 で独立パスと確定した場合）:
  gate/up と down の両方について、量子化タイルを GEMM カーネル内で
  レジスタ／LDS 上で dequant し、中間バッファへの書き出しと再読みを消す。
  新規スイッチ（例 `STRATA_PF_MOE_FUSED_DEQUANT=1`、既定 OFF）で導入。
  対象は q4_lite 形式の汎用経路とし、特定量子化のビット配置に依存しないこと。
- **候補2: topup / grouping 改善**（Step 1-3 で tail ≥5% と確定した場合）:
  小チャンク expert GEMM 用の topup タイル、または grouping の改善。
  新規スイッチ（既定 OFF）で導入。
- 各候補とも: 単体パリティ → 16K / 96K prefill A/B → 32K decode 回帰確認 →
  ΔKLD ゲート、の順で判定し、結果を results に記録する。
  候補が両方とも不採用なら、それも成果として記録して Step 3 へ（無理に作らない）。

## Step 3. 最終計測（フルスイート2回目）と本線の確定
- 採用候補がある場合、その組合せで: 32K（ja/code）、16K prefill、
  96K needle prefill＋decode、256K needle 1回（3/3 維持の確認）。
- 採用が確定したら `w9_final` として本線スイッチ構成を results に明記する。
  不採用のみなら本線は `w9_base` のまま据え置きと明記する。

## 成果物・終了条件
- `docs/research/qwen4-wave9-results.md`（新規）: Step 1 の監査結果
  （dequant 構造、tail 見積り、ゼロコード A/B）、Step 2 の候補別 A/B と
  採用判定、Step 3 の最終数値と本線構成を記録。
- `PROGRESS.md` / `SUMMARY.md` を更新し、`implementation.patch` を生成すること。
- 完了したら変更一式をコミットし、`rx7800xt-opt` へ push すること。
- 終了宣言は `TASK_DONE`、致命的な前提不足のみ `TASK_BLOCKED: <理由>`。
  個別候補の失敗は BLOCKED ではなく「OFF のまま記録して前進」で処理すること。
