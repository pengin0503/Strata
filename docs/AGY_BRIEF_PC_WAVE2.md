# AGY BRIEF — Qwen4-35B-A3B Wave 2（Step 0: T9 デバッグ / W2-1 GDN / W2-2 WMMA v2 / W2-3 QSA Phase 1）

作成: 2026-12-04（Muse）。対象リポジトリ: `pengin0503/Strata`（PC: `K:\Strata`）。
作業ブランチ: **`rx7800xt-opt` に統一**。新規ブランチは作らないこと。
根拠: マスターガイド（`docs/research/rx7800xt-qwen4-optimization-master-guide.md`）、
Wave 2 設計深掘り（Muse 検証済み）、Phase 0 実測（`docs/research/qwen4-phase0-results.md`、着地 `8d3cae8f`）。
**範囲外: Wave 3（MTP）。** 本ブリーフは Step 0 → W2-1 → W2-2 → W2-3 Phase 1 の順。
W2-3 Phase 2 は最終ステップとして条件付きで含む（予算が余った場合のみ）。

Budget: max 2 fix rounds per step. When the budget for a step is exhausted, record the
findings in `PROGRESS.md`, leave the feature OFF (fail closed), and move to the next step.
End the run with `TASK_DONE` or `TASK_BLOCKED: <reason>` plus an up-to-date
`PROGRESS.md` / `SUMMARY.md` / `implementation.patch`.

## 0. 前提（着手前に確認、無ければ TASK_BLOCKED）
- 先端に Phase 0＋Wave 1 が入っている（`8d3cae8f` 以降）: `make_profile.py --n-layer`、
  T10 スイッチ3件、splitter ストリーミング＋`--mtp-out`、hipBLASLt テーブル。
- **計測の基準設定（Phase 0 勝者コンボ。以降すべての A/B はこれが土台）**:
  `STRATA_WMMA_GEMM=1 STRATA_GDN_CHUNKED=1 STRATA_VERIFY_DEVICE_HITS=1`、
  モデル引数は Phase 0 と同一（`--kv int8 --spec 2 --prefill 2048 --vram-reserve-mib 512`、32K）。
  参考実測（勝者コンボ相当）: prefill 4K 2,138 / 16K 2,319 tok/s、decode 日本語 62.61 tok/s 級。
- **KLD ゲート（全ステップ共通）**: 判定は ΔKLD = `KL(勝者コンボ || arm)` を
  `terminal/tools/par/kl_logits.py` で測る。**ΔKLD ≤ 0.006 採用、0.006–0.010 は記録して
  pen 判断待ち（既定 OFF のまま）、> 0.010 は恒久 OFF**。bit 一致を謳う変更は Δ=0 が条件。
  top-1 一致・greedy 崩壊なし（繰り返し・文字化け・needle 失敗は速くても不合格）を毎回併記。
- 量子化非依存を維持（UD-IQ3_S 固有の細工は入れない）。`ink_*` には触れない。
  新規スイッチは既定 OFF。

## Step 0. T9 実行時バグのデバッグ（最優先・1セッション）
症状: `expert-profile-q4lite-freq.bin`（10,240 ペア、うち 10,160 はトレース由来）を
読み込むと `strata generate: prefill: copy stream` で失敗（`--vram-reserve-mib 1024` でも再現、
計2回）。均一プロファイル `expert-profile.bin` は正常に読める。現在は fail closed で OFF。
- 切り分けの起点（結論ではなく調査順序）:
  1. 頻度プロファイルと均一プロファイルのバイナリ形式差（ペア数・並び順・ヘッダ）を
     loader の期待と突き合わせる。頻度順ソートが「層メジャー順」前提を壊していないか。
  2. copy stream のステージング経路のサイズ上限・予約量との関係（常駐スロット数が
     均一時と変わることで踏む分岐がないか）。
  3. 最小再現（ペア数を均一と同数に切り詰めた頻度プロファイル）で境界を特定する。
- 成功条件: 頻度プロファイルが読み込め、勝者コンボ＋頻度プロファイルで 32K A/B
  （日本語・コード decode、ヒット率統計、ΔKLD ≒ 0・top-1 一致）まで完了すること。
  配置だけの変更なので出力は不変のはず。不変でなければ不合格として記録する。
- 予算内で直らなければ OFF のまま記録して W2-1 へ進む（このステップで止まらない）。

## W2-1. T7 GDN chunked prefill 仕上げ（2セッション）
Phase 0 で `STRATA_GDN_CHUNKED=1` が勝ち（ΔKLD ≤ 0.000036）→ 設計の分岐1が確定:
Step 1 → Step 2 の順に上積みする。
- Step 1: `gdn_wmma_scan_split_kernel` の 64-block 化（値列2分割、grid=(32,2)、128 threads）。
  対象: `engine/src/prefill/kernels.cu`（1887–2240 付近）、`engine/src/prefill/gdn_wmma12.inc`。
  **必須の注意**: 現行 `gdn_rec_wmma` は `y` バッファを tp スクラッチと兼用している。
  Split 経路では tp 専用バッファ（nch × HV × 1024 B、prefill workspace から借用可）を
  分離し、衝突を完全に排除すること。完了後に既存 `gdn_out_norm_loop_kernel<false>` を接続。
  スイッチ: `STRATA_GDN_CHUNKED_SPLIT=1`（既定 0）。
- Step 2: `STRATA_GDN_FUSE_GFX11=1`（既定 0）で `gdn_fused_impl`（FP16 h 融合）を gfx11 に開放。
  状態（state）は FP32 のまま維持し、h 入力のみ FP16 化。`STRATA_GDN_CHUNKED_MIN` を
  gfx11 でも有効化（FUSE 時
...[truncated 3324 chars]