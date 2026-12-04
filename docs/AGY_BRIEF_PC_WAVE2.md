# AGY BRIEF — Qwen4-35B-A3B Wave 2（Step 0: T9 デバッグ / W2-1 GDN / W2-2 WMMA v2 / W2-3 QSA Phase 1）

作成: 2026-12-04（Muse）。対象リポジトリ: `pengin0503/Strata`（PC: `K:\Strata`）。
作業ブランチ: **`rx7800xt-opt` に統一**。新規ブランチは作らないこと。
根拠: マスターガイド（`docs/research/rx7800xt-qwen4-optimization-master-guide.md`）、
Wave 2 設計深掘り（Muse 検証済み）、Phase 0 実測（`docs/research/qwen4-phase0-results.md`、着地 `8d3cae8f`）。
**範囲外: Wave 3（MTP）。** 本ブリーフは Step 0 → W2-1 → W2-2 → W2-3 Phase 1 → Phase 2 の順。

**進め方（重要）**: ステップ間では止まらず、確認待ちもせず、最後まで通しで進めること。
Budget: max 2 fix rounds per step. When the budget for a step is exhausted, record the
findings in `PROGRESS.md`, leave the feature OFF (fail closed), and move to the next step.
End the run with `TASK_DONE` or `TASK_BLOCKED: <reason>` plus an up-to-date
`PROGRESS.md` / `SUMMARY.md` / `implementation.patch`.

**計測計画（全ステップ共通・重複計測の禁止）**:
- 各ステップ中は単体パリティテストのみで前進する（フルスイートは回さない）。
- フル計測スイート（勝者コンボ対比の A/B・ΔKLD・needle）は **W2-1 終了時と
  全ステップ完了時の2回だけ**実行する。各ステップの「検証」節に書かれた項目は、
  この2回のチェックポイントでまとめて実施する内容を指す。
- 最終計測で問題が出たら、env スイッチの組み合わせで原因ステップを切り分けること
  （全変更が既定 OFF のスイッチで個別に切り替え可能な設計のため切り分け可能）。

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
  gfx11 でも有効化（FUSE 時は既定 2048）。
- 検証: 単体パリティ（`gdn_chunk_parity` / `gdn_rec_parity`、T=64/512/4096/16384）、
  needle（4K/16K/32K 全通過）、4K/16K prefill（5回中央値、勝者コンボ対比）。
- 合否: 4K prefill +5% 以上 かつ 16K +8% 以上、ΔKLD ≤ 0.006、needle 全通過。
  Step 1 のみで基準に届く場合は Step 2 を無理に進めず、結果を記録して W2-2 へ。

## W2-2. T5 wmma_gemm v2 Phase 1（2セッション）
Phase 0 で `STRATA_WMMA_GEMM=1` が勝ち、`STRATA_PF_GEMM=1` は q4_lite で no-op だった
→ 設計の**案 B** が確定する。
- 新規カーネル `gemm_wmma_v2_64x128x32`（64×128×32、A/B 双方 LDS ダブルバッファ、
  目標 LDS 30.0 KB で 2 WG/CU）。スイッチ `STRATA_WMMA_GEMM_V2=<0|1|2>`（既定 0）:
  1 = 勝者経路との補完ハイブリッド（BF16 全形状＋FP16 中小形状）、2 = 全適合形状で最優先。
- 共存・切替（案 B）: `STRATA_WMMA_GEMM_V2=1` を `Gemm::f16` / `Gemm::bf16` /
  `Gemm::native`（`STRATA_PF_PAD=1`）の最優先経路として PF_GEMM より前に配置する。
  運用形は `STRATA_PF_GEMM=0 STRATA_WMMA_GEMM_V2=1`。
- 負けた側の扱い: PF_GEMM のコードは削除しない（明示 A/B 経路＋将来の大型幾何の
  互換用に温存）。`gfx11_extra.hpp` の既定変更は、v2 が全形状実測で勝利確定した
  後にのみ行うこと（本ブリーフ内では既定を変えない）。
- 必須の監査: ビルド時に `-Rpass-analysis=kernel-resource-usage` で
  VGPR ≤ 128・scratch = 0 B を確認。beta=1.0f 時の境界外アクセスに注意。
- 検証: 単体パリティ（`pf_wmma_parity` + `gemm_bf16_parity`、q4_lite 代表形状
  N=256/512/2048/4096/8192、K=512/2048/4096、T=32/64/128/512/4096、ldx=K と K+64、
  beta=0/1）、needle 4K/16K、4K/16K prefill を勝者コンボに対して A/B（5回中央値）。
- 合否: dense GEMM の代表形状で現行 WMMA 比 +20% 級を確認し、prefill 全体で
  悪化形状がないこと、ΔKLD ≤ 0.006。
## W2-3. T6 QSA prefill 融合 Phase 1（1セッション）
対象: `engine/src/kernels/cuda/qsa_prompt_attn.cu`、`engine/src/kernels/cuda/qsa_select.cu`、
`engine/src/prefill/prefill.cpp`（5371–5394、5540–5575、9445–9475 付近）。
gfx11 対応の prompt attention 本体（`STRATA_PA_FAST=1` 等）は既存のため、残課題は次の3点。
1. `hip_wmma_auto_pick`（qsa_prompt_attn.cu:2280 付近、`if (arch != 2) return false;`）を
   gfx11（arch == 1）にも開放。スイッチ `STRATA_QSA_PREFILL_FUSE_GFX11=1`（既定 0）、
   `n_q >= 64` ゲートで小バッチの逆転を防ぐ。
2. `prompt_attn_wmma_body` の G<=8（q4_lite）向けオンライン softmax の遊休解消
   （現行は 4 waves 中 2 waves しか動かない）。4 waves 全稼働化し、レジスタ圧は
   `__launch_bounds__(128, 3)` 相当で管理する。
3. `qsa_select.cu`: `n_kv <= 2048` バッチでスコア計算をスキップする早期短絡の確認・明示化と、
   CUDA の `STRATA_SELECT_TWO_PASS` を移植元にした gfx11 2-pass モード
   （1パス目は BF16 1-WMMA の粗スコア、境界帯のみ 6-WMMA 補正）。
- （任意・Phase 1b）INT8 直接入力プロトタイプを `STRATA_PA_I8_GFX11=1` で検証。
  本筋が終わって予算が余る場合のみ。
- 検証: prefill 4K/16K（勝者コンボ対比、5回中央値）、needle 4K/16K/32K、ΔKLD ≤ 0.006。
  QSA は 10/40 層のため、全体で +2〜4% 級が出れば合格とする（過大な期待をしない）。

## W2-3 Phase 2（2セッション）
`qsa_select.cu` に score + topk 単一カーネル融合（`qsa_block_scores_topk_fused_gfx11`）を新設し、
`m.sel_scores` の DRAM 往復（256K 文脈で約 21.5 GB）を消す。Attention 本体とは
64 KB LDS 制限のため分離を維持する。128K/256K の prefill で評価し、4K/16K で
悪化しないことを確認する。前のステップがゲートを通過していれば実施すること。
セッション予算（クォータ等）が物理的に尽きた場合のみ未着手を記録して終了してよい。

## 成果物・終了条件
- `docs/research/qwen4-wave2-results.md`（新規）: 全ステップの生数値・ΔKLD・合否を記録。
- `PROGRESS.md` / `SUMMARY.md` を更新し、`implementation.patch` を生成すること。
- 完了したら変更一式をコミットし、`rx7800xt-opt` へ push すること。
- 終了宣言は `TASK_DONE`、致命的な前提不足のみ `TASK_BLOCKED: <理由>`。
  個別ステップの失敗は BLOCKED ではなく「OFF のまま記録して前進」で処理すること。
