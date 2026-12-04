# AGY BRIEF — Qwen4-35B-A3B Wave 4（qwen4exp MTP ドラフタ実装＋残件）

作成: 2026-12-04（Muse）。対象リポジトリ: `pengin0503/Strata`（PC: `K:\Strata`）。
作業ブランチ: **`rx7800xt-opt` に統一**。新規ブランチは作らないこと。
根拠: Wave 3 設計深掘り §3〜§5、Wave 3 実測（`docs/research/qwen4-wave3-results.md`、
着地 `29836b017`）、参照実装 `engine/third_party/strata-llama/src/models/qwen4exp.cpp`。

**進め方（重要）**: ステップ間では止まらず、確認待ちもせず、最後まで通しで進めること。
Budget: max 2 fix rounds per step. When the budget for a step is exhausted, record the
findings in `PROGRESS.md`, leave the feature OFF (fail closed), and move to the next step.
End the run with `TASK_DONE` or `TASK_BLOCKED: <reason>` plus an up-to-date
`PROGRESS.md` / `SUMMARY.md` / `implementation.patch`.

**計測計画（全ステップ共通・重複計測の禁止）**:
- 各ステップ中は単体パリティ／単体テストのみで前進する（フルスイートは回さない）。
- フル計測スイート（基準対比の A/B・ΔKLD・needle）は **Step 3（MTP 配線の
  チェックポイント）と全ステップ完了時の2回だけ**実行する。
- 最終計測で問題が出たら、env スイッチの組み合わせで原因ステップを切り分けること。

## 0. 前提（着手前に確認、無ければ TASK_BLOCKED）
- 先端に Wave 3 が入っている（`29836b017` 以降）: サイドカーのマッピング確定、
  `mtp_rt.py` の qwen4exp 一般化＋`--experts-q4`（ランタイムパック 500.1 MiB が
  `K:\Qwen4-35B-A3B\strata-iq3s\mtp-rt-q4` に生成済みのはず。無ければ再生成する）、
  `reserve_mib` の形状一般化。
- **計測の基準設定（Wave 2 勝者コンボ＋Wave 3 確定事項）**:
  `STRATA_WMMA_GEMM=1 STRATA_GDN_CHUNKED=1 STRATA_VERIFY_DEVICE_HITS=1
  STRATA_GDN_FUSE_GFX11=1 STRATA_WMMA_GEMM_V2=1 STRATA_QSA_PREFILL_FUSE_GFX11=1`
  ＋頻度プロファイル＋`--expert-cache auto`、`--kv int8 --spec 2 --prefill 2048
  --vram-reserve-mib 512`、32K。参考実測: decode 日本語 63.86 / コード 63.53 tok/s、
  16K prefill 2,351.39 tok/s。
  （`STRATA_EXPERT_CACHE_MIB` は Wave 3 で「auto＋頻度プロファイルと同等」と
  確定済み。既定 OFF のまま触らない。）
- **KLD ゲート（全ステップ共通）**: ΔKLD = `KL(基準 || arm)` を
  `terminal/tools/par/kl_logits.py` で測る。**ΔKLD ≤ 0.006 採用、0.006–0.010 は
  記録して pen 判断待ち（既定 OFF のまま）、> 0.010 は恒久 OFF**。bit 一致を謳う
  変更は Δ=0 が条件。top-1 一致・greedy 崩壊なしを毎回併記。
- 量子化非依存を維持（UD-IQ3_S 固有の細工は入れない）。`ink_*` には触れない。
  新規スイッチは既定 OFF。

## Step 1. qwen4exp 専用ドラフタ経路の実装（本丸・2セッション）
Wave 3 の結論: 現行 `MtpDrafter`（`engine/src/core/mtp.cpp`、2,874行）は
Flash-Next の1ストリーム `fc_embedding` / `fc_hidden` トポロジにハードコード
されており、27テンソルの qwen4exp フォワードは載らない。本ステップで
**qwen4exp 専用経路を新設**する（既存 Flash-Next 経路は無変更で共存）。
- 入力は Wave 3 で確定したマッピング（`qwen4-wave3-results.md` Step 1）を使う:
  フロントエンド6（`hc_head_norm` / `hc_head_down[8192,256]` / `hc_head_up[256,8192]` /
  `enorm` / `hnorm[8192]` / `eh_proj[4096,2048]`）、注意＋indexer＋HC 13、
  MoE＋shared＋HC 11。`hc_*_down_inject` は `[8192, 260]`（lr=256＋hc=4）融合済み。
  norm の (1+w) は折り込み済みなので実行時に足さない。
- フォワードの意味論は参照実装 `qwen4exp.cpp`（267–318 付近、特に hc_head の
  数式：ストリーム別 RMSNorm → 連結 8192 → 1/Hc は SiLU の内側 → up 射影＋
  sigmoid ゲート＋ストリーム平均、`:286-309`）に厳密に従うこと。
- ランタイムパック（`mtp-rt-q4` の `dense.bin` 27テンソル＋`experts.bin` Q4_0、
  合計 500.1 MiB）を読み込むローダを実装する。expert の実行は本体側の MoE
  カーネルを再利用できる形を優先し、無理なら最小の専用経路でよい。
- 全体を新規スイッチ `STRATA_MTP_QWEN4EXP=1`（既定 0）でゲートする。
  q4_lite で `--mtp` が指定されても、このスイッチが無ければ従来通り無効
  （fail closed）のままにすること。
- GDN 状態の巻き戻しは Wave 3 Step 5 で「既存の `--spec` 検証器が
  `gdn_snapshot_bytes` で棄却時ロールバック済み」と確認されている。
  新経路も同じ検証器を通すこと（独自の検証経路を作らない）。

## Step 2. ドラフタ単体の logits 照合（Step 1 と同一セッション内で可）
配線の前に、ドラフタブロック単体で正しさを固定する:
- 固定した隠れ状態を入力し、ドラフタ出力の logits を参照（llama.cpp `b12973` の
  MTP 有効時のドラフト側出力、または `qwen4exp.cpp` の意味論から得られる
  期待値）と照合する。top-1 一致が最低条件。一致しない場合は Step 3 に進まず、
  原因（マッピング・norm・HC の順序）をこのステップ内で切り分ける。
- 強制棄却テスト: MTP 経路で棄却を強制した場合に `--spec 0` と greedy 出力が
  完全一致すること（GDN ロールバックが新経路でも効いている証拠）。

## Step 3. generate.cpp 配線と MTP 実測 → チェックポイント（1セッション）
対象: `engine/src/program/generate.cpp`。
- q4_lite＋`STRATA_MTP_QWEN4EXP=1` で `--mtp` を有効化する。**ドラフト深さの
  本線は d=1**（expert が RAM に溢れる環境では d=1 が最適という外部実測）。
  d=2 は比較用。動的打ち切り（`--spec-min-p` / `STRATA_SPEC_COST`）を適用する。
- チェックポイント（フルスイート1回目）: 条件は `--spec 0` / `--spec 2` /
  `--mtp d=1` / `--mtp d=2` の4条件、日本語・コードの自然文（各128 tok 以上）で
  受理率・tok/s・ΔKLD・top-1 を測る。MTP が `--spec 2` を上回らない場合は
  その事実を記録し、既定は lookup のままにする（無理に推さない）。
- VRAM 実測を記録する（パック 500.1 MiB＋作業領域。16 GB に収まること）。

## Step 4. W2-3 Phase 2（score + topk 融合、2セッション）
Wave 2/3 からの引き継ぎ。対象: `engine/src/kernels/cuda/qsa_select.cu`、
`engine/src/prefill/prefill.cpp`。
- `qsa_block_scores_topk_fused_gfx11` を新設し、`m.sel_scores` の DRAM 往復
  （256K 文脈で約 21.5 GB）を消す。Attention 本体とは 64 KB LDS 制限のため分離維持。
- 注意（QSA 論文の知見）: ブロック疎な近似は期待外れに終わりやすく、token 単位の
  精度を落とさないこと。効果は 128K/256K の prefill で評価し、4K/16K で悪化
  しないことを確認する。合否は ΔKLD ゲート＋needle（128K でも実施）。

## Step 5.（任意・予算が余れば）GDN の小物3点
外部調査の小粒な勝ち筋。各々に新規スイッチ（既定 OFF）を付け、単体で測れるものだけ:
- GDN 状態の gather/scatter 融合、conv1d＋post-conv 融合、多行 gated RMSNorm
  （起動回数削減は batch=1 で効く）。手を付ける場合は1点ずつ、パリティ確認後に
  最終計測に含める。付けない場合は results に「未着手」と記録。

## 成果物・終了条件
- `docs/research/qwen4-wave4-results.md`（新規）: 全ステップの生数値・ΔKLD・合否を記録。
- `PROGRESS.md` / `SUMMARY.md` を更新し、`implementation.patch` を生成すること。
- 完了したら変更一式をコミットし、`rx7800xt-opt` へ push すること。
- 終了宣言は `TASK_DONE`、致命的な前提不足のみ `TASK_BLOCKED: <理由>`。
  個別ステップの失敗は BLOCKED ではなく「OFF のまま記録して前進」で処理すること。
