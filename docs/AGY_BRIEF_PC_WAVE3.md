# AGY BRIEF — Qwen4-35B-A3B Wave 3（MTP 配線＋外部調査の取り込み＋W2-3 Phase 2）

作成: 2026-12-04（Muse）。対象リポジトリ: `pengin0503/Strata`（PC: `K:\Strata`）。
作業ブランチ: **`rx7800xt-opt` に統一**。新規ブランチは作らないこと。
根拠: Wave 3 設計深掘り（Muse 検証済み）、外部最適化調査（2026-12-04、llama.cpp /
vLLM / SGLang 等の公開実測の横断調査）、Wave 2 実測（`docs/research/qwen4-wave2-results.md`、着地 `b6ae8a883`）。

**進め方（重要）**: ステップ間では止まらず、確認待ちもせず、最後まで通しで進めること。
Budget: max 2 fix rounds per step. When the budget for a step is exhausted, record the
findings in `PROGRESS.md`, leave the feature OFF (fail closed), and move to the next step.
End the run with `TASK_DONE` or `TASK_BLOCKED: <reason>` plus an up-to-date
`PROGRESS.md` / `SUMMARY.md` / `implementation.patch`.

**計測計画（全ステップ共通・重複計測の禁止）**:
- 各ステップ中は単体パリティ／単体テストのみで前進する（フルスイートは回さない）。
- フル計測スイート（基準対比の A/B・ΔKLD・needle）は **Step 6 終了時（MTP が
  通しで動いた時点）と全ステップ完了時の2回だけ**実行する。
- 最終計測で問題が出たら、env スイッチの組み合わせで原因ステップを切り分けること。

## 0. 前提（着手前に確認、無ければ TASK_BLOCKED）
- 先端に Wave 2 が入っている（`b6ae8a883` 以降）。
- **計測の基準設定（Wave 2 勝者コンボ `w2_combo`）**:
  `STRATA_WMMA_GEMM=1 STRATA_GDN_CHUNKED=1 STRATA_VERIFY_DEVICE_HITS=1
  STRATA_GDN_FUSE_GFX11=1 STRATA_WMMA_GEMM_V2=1 STRATA_QSA_PREFILL_FUSE_GFX11=1`
  ＋頻度プロファイル（`expert-profile-q4lite-freq.bin`、Step 0 修正により標準で読める）、
  モデル引数は従来通り（`--kv int8 --spec 2 --prefill 2048 --vram-reserve-mib 512`、32K）。
  参考実測: decode 日本語 65.83 / コード 61.83 tok/s、16K prefill 2,351.39 tok/s。
- **KLD ゲート（全ステップ共通）**: ΔKLD = `KL(w2_combo || arm)` を
  `terminal/tools/par/kl_logits.py` で測る。**ΔKLD ≤ 0.006 採用、0.006–0.010 は
  記録して pen 判断待ち（既定 OFF のまま）、> 0.010 は恒久 OFF**。bit 一致を謳う
  変更は Δ=0 が条件。top-1 一致・greedy 崩壊なしを毎回併記。
- 量子化非依存を維持（UD-IQ3_S 固有の細工は入れない）。`ink_*` には触れない。
  新規スイッチは既定 OFF。

## Step 1. サイドカーのテンソルダンプとマッピング確定（0.5セッション）
対象: `MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf`（PC ローカル）。
- Wave 3 設計 §1 の手順で確定する: (1) `terminal/tools/strata_inspect.py` で
  アーキテクチャとロール概要、(2) `quantscope` で全テンソル名・形状・量子化型・
  サイズをダンプし、`docs/research/qwen4-wave3-results.md` に貼る。
- 確定事項: 入力側フロントエンドの構成（`nextn.eh_proj` 系か `nextn.hc_head_*` で
  畳んでから入るか）、融合テンソルの有無（`hc_*_down_inject` / `ffn_gate_up_exps` 等）、
  各テンソルの量子化型。この結果で Step 2 のマッピング表を100%固定してから進む。
- 前提知識（設計で確定済み）: サイドカーは Flash-Next の `fc_*` 形式ではなく
  qwen4exp 形式（`blk.40.*` ＋ `nextn.hc_head_down/up/norm`）。コンバータは
  Gemma の (1+w) を norm 重みに折り込み済み（`qwen4exp.cpp:280`）。

## Step 2. mtp_rt.py の形状一般化と qwen4exp 対応（1セッション）
対象: `terminal/tools/mtp_rt.py`。現行の破損要因をすべて直す:
- ハードコード撤廃: `H, FF, NE = 2560, 640, 512` と BLOB の Flash-Next 固定値、
  `mtp.layers.0.` プレフィックス前提（`blk.40.` を扱えない）、Q2_0 分岐の
  720 / 180 直書き → 形状から導出する。
- **実バグ1**: 非 F32 テンソルを無条件に BF16 扱いする読み取り（Q8_0 サイドカーを
  読むと破損する）→ テンソル型ごとに正しく読む。
- **実バグ2**: 全 F32 への無条件 +1.0（qwen4exp の折り込み済み norm に二重 +1 が
  入る）→ アーキテクチャで分岐し、qwen4exp では +1.0 しない。
- `--experts-q4` 経路（experts.bin を Q4_0 化して VRAM を 816 → 432 MiB 級に半減）を
  用意する。Wave 1 で入れた splitter の `--mtp-out` 切り出しと突き合わせて検証する。
- 検証: 変換前後でテンソル数・形状・代表値が一致すること（単体テスト）。

## Step 3. Expert cache 方式の取り込み（1セッション）
外部調査の知見: llama.cpp の expert cache（PR #29887、`--moe-cache-mib` の予算制
キャッシュ）は 16 GB VRAM 級の環境で大きな実測効果が報告されている。我々の現行は
静的な頻度プロファイル常駐＋pin フォールバックであり、方式として競合・補完の
どちらになるかを実施で決める。
- llama.cpp PR #29887 のキャッシュ設計（予算管理・追い出し方針）を読み、現行方式との
  比較を `qwen4-wave3-results.md` に短く記録する。
- 予算制の動的キャッシュモードを新規スイッチ（例: `STRATA_EXPERT_CACHE_MIB=<MiB>`、
  既定 0=OFF）で実装し、チェックポイント2で静的プロファイルと A/B する。
  勝った方を推奨構成として記録し、負けた方は OFF のまま残す（削除しない）。

## Step 4. mtp.cpp への hc_head フロントエンド追加（1セッション）
対象: `engine/src/core/mtp.cpp`。
- `STRATA_MTP_HC_HEAD=1`（既定 0）で qwen4exp 用フロントエンドを追加する。
  数式は Wave 3 設計で確定済み: ストリーム別 RMSNorm → 連結（2048×4=8192）→
  1/Hc スケーリングは SiLU の内側 → up 射影＋sigmoid ゲート＋ストリーム平均
  （参照実装 `qwen4exp.cpp:286-309`）。`record_front` の分岐で既存 Flash-Next
  経路と共存させる。
- VRAM 予約計算の修正（`mtp.cpp:213` の `512ull * BLOB` 固定を形状導出に）。
- 小改修: 現行 `--mtp-q4` が dense の Q8_0（約65 MiB）を VRAM に残したままにする
  無駄を `STRATA_MTP_Q4_FREE_Q8=1`（既定 0）で解消できる形にする。
- VRAM 実測を記録する（設計見積もり: Q8_0 案で合計約933 MiB、`--mtp-q4` 案で
  約574 MiB。頻度プロファイル常駐との合計で 16 GB に収まることを確認）。

## Step 5. GDN 状態の部分ロールバック（1セッション）
外部調査の知見: GDN 系モデルで投機デコードを純増にする決め手は、ドラフト棄却時に
GDN 状態を正しく巻き戻せること（llama.cpp #22673 / #22400 の知見）。
- 現行の `--spec` 経路が GDN 状態（30層分）を棄却時にどう扱っているかをまず確認し、
  結果を results に記録する（既に正しければその旨を明記して次へ）。
- 不足があれば、棄却位置までの部分ロールバック（状態スナップショット＋復元、または
  再計算）を実装する。新規スイッチは既定 OFF とし、MTP 経路からのみ使う形でもよい。
- 検証（必須）: 強制棄却テストで `--spec 0` と greedy 出力が完全一致すること。
  一致しない MTP は速度以前の問題として不合格。

## Step 6. generate.cpp 配線と MTP 実測（1セッション）→ チェックポイント1
対象: `engine/src/program/generate.cpp`。
- `--mtp` を q4_lite で有効化する。**ドラフト深さの本線は d=1**（外部調査:
  expert が RAM に溢れる環境では d=1 が最適という Unsloth 実測。d=2 は比較用に測る）。
  動的打ち切り（`--spec-min-p` / `STRATA_SPEC_COST`）を適用し、`--spec 2`（lookup）
  とのハイブリッド切替を用意する。
- チェックポイント1（フルスイート1回目）: 条件は `--spec 0` / `--spec 2` /
  `--mtp d=1` / `--mtp d=2` の4条件で、日本語・コードの自然文（各128 tok 以上）で
  受理率・tok/s・ΔKLD・top-1 を測る。MTP が `--spec 2` を上回らない場合は
  その事実を記録し、既定は lookup のままにする（無理に推さない）。

## Step 7. W2-3 Phase 2（score + topk 融合、2セッション）
Wave 2 からの引き継ぎ。対象: `engine/src/kernels/cuda/qsa_select.cu`、
`engine/src/prefill/prefill.cpp`。
- `qsa_block_scores_topk_fused_gfx11` を新設し、`m.sel_scores` の DRAM 往復
  （256K 文脈で約 21.5 GB）を消す。Attention 本体とは 64 KB LDS 制限のため分離維持。
- 注意（QSA 論文の知見）: ブロック疎な近似は期待外れに終わりやすく、token 単位の
  精度を落とさないこと。効果は 128K/256K の prefill で評価し、4K/16K で悪化
  しないことを確認する。合否は ΔKLD ゲート＋needle（128K でも実施）。

## Step 8.（任意・予算が余れば）GDN の小物3点
外部調査の小粒な勝ち筋。各々に新規スイッチ（既定 OFF）を付け、単体で測れるものだけ:
- GDN 状態の gather/scatter 融合、conv1d＋post-conv 融合、多行 gated RMSNorm
  （起動回数削減は batch=1 で効く）。手を付ける場合は1点ずつ、パリティ確認後に
  チェックポイント2の計測に含める。付けない場合は results に「未着手」と記録。

## 成果物・終了条件
- `docs/research/qwen4-wave3-results.md`（新規）: Step 1 のダンプ、Step 3 の方式
  比較、全ステップの生数値・ΔKLD・合否を記録。
- `PROGRESS.md` / `SUMMARY.md` を更新し、`implementation.patch` を生成すること。
- 完了したら変更一式をコミットし、`rx7800xt-opt` へ push すること。
- 終了宣言は `TASK_DONE`、致命的な前提不足のみ `TASK_BLOCKED: <理由>`。
  個別ステップの失敗は BLOCKED ではなく「OFF のまま記録して前進」で処理すること。
