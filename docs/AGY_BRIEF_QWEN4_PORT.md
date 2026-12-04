# AGY BRIEF — Qwen4-35B-A3B を Strata（Inkling 側フォーク）へ移植する

作成: 2026-12-04（Muse）。方針変更: 当初 Sync 側で計画していた移植を、pen の指示で
Strata 側に変更（upstream のマージは待たない。PR #7774 の差分を直接取り込む）。
Sync 側の旧ブリーフ（sync-strata `docs/AGY_BRIEF_SYNC_QWEN4_PORT.md`）は superseded。
対象リポジトリ: `pengin0503/Strata`（PC: `K:\Strata`）。
作業ブランチ: **`rx7800xt-opt` に統一**（pen 指示 2026-12-04）。Inkling の最適化も
Qwen4 の最適化も全てこのブランチで行う。新規ブランチは作らないこと。
（経緯: 統合ブランチ `ink-opt/all` の内容は `rx7800xt-opt` に fast-forward で
取り込み済み。以後の本線は `rx7800xt-opt` のみ。）

Budget: max 2 fix rounds per step, max 240 minutes for this run. When the budget is
exhausted, stop, bring `PROGRESS.md` and `SUMMARY.md` up to date, and end with
`TASK_BLOCKED: budget exhausted`.

## 0. 前提（着手前に確認、無ければ TASK_BLOCKED）
- 着手タイミング: Inkling 側の最終計測（two-tier KV フォローアップ）が終わっていること。
- llama.cpp 参照計測が済んでいること: `K:\Qwen4-35B-A3B\RESULTS.md`（ベースライン +
  MTP ON の tok/s、日本語/コードの応答サンプル、VRAM/RAM）が存在する。これが
  正しさ照合の物差し。実測ヘッドライン（2026-12-04、llama.cpp b12973 Vulkan、
  UD-IQ3_S、32K）: decode 35.2（日本語）/ 36.1（コード）tok/s、MTP ON で 36.3 / 40.8
  （コード +13%、受理率 90%）。RAM は 29.6–30.4 / 31.19 GB と逼迫（VRAM 専用 ~16.1 GB）。
- 実 config（2026-12-04 に公式リポジトリで確認済み）: 40層 (GDN×3+QSA×1)×10 /
  hidden 2048 / 256 experts top-8 + shared / 語彙 248,320 / 文脈 1,048,576 /
  hc_count 4 / n-gram 10,000,000 (layer 2) / MTP 1層 / BF16 113.68 GB。
  初期移植では Vision は明示的に無効化し、テキストのみを対象とする。
- 取り込み元: upstream PR #7774「qwen4exp: Qwen4-35B-A3B (q4_lite) support」
  （Niko1221/Strata、saatvik-viniak、2026-12-04、Open）。公開 GGUF を再量子化せず
  バイト列のままエンジン配置に切り分ける方式で、公式 safetensors の DL は不要。
  注意: PR の実測は V100（CUDA）のみで、HIP / gfx1101 は未検証。これが主リスク。

## Step 0. Inkling 最適化の棚卸しと Qwen4 転用判定
- 入力: 本リポジトリ（`K:\Strata`、`rx7800xt-opt`）の計測記録。主な対象:
  `docs/research/kvq-ab-results.md` と kvq-followup の結果、two-tier KV の stage
  結果、Program A のスイッチ群（`STRATA_INK_KSPLITS16`、`STRATA_INK_FDOT2`、
  `STRATA_INK_TYPE_FAST2`）、MayaInk loadbatch、gfx1101 共通の調整
  （hipBLASLt テーブル、wave32 リチューン等）。
- 各項目を実測根拠付きで **transfer / adapt / dead** に判定する。観点: Qwen4 は
  GDN 主体＋疎な注意で KV 構造が違う、投機はネイティブ MTP が正道（DFlash2 系は
  dead）、量子化パックの詰めはモデル固有（dead）、カーネル調整とメモリ配置の
  手法は形状非依存の部分が transfer 候補。既知の実測例: two-tier KV Stage 1
  （Global KV 515→128 MiB、速度ほぼ無傷）は transfer 候補、Stage 2/3 の圧縮 tier
  decode 経路（2.4–2.6 tps）は dead。
- 成果物: `docs/research/qwen4-transfer-map.md` に項目ごとの表（項目 / Inkling での
  実測効果 / 判定 / Qwen4 での適用先）を書く。実測が無い項目は「未計測」と明記し、
  推測で transfer にしない。
- Step 1 以降はこのマップを入力とする（transfer 項目は適用を優先）。

## Step 1. PR #7774 を参考実装とする gfx1101 実装（エンジン側）
- 方針（pen 指示 2026-12-04）: PR #7774 は NVIDIA/V100 前提の実装とみなし、
  **そのまま取り込むのではなく、設計とプラットフォーム非依存部分を参考に
  gfx1101 向けに作り替えてよい**。差分を出発点にすることは妨げないが、
  HIP で合わない箇所の作り替え・カーネル適合は本ステップの範囲内とする。
- 参考にするもの: q4_lite の形状宣言（in-file MTP の扱い）、`geometry_from_gguf`
  の nextn_predict_layers 読み取り、`qsa_pattn` の G 導出、`iq_pack` の結合
  テンソル分割（`qwen4_split_gguf.py`）、`tokenizer.ggml.pre 'qwen4'` の認識、
  `docs/QWEN4_35B.md` の run config。スプリッタや形状宣言などのホスト側は
  プラットフォーム非依存のはずなので、壊れていない限り PR の設計を正とする。
- **Inkling の既存動作は bit 一致を維持**すること（Qwen4 を使わない経路に差分が
  出ないことを、既存の検証手順で確認する）。新規スイッチは既定OFF。
- 作り替えが大きな箇所は、項目単位で「PR のまま / 作り替え」の判断と理由を
  PROGRESS.md に記録する。同じエラーで2回失敗したら、その項目を記録して
  先に進む（全体を止めない）。
- 形状の正しさは PR 側の宣言を正とする: 40層 (GDN 30 + QSA 10) / hidden 2048 /
  256 experts top-8 / 語彙 248,320 / n-gram テーブル (layer 2) / MTP は trunk 外。

## Step 2. パック作成（GGUF 分割、再量子化なし）
- 変換元は PC に既にある unsloth GGUF `K:\Qwen4-35B-A3B\UD-IQ3_S\`（00001+00002）。
  PR は Q4_K_M で開発されているため、まず IQ3_S で `qwen4_split_gguf.py` を試す。
  分割またはロードが量子化形式を理由に失敗した場合のみ、UD-Q4_K_M（約35 GB）を
  追加 DL して切り替える（その場合は SUMMARY に明記）。
- 分割は量子化バイト列を保持する（dequantize しない）。PLE テーブルは PR の方式
  通り元 shard 2 から `--ple-gguf` で読む。MTP ブロック（blk.40）は trunk から除外。
- 配置と文脈の初期値は PR の `docs/QWEN4_35B.md` の run config を起点に、32K から
  始める（スイープは Step 4）。RAM 逼迫（llama.cpp で 30/31.19 GB）が本環境の
  主制約なので、配置の工夫は Step 0 のマップにあるメモリ系の知見を優先適用する。

## Step 3. 検証ゲート（合格するまで Step 4 に進まない）
- llama.cpp 参照（RESULTS.md のサンプルと同一プロンプト）との照合: greedy で
  KLD / top-1 一致率を測る。
- 判定: KLD ≤ 0.006 級を合格目安とする。超えた場合、この方式では再量子化という
  調整手段が無いため、原因がエンジン側か量子化形式（IQ3_S）かを切り分けて記録し、
  Q4_K_M 切り替えで解決するかを含めて TASK_BLOCKED として報告する。
- 生成の破綻（繰り返し・文字化け・needle 失敗）があれば、速くても不合格として
  報告する（fail closed）。

## Step 4. 初回計測（raw 数値、1変数ずつ、ベースライン先行）
- 32K 文脈: prefill tok/s / decode tok/s / VRAM / RAM。
- 文脈スイープ: 64K / 128K / 256K の decode と VRAM / RAM。
- 比較表: llama.cpp 実測（decode 35.2–40.8 tok/s、RAM ~30 GB）および Inkling の
  現行数字と並べる。
- 結果は `PROGRESS.md` / `SUMMARY.md`（作業ディレクトリ）と、要約を
  `docs/research/` 配下に raw のまま記録する。
- 合格後も作業は `rx7800xt-opt` 上で完結させる（ブランチの新設・マージは不要）。

## ルール（全ステップ共通）
- If `PROGRESS.md` exists in the working directory, read it before doing anything
  and resume from the first incomplete step. Do not redo completed steps.
- Maintain `PROGRESS.md`: after each completed step, append the step name, what was
  done, files changed, and any test results. Update it before starting a long step.
- All deliverables are files (code changes as `implementation.patch` via `git diff`,
  plus a short `SUMMARY.md`). The final chat message is not a deliverable.
- End your final message with exactly `TASK_DONE` — or `TASK_BLOCKED: <one-line reason>`.
- Do not ask questions. Where the brief is ambiguous, take the most conservative
  reasonable interpretation and record the assumption in `PROGRESS.md`.
- Subagents allowed for independent subtasks inside ONE session; integrate their
  results yourself. Custom agents are banned (4x quota).
- If a tool call or command fails twice with the same error, stop that step, record
  what failed in `PROGRESS.md`, and report it in `SUMMARY.md`. Do not keep retrying.
- Do not weaken, delete, skip, or loosen any existing test, assertion, linter rule,
  or gate/CI configuration to make checks pass, and do not reduce the test count.
  If an existing test must change because this brief intentionally changes the
  behaviour it pins, justify it in `SUMMARY.md` (old / new / why).
- 新規スイッチは全て既定OFF。リリース・タグ・ストア提出はしない。
- デスクトップアプリ（sync-strata アプリ）への統合は本ブリーフの対象外
  （エンジンの CLI / ベンチ実行まで）。
