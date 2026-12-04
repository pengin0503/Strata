# AGY BRIEF — Qwen4-35B-A3B Phase 0 計測パック ＋ Wave 1（T9 / T10 / 5-4）

作成: 2026-12-04（Muse）。対象リポジトリ: `pengin0503/Strata`（PC: `K:\Strata`）。
作業ブランチ: **`rx7800xt-opt` に統一**（pen 指示 2026-12-04）。新規ブランチは作らないこと。
根拠: web-Gemini 設計スウォーム第1次（`~/workspace/qwen4-35b-prep/swarm-design-2026-12-04.md`、31,500字）
＋第2次（`swarm-design-2026-12-04-2.md`、23,835字）。両方とも Muse が repo 実物と照合済み。
**範囲外: 第3次（最新・新規の最適化の自由走行）は本ブリーフに含めない。**
結果が出て Muse が検証した後、別紙の付録として追加する。

Budget: max 2 fix rounds per step, max 240 minutes for this run. When the budget is
exhausted, stop, bring `PROGRESS.md` and `SUMMARY.md` up to date, and end with
`TASK_BLOCKED: budget exhausted`.

## 0. 前提（着手前に確認、無ければ TASK_BLOCKED）
- Qwen4 移植は `rx7800xt-opt` 先端に既に入っている（セッション2 通過:
  32K decode 57.86 / 57.02 tok/s、prefill 2045 / 2214 tok/s、RAM 23.88 GB、push f3dce69a）。
  本ブリーフは移植ではなく、その先端に対する**計測（Phase 0）と最適化 Wave 1**である。
- llama.cpp 参照計測が PC にあること: `K:\Qwen4-35B-A3B\RESULTS.md`
  （32K decode 35.2 日本語 / 36.1 コード tok/s、MTP ON 36.3 / 40.8、RAM 29.6–30.4 GB）。
  これが正しさ照合の物差し。
- 実 config: 40層 (GDN 30 + QSA 10) / hidden 2048 / 256 experts top-8 + shared /
  語彙 248,320 / 文脈 1,048,576 / hc_count 4。重みは UD-IQ3_S（当面の正式対象、100% 差し替え予定のため量子化固有の最適化はしない）。
- KLD 採用基準（全ステップ共通）: **KLD ≤ 0.006 なら採用、0.006–0.010 は pen 判断のため記録して止める、> 0.010 は恒久 OFF**。
  生成の破綻（繰り返し・文字化け・needle 失敗）があれば、速くても不合格として報告する（fail closed）。

## Phase 0. 計測パック（最優先・コード変更ゼロ）
- 先端をそのままビルドし、まずベースラインを取る。`terminal/tools/par/kl_logits.py` で
  llama.cpp 参照（同一プロンプト）との KLD 実数値を確定する。これが無ければ以降の全 A/B は無意味。
- 次に既存スイッチの 1 変数 A/B（各項目で KLD・prefill・decode・VRAM・RAM を raw で記録。1変数ずつ、ベースライン先行）:
  1. `STRATA_GDN_CHUNKED=1` — 第2次で訂正済み: chunked prefill は未実装ではなく、
     `engine/src/prefill/kernels.cu` に WMMA カーネルが既にあり、`:2221` の環境変数ゲートで既定 OFF のため
     `:3126` の直列 quad recurrence に落ちていた。有効化＋チューニングで足りる（難易度 L→M）。
     期待値は下方修正: 4K +5〜10%、16K +8〜14%。注意: FP16 ステージングのため FP32 直列と bit 一致しない。
     KLD が 0.006 を超える場合は長文脈のみ適用（例: `STRATA_GDN_CHUNKED_MIN=8192`）を試す。
  2. `STRATA_VERIFY_DEVICE_HITS=1`（T4 / MoE）
  3. `STRATA_PF_GEMM` vs `STRATA_WMMA_GEMM` — 注意: `gemm.cu:1370-1376` で PF_GEMM が WMMA_GEMM より先に評価され、
     WMMA 指定が横取りされている可能性が高い。各経路を単独で測り、どちらが勝つか切り分けること。
  4. `STRATA_ATTN_PRE75=1`（T3）
  5. gfx1101 hipBLASLt テーブル作成（5-1、テーブル外は自動フォールバック）
- 成果物: `docs/research/qwen4-phase0-results.md` に全 raw 数値。Wave 1 は Phase 0 の数値が出てから着手する。

## Wave 1 Step 1. T9 — hot-expert 頻度プロファイル（最優先実装、decode +10〜+18% 見込み）
- **先行バグ修正（必須）**: `terminal/tools/make_profile.py:33` は `N_LAYER, N_EXPERT = 48, 512` をハードコードしている。
  Qwen4 は 40 層なので、そのままでは 48 層ヘッダを書いて `read_expert_profile()` の層数チェックで拒否される。
  `--n-layer` 引数（既定 48、既存互換維持）を `make_profile.py` と `make_profile_mix.py` に追加し、
  `read_profile` / `read_trace` / `write_profile` / `rank_profile` へ伝搬する。詳細は第2次設計書の T9-1 / T9-2 付録の通り。
  既存テスト `test_make_profile.py` / `test_make_profile_mix.py` は緑を維持すること。
- 頻度プロファイル生成: `collect_profile_traces.py --mode routing` で日本語・コード・英語のバランスコーパス
  （各 15〜20 プロンプト、計 45〜60 プロンプト × `--max-new 256`）の `--dump-routing` トレースを採取し、
  `make_profile_mix.py --n-layer 40 --n-expert 256` で均等重み付け統合して `expert-profile-q4lite-freq.bin` を作る。
- 期待効果（根拠つき）: ヒット率 70% → 85〜93%、CPU ミス 50〜75% 減、自然文 decode +10〜+18%（約 63〜68 tok/s）。
  判定は KLD ゲート＋実測 decode で行い、効果が出なければ OFF のまま報告する。
- MTP（T1）は T9 完了後に載せる。本ステップでは MTP 配線に触れないこと。

## Wave 1 Step 2. T10 — PLE オーバーラップ（4K TTFT / prefill +12〜+17% 見込み）
- 対象: `engine/src/prefill/prefill.cpp`（`:2614` 付近の ple_copy 生成条件、`~4335` の ple_gather、
  `~4390-4590` のチャンクループ）。詳細は第2次設計書の T10 付録の通り。
- 新規スイッチ（全て既定 OFF）: `STRATA_PLE_WARM_CHUNK`（チャンク 0 のマイクロチャンク）、
  `STRATA_PLE_PREISSUE=1`（Early Pre-issue）、`STRATA_PLE_COPY_STREAM_GENERIC=1`（汎用コピーストリーム）。
- 各スイッチ単独で A/B し、KLD ゲートを通ったものだけ残す。TTFT と prefill を 4K / 16K で測る。

## Wave 1 Step 3. 5-4 — `qwen4_split_gguf.py` のストリーミング化＋MTP 同時切り出し（ツール側）
- 対象: `terminal/tools/qwen4_split_gguf.py`。現行は blk.40 を単純破棄し全テンソルをメモリ経由で書き出すため、
  将来の重み差し替え（例: UD-Q4_K_M 約 35 GB）時に RAM 31.19 GB 環境で OOM リスクがある。
- `--mtp-out <path>` オプション（既定 OFF）で blk.40 を別 GGUF へ同時切り出ししつつ、テンソルコピーを
  64 MiB チャンクのストリーミング書き出しに改める。将来の重み差し替えと T1（MTP 配線）の事前準備。
- 検証: 出力 GGUF の SHA-256 が現行ツール出力と完全一致すること（`test_qwen4_split_gguf.py` 拡充）。
  35 GB 級変換時の RAM ピーク < 512 MiB を目標とする。

## 対象外（本セッションではやらない）
- Wave 2（T7 Step 1 & 2、T5 Phase 1、T6）および Wave 3（T1 MTP 配線、MoE 形式非依存強化、T4）。
  Phase 0 ＋ Wave 1 の数値が出てから次のブリーフで扱う。
- 見送り継続: T8（FP8 KV 保存）、Windows HIP での `--adapt-async 1` / `STRATA_ADAPT_OVERLAP=1`。
- 量子化固有の候補（将来メモ: `STRATA_EXPERT_V2`、`STRATA_PLE_COMPACT` 等）は設計対象外。
  将来の正式重みが該当系統だった場合のみ個別検討する。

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
- 新規スイッチは全て既定OFF。Inkling 側の既存動作は bit 一致を維持すること。
  リリース・タグ・ストア提出はしない。デスクトップアプリへの統合は対象外。
