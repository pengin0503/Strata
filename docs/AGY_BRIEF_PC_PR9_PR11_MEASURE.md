# AGY BRIEF (PC): PR #9 + #10 + #11 全最適化の漏れなし実測 + DFlash2 導入実測

対象ブランチ `feat/pr11-thinking-adaptive-loop-flash-prep`（PR #9 + #10 + #11 の全14パッチ統合済み）をチェックアウトし、未実測の全最適化を漏れなく実測して最終レポートを作成する。

## 前提（2026-12-06 更新: Qwen4 の looped は無効が確定）

- Qwen4-35B-A3B に対する後付けループ（alesha-v3 / Titus Looped）は、**実測で効果がないことが確定している**。根拠: (1) 2026-12-05 の実機切り分けで、ロード成功後もセッション側でループが実質発火せず T=1/2/3 が同速だった。(2) メカニズム解析でも、Loop 入口（Layer 12）で隠れ状態の約98.5%が残差接続を素通りし（新規信号 約1.5%）、後付けアダプタのゲートがほぼ閉じたまま（≒恒等写像）になることが示され、他の再現検証者2名も同結論。ループ前提で事前学習されたモデルでない限り、後付けループはほぼ空回しになる。
- したがって本ブリーフでは **ループは全アーム OFF（T=1）が原則**。ステップ3(d) は確認アーム1本だけに縮小する。PR #11 の AdaptiveLoopController 自体は「将来、ネイティブにループ学習されたモデルが出たときの資産」として残すものであり、削除はしない（ステップ1の単体テストは実施する）。
- alesha-v3 は MTP / DFlash2 と排他であり、ON にすると MTP の高速化まで捨てる二重の損になる。本ブリーフの主戦場は **Normal（T=1）+ MTP + PR #9〜#10 カーネル群 + Win11 PVM + Thinking 効率化** の組み合わせで「最速かつ最も賢い普段使い設定」を確定させること。

## 対象モデル・環境・厳守事項

- モデル: 手元の Qwen4-35B-A3B (`UD-IQ3_S` `.strata`)
- GPU安全上限: 全アームで `STRATA_HIP_SAFE_CAP_MIB=14848`（14.50 GiB超過禁止）
- PRマージ・タグ・リリース禁止。`ink_*` 無変更。
- 計測作法: 各A/Bはウォームアップ1回＋交互実行（Baseline→Opt→Baseline→Opt）各3回、中央値を採用。
- **全アーム共通の記録列**: PP tok/s / TG tok/s / TTFT / Peak VRAM / **Peak RAM（ワーキングセット最大値）** / 出力トークン列ハッシュ / 採否判定。
- **MTP/spec の扱い（全ステップ共通ルール）**: 各ステップで使用した spec 設定（OFF / `--spec N` / `--draft...`）を必ずレポートに明記する。ステップ3(d) と 3.6 以外の CLI 計測は、特に指定のない限り **常用構成（MTP ON、`--spec 3`）** で行う。`STRATA_WIN11_RT_OPT` と `STRATA_WIN_GPU_PRIO` はステップ3(e) 以外の全アームで明示的に OFF（未設定）にする。
- **ループの扱い（全ステップ共通ルール）**: alesha-v3 / AdaptiveLoop 系のスイッチ（`STRATA_ALESHA_V3_*` 一式）は、ステップ3(d) の確認アーム以外では **全て OFF（T=1）** にする。ステップ5 の Combo にも絶対に含めない。
- 進捗は `PROGRESS.md` に随時記録すること。同じ箇所で2回失敗したら、その項目は「測定不能（理由）」として記録して先へ進み、全体を止めない。完了時は結果ファイルのパスと `TASK_DONE` を明記する。

## ステップ 0: プロンプトと条件の固定

- 短文・長文・推論の各プロンプトは `tools/bench/profile_corpus.json` から選び、使用したエントリ（IDと本文）をレポートに記録する。推論タスク用に、正解が一意に決まる質問5問（計算・論理）を固定セットとして用意し、質問文と正解もレポートに記録する。以後の全ステップで同一プロンプトを使う。

## ステップ 1: ビルド＆静的検証

- `.\tools\APPLY-MEGA-OPT-WIN11.ps1` を実行し、全14パッチ適用・`hip-win11-gfx1101-zen5` ビルド・`gfx1101` ゼロスピルISAガード・`cpu-check` を完了させる。
- `engine/tests/pr11_thinking_adaptive_loop_test.cpp` も Windows 上でビルド＆実行し全7テスト通過を確認する。

## ステップ 1.5: パッチ適用とスイッチ実在の検証（測定開始の前提）

このブランチは「未適用ソース＋パッチ」の形で、ステップ3〜4のスイッチの大半はパッチ適用後に初めてソース内に現れる。**適用に失敗したパッチのスイッチは、環境変数を立てても無言で無効化され、偽の「効果なし・出力一致」が記録される。** これを防ぐため、測定に入る前に必ず:

- 適用ログに失敗ハンク・`.rej` ファイルがないことを確認する。
- パッチ適用後のツリー（およびビルド成果物）に対し、ステップ3〜5で使う全スイッチ名を grep し、**全て実在することを確認**する。対象: ステップ3(a)〜(e)、3.6、4(a)〜(c) に登場する全ての `STRATA_*` / `STRATA_ALESHA_*` 名。
- 実在しないスイッチがあれば、そのアームは測定せず、レポートの「測定不能」節にスイッチ名と理由を記録する（黙って測らない）。

## ステップ 2: Baseline 確定 ＋ 現行ビルド参照アーム

- **Baseline**: パッチ適用済みツリーのビルド、全スイッチOFF、greedy `temp=0`。短文（約512 tok入力 / 256 tok生成）と長文（約8K〜32K tok入力 / 256 tok生成）の2条件で全記録列を取る。
- **参照アーム REF**: 現行の常用ビルド（`rx7800xt-opt` 先端のビルド）で同じ2条件を同じ作法で測る。パッチにはスイッチで守られていない常時ONの変更も含まれるため、PRスタック全体の現行比はこのアームでしか見えない。最終判定表には Baseline 比と REF 比の両方を載せる。

## ステップ 3: CLI（`strata.exe`）個別 A/B アブレーション

各スイッチONで Baseline と出力完全一致（＝ΔKLD=0）かも確認する。出力が変わる設計のもの（(d)、3.6、ステップ4）は一致判定の代わりに品質・受入率で判定する。

- (a) PR #9 Wave A–D 群: `STRATA_HIP_FAST_EVENTS=1`, `STRATA_KV_Q8_DEDUP=1`, `STRATA_GFX1101_KV_IC=1`, `STRATA_HIP_DEQUANT_WIDE=1`, `STRATA_GR_UP75=1`, `STRATA_PF_MOE_FUSED_DEQUANT=1`, `STRATA_PF_FUSED_Q6K=1`, `STRATA_PF_FUSED_Q8GU=1`, `STRATA_ROPE_FAST_BUILD=1`, `STRATA_QSA_SEL_BATCH=1`, `STRATA_PLE_SIMD_FIX=1`, `STRATA_ZEN5_6WORKERS=1`
- (b) PR #10 Waves 1–5 群（`tools/BENCH-PR9-PR10-WIN11.ps1` を活用）: `STRATA_ROUTER_W32_NOSPILL=1`, `STRATA_L2_PF=3`, `STRATA_HIP_SPLIT_GREEDY=1`, `STRATA_HIP_WARP_Q8K=1`, `STRATA_GFX1101_EW_FUSE=1`, `STRATA_RDNA3_SCOPED_DOORBELL=1`, `STRATA_GFX1101_MOE_VEC4=1`, `STRATA_ROPE_WAVE32_FAST=1`, `STRATA_QSA_SEL_NT=1`, `STRATA_RDNA_MMVQ_NT=1`
- (c) PR #11 Win11 `.strata` 先読み群: `STRATA_WIN32_PVM_BLOB=1`, `STRATA_IO_PF_SORT_CONF=1`（単独＆併用）。**各アームでコールドスタート計測も追加**: プロセス起動→ロード完了までの時間と、初回リクエストの TTFT を、ウォームアップ前の状態で1回測る（先読みの効果はウォームアップで消えるため）。
- (d) PR #11 Looped 群 — **【縮小】確認アーム1本のみ**（前提節の確定所見により、フルアブレーションは実施しない。※MTP / DFlash2 は必ず OFF）:
- 短文条件のみで `alesha-v3` 固定 **T=2** vs OFF（T=1）を1組だけ測り、TG と出力の差分メモを記録する。目的は「このビルドでもループが寄与しないこと」の確認のみ。
- `STRATA_ALESHA_V3_THINK_ONLY` 連動アームと `STRATA_ALESHA_V3_ADAPTIVE` 適応アームは **実施しない**。ステップ6のレポートでは「測定不能」ではなく「**意図的に省略（looped 無効の確定所見による）**」として記録する。
- (e) **Win11 リアルタイム優先度アーム**: `STRATA_WIN11_RT_OPT=1` 単独（`STRATA_WIN_GPU_PRIO` はこのアームでのみ併用の可否を記録し、他アームへ混入させない）。

## ステップ 3.5: spec 窓スイープ（MTP の最適窓の確定）

- 長文条件で `--spec 0 / 1 / 2 / 3 / 4` × `STRATA_SPEC_COST=0 / 1` の10通りを測り、tokens/round・ms/round・TG tok/s を記録する（`--spec 0` = MTP OFF の参照点。`--spec 5` は過去の実測で `--spec 4` 時点から悪化が確認されているため対象外）。常用構成の `--spec` 値が本当に最適か、これで確定させる。主戦場は Normal（T=1）+ MTP であり、この結果がステップ5の常用構成を決める。

## ステップ 3.6: DFlash2 の導入と実測（PR #8 由来、PC でインストール）

DFlash2 はこのブランチに含まれていない（PR #8 / Wave 25 側）。以下を PC 上で行う:

1. PR #8 のブランチ（`refs/pull/8/head`）を取得し、その中の **`patches/wave25_dflash2_qwen4_parity.patch` のみ** を、14パッチ適用済みツリーへ追加適用する。競合した場合は無理に解決せず、この節を「測定不能（パッチ競合）」として記録して先へ進む（2回まで試行可）。
2. 再ビルドし、`--draft dflash2` 経路が Qwen4 で有効になることをステップ1.5と同じ方法で確認する。
3. Qwen4 用 DFlash2 ドラフトパックを `tools/dflash2_pack.py` で手元の `UD-IQ3_S` モデルから生成する（リポジトリ内のドキュメント手順に従う）。パックが生成できない場合は理由を記録してこの節を終了する。
4. 実測（DFlash2 使用時は MTP レイヤはロードしない＝ `--draft dflash2` のデフォルト動作）: 短文・長文の両条件で、**DFlash2 vs Baseline vs MTP `--spec 3`** の3者を比較し、tokens/round（受入率）・TG・出力ハッシュ（DFlash2 も検証型なので完全一致が期待値）・VRAM/RAM を記録する。

## ステップ 4: `strata serve` 経由の実測（OpenAI互換エンドポイント経由、短文＋推論タスク）

- (a) SSE高速化: `STRATA_SSE_FAST=1` + `STRATA_SSE_COALESCE_FIRST=1` の TTFT 差分。**総応答時間も併記**する（初回トークンの抱き合わせで総時間が犠牲になっていないか確認）。
- (b) Thinking 効率化（ステップ0の固定5問セットで、思考トークン数・総応答時間（秒）・正解数を比較）:
- (b1) **純粋アーム**: `STRATA_THINK_HESITATION_PENALTY=-2.0` と `STRATA_THINK_DEFAULT_BUDGET=4096` を手動で設定（プリセットは使わない）。
- (b2) **バンドルアーム**: `tools/RUN-PR11-THINK-PRESETS-WIN11.ps1 -Preset ThinkEfficient` をそのまま使う。ただしこのプリセットは `STRATA_WIN32_PVM_BLOB=1` と VRAM キャップも同時に設定するため、結果は「プリセット全体の効果」として (b1) と分けて記録する。
- 比較相手は Baseline（思考系スイッチOFF）。
- (c) **GDN thought rewind スモーク**: `STRATA_GDN_THOUGHT_REWIND=1`（`STRATA_GDN_SNAP_INTERVAL` はデフォルト）で同じ5問セットを回し、思考トークン数・総時間・正解数と、クラッシュや出力破綻がないことを確認する。

## ステップ 5: 最終決戦（Winning Combo vs Baseline）

- ステップ3〜4で「ΔKLD=0 かつ明確に高速化（または思考効率向上）」した勝ちスイッチだけを全部組み合わせた Combo を作り、短文・長文の両方で Baseline と最終比較する。**ループ系スイッチは勝敗にかかわらず Combo に含めない**（前提節参照）。想定する最終形は「PR #9〜#10 の勝ちカーネル + Win11 PVM + Thinking 効率化の勝ち項目 + ステップ3.5で決めた `--spec`」である。
- **Combo は2構成で測る**: (i) 測定時と同じ構成、(ii) **常用構成（MTP ON、`--spec` はステップ3.5の勝ち値）**。常用で効かないスイッチは採用リストから外す。
- DFlash2 がステップ3.6で勝った場合は、env Combo とは混ぜず「ドラフタ構成の選択肢」として別行で最終比較に載せる。

## ステップ 6: 成果物

- 全実測表（PP / TG / TTFT / Peak VRAM / Peak RAM / 出力一致 / 採否判定、Baseline 比・REF 比の両方）と推奨環境変数セットを `docs/benchmarks/win11-rx7800xt-pr9-pr11-results.md` に保存し、生ログのパスも添えて報告する。
- **「測定不能・対象外」節を必ず含める**: ステップ1.5で実在しなかったスイッチ、3.6で導入できなかった場合の理由、その他測れなかった項目を全て列挙する。黙って落とした項目が1つもない状態が、このレポートの完成条件。
- 対象外として明記するもの: IQ4_XS へのモデル載せ替え（別セッション）、PR #8 の DFlash2 以外の項目。
- 意図的に省略したものとして明記するもの: alesha-v3 の THINK_ONLY 連動アームと ADAPTIVE 適応アーム（looped 無効の確定所見による。確認アームのみ実施）。AdaptiveLoopController は将来のループ学習済みモデル向け資産として保持し、削除しない。
