# AGY BRIEF — Qwen4-35B-A3B Wave 10（即効 RAM/SSD 施策＋低リスク修正＋本家エンジン比較計測）

作成: 2026-12-05（Muse）。対象リポジトリ: `pengin0503/Strata`（PC: `K:\Strata`）。
作業ブランチ: **`rx7800xt-opt` に統一**。新規ブランチは作らないこと。
根拠: Neon 監査レポート（Muse が repo @ `142cdfe` で主要主張を照合済み：
WMMA V2 シャドウと `need_ranges` クリアは実在を確認）、Wave 9 実測（本線 `w9_final`）。

**進め方（重要）**: ステップ間では止まらず、確認待ちもせず、最後まで通しで進めること。
Budget: max 2 fix rounds per step. When the budget for a step is exhausted, record the
findings in `PROGRESS.md`, leave the feature OFF (fail closed), and move to the next step.
End the run with `TASK_DONE` or `TASK_BLOCKED: <reason>` plus an up-to-date
`PROGRESS.md` / `SUMMARY.md` / `implementation.patch`.

**計測計画**: Phase 0 の各ブロックは単一ケースの A/B（それ自体が計測）。
フルスイート（32K ja/code・16K prefill・128K/256K needle）は **Phase 0 の勝者確定後と
全 Phase 完了時の2回だけ**。計測は同梱の `tools/bench/strata_wave_bench.py` を使うこと。

## 0. 前提・基準・絶対ルール
- 先端が `142cdfe` 以降であること。**基準 `w9_final`**（12スイッチ）:
  `STRATA_WMMA_GEMM=1 STRATA_GDN_CHUNKED=1 STRATA_VERIFY_DEVICE_HITS=1
  STRATA_GDN_FUSE_GFX11=1 STRATA_WMMA_GEMM_V2=1 STRATA_QSA_PREFILL_FUSE_GFX11=1
  STRATA_GR_Q8_DOWN_MODE=2 STRATA_GR_Q8_UP_MODE=2 STRATA_VERIFY_QDEDUP=1
  STRATA_WMMA_UNSLOTH=1 STRATA_L2_PF=1 STRATA_PF_MOE_FUSED_DEQUANT=1`
  ＋頻度プロファイル＋`--mtp mtp-rt-q4 --spec 3 --expert-cache auto --kv int8
  --prefill 4096 --vram-reserve-mib 512`、32K。
  参考実測: decode 日本語 112.49 / コード 139.40、16K prefill 3,575、
  Peak System RAM 約24.6 GB。
- **`ink_*` 完全非改変**: 各コミット後に
  `git diff --name-only 142cdfe | Select-String -Pattern '(^|/|\\\\)ink_'` の出力が
  0行であることを確認すること。1行でも出たら即差し戻し。
- **品質ゲート**: bit-exact を謳う項目は Greedy Top-1（MD5）完全一致＋Needle 3/3＋
  Decode 中の SSD 読込増なし。非 bit-exact 項目は個別に **ΔKLD ≤ 0.006**＋Needle 3/3。
  汎用ゲート: ΔKLD 0.006–0.010 は pen 判断待ち（既定 OFF）、> 0.010 は恒久 OFF。
- 量子化非依存を維持。新規コードは全て opt-in（既定 OFF）。

## Phase 0-A. RAM 大幅削減＆SSD ウェア根絶（ゼロコード・最優先）
基準バイナリのまま、以下を順に A/B し、勝者のみ繰り越す:
1. `--resident-experts` ＋ `STRATA_PLE_PROBE=0` ＋ `STRATA_SSD_KEEPALIVE=0`
2. 上記に `--ple-row-cache 4194304`（376 MiB）を追加
- 採択基準: Peak System RAM が 24.6 GB から大きく低下（目標 14.5–16.5 GB）、
  速度劣化 ±1% 以内、Top-1 MD5 一致、Decode 中 SSD 読込増なし。
  Working Set と System RAM の両方を記録すること。

## Phase 0-B. 既存スイッチの解放 A/B（bit-exact 前提）
1. HIP Graph 融合群: `STRATA_FUSE_WAIT=1 STRATA_FUSE_HITS=1 STRATA_HEAD_MIX_MULTI=1`
  （`verify.cpp` の gfx12 限定群）。**注意: `STRATA_ONE_TOKEN_COMMIT=1` は Wave 5 で
  単独負け（低速＋code ΔKLD 0.0072）の実績がある**。単独で再測し、融合群との
  組合せでも基準を超えない場合は採用しないこと。
2. Prefill VRAM 回収: `STRATA_PF_HC_REGION=1 STRATA_EMB_REUSE_ACCOUNT=1` を
  128K / 256K で測り、expert スロットの回復を確認する。

## Phase 0-C. WMMA シャドウ解消 A/B
`wmma_gemm.cu:430-458` で `STRATA_WMMA_UNSLOTH=1` が V2 経路を遮蔽している
（Muse 照合済み）。16K prefill で `STRATA_WMMA_UNSLOTH=0 STRATA_WMMA_GEMM_V2=1`
単独を測り、現行（UNSLOTH）と比較する。Phase 3 の LDS パディング修正後に再比較する。

## Phase 0-D. Windows ランタイム env＆L3 プリフェッチ
1. `PAL_ALWAYS_RESIDENT=1` ＋ `PAL_PREPINNED_MEMORY_SIZE=512`（単位 KB）。
   WDDM OOM や RAM ページングが出たら即ロールバック。
2. `GPU_MAX_HW_QUEUES=6`（既定4）と tok/s・ジッタを比較。
3. `STRATA_L3_PF=1` を 128K needle で測る（Wave 5 では 32K で負けの実績あり。
  長文脈でのみ意味があるかの切り分け）。

## Phase 0-E. `--kv k8v4` の単独ゲート検証（非 bit-exact・分離評価）
bit-exact 検証へ誤差を混ぜないため単独で評価する。ΔKLD ≤ 0.006 かつ
128K/256K Needle 3/3 を満たせば「長文オプション」として記録する（本線には入れない）。

## Step X. 本家 q4-lite エンジンの比較計測（計測のみ・フォーク無変更）
pen の方針「本家が勝っている所は全部取り入れる」の判定材料として、同じ実機・
同じ重みで本家公式エンジンを測る:
1. **事前にフォーク側のアプリ実行設定 JSON をバックアップ**する
   （`%LOCALAPPDATA%\Strata\install\strata-qwen4-35b-a3b-ud-iq3_s.json`）。
2. 公式アプリ／Terminal を v0.2.27 へ更新し、Qwen4 用エンジン
   （`strata-q4-lite` 系）で **手元の Unsloth UD-IQ3_S GGUF そのまま**を
   ロードする（.strata パックの 97 GB DL はしない）。MTP ドラフトも
   公式手順で有効化できる範囲で有効化する。
3. 32K で日本語・コード decode と 16K prefill を測り、VRAM / System RAM /
   expert スロット相当の数字と共に記録する。コンテキスト上限の実地確認
   （512K ロード可否）も取れる範囲で。
4. 終了後、フォーク側の実行設定が無傷であることを確認する（壊れていたら
   バックアップから復元）。結果は「本家が実測で勝っている項目」の一覧として
   results に分離記録すること（この Wave ではフォークへ取り込まない）。

## Phase 1. Host RAM・OS キャッシュ・起動時間パッチ（全 opt-in、ΔKLD = 0 前提）
1. `STRATA_RESIDENT_SEAL_UNMAPPED=1`（`generate.cpp:12117`,
   `expert_source.cpp:3128`）: 常駐完了後の `map_view()` 再マップを抑止する。
2. `STRATA_ARENA_FIX_PIN_FALLBACK=1`（`expert_source.cpp:6817, 6918`）:
   `need_ranges` クリア時に `padded_` を戻し `load_experts_direct` を復活させる。
   **実装前に、現行の fallback が実際に何をしているか（ByNeed 空レンジ時の
   PinnedArena の挙動）をコードで確定し、パッチ前後で Working Set と
   ロード経路がどう変わるかを計測で示すこと**（推測で進めない）。
3. `STRATA_HIP_ASYNC_PRELOAD=1`（`expert_cache.cpp:864-898`,
   `generate.cpp:9793-9816`）: スロット充填を 2 スロット・ピン留めリングの
   非同期 H2D 化し、起動時 VRAM 充填を高速化する。
4. `STRATA_GGUF_HEADER_CACHE=1`（`gguf_reader.hpp:404`）: GGUF ヘッダの
   多重パースをプロセス内キャッシュで 1 回に集約する。

## Phase 2. VRAM 回収＆512K ピーク対策（全 opt-in）
1. `STRATA_MTP_KV_RING=1`（`layer.cpp:738-756`, `mtp.cpp:513-538`）:
   MTP 用フル KV と未使用 `idx_pooled` をリング KV 化して排除する
   （512K で約 -587 MiB 見込み、ΔKLD = 0 が条件）。
2. `STRATA_QSA_SEL_BATCH=64`（`prefill.cpp:1596, 3770`）: `sel_batch` 256 → 64 で
   512K/1M の `sel_scores` ピークを抑える（Phase 0-D の PAL 検証と併せて
   512K の前提条件にする）。
3. `STRATA_QSA_IDX_FP16=1`（`layer.cpp:799`, `qsa_select.cu`）: `idx_pooled` を
   FP16 格納にする。**非 bit-exact のため個別ゲート**（ΔKLD ≤ 0.006＋Needle 3/3）。

## Phase 3. カーネル不具合修正＆堅牢化（全 opt-in、ΔKLD = 0 前提）
1. `STRATA_L2_PF=2`（`verify_kernels.cu:1973-1986`）: 16 KB/thread ストライドを
   連続 128 B ライン走査へ変更し MALL プリフェッチを正常化する。
   `STRATA_PF_HC_REGION=1` との競合は A/B で判定する。
2. `STRATA_DP4A_LDS_PAD=1`（`hip_unsloth_dp4a.cu:413, 480`）: `res[kLdsNt][64]` を
   `[68]` へパディングし LDS バンクコンフリクトを解消する。完了後に
   Phase 0-C の WMMA 勝者を再確定する。
3. 堅牢化マイクロ修正（出典: Speedy / Avalon）: `native_router.cu` の不要バリア削除、
   `shared_expert.cu` の nullptr ガード、`conversation_snapshot.cpp` の
   短ヘッダ（<512 tok）チェックポイント省略。

## 成果物・終了条件
- `docs/research/qwen4-wave10-results.md`（新規）: Phase 0 の全 A/B と採否、
  Step X の本家比較、Phase 1–3 の実装と計測、最終本線候補を記録。
- `PROGRESS.md` / `SUMMARY.md` を更新し、`implementation.patch` を生成すること。
- 完了したら変更一式をコミットし、`rx7800xt-opt` へ push すること。
- 終了宣言は `TASK_DONE`、致命的な前提不足のみ `TASK_BLOCKED: <理由>`。
  個別ステップの失敗は BLOCKED ではなく「OFF のまま記録して前進」で処理すること。
- **即時ロールバック条件**: ink_* 差分発生 / bit-exact 項目の Top-1 MD5 不一致 /
  非 bit-exact 項目の ΔKLD > 0.006 または Needle < 3/3 /
  PAL 有効時の WDDM OOM・ページング / Decode 中 SSD 読込の増加。
