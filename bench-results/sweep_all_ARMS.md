# Qwen4 一括スイープ — アーム一覧（基準: `verify/wave10-to-wave15-rx7800xt` @ `9d0838d1f`）

Muse が `9d0838d1f` のツリーを直接展開して照合した確定リスト（2026-12-05）。
「Neon が実装したはずのもの」を、実測可能性で3つに分けた。

## A. スイープで今すぐ測れる（コードに実在・配線済みを確認）

基準（base_default）は追加環境変数なしの新既定（JA 115.25 / code 140.32 / p16k prefill 2285.85）。
厳守環境変数は `HIP_VISIBLE_DEVICES=0` / `GPU_MAX_HW_QUEUES=1` / `STRATA_PARTIAL_PIN_GIB=13.42` の3つのみ。

| # | アーム | 設定 | 根拠・状態 |
|---|---|---|---|
| A1 | `qsa64` | `STRATA_QSA_SEL_BATCH=64` | 単体では KLD 0.0・完全一致で +0.96%。新既定の上での再判定が未実施 |
| A2 | `dp4a_single` | `STRATA_DP4A_LDS_PAD=1` | コンボ内では悪化したが単体未実測 |
| A3 | `resident` | `--resident-experts` + `STRATA_SSD_KEEPALIVE=0` | Wave 10 Phase 0-A の本命。RAM 24.6→15 GB 級の主張は未実測 |
| A4 | `resident_rowcache` | A3 + `--ple-row-cache 4194304` | Phase 0-A の2段目 |
| A5 | `fuse_graph` | `STRATA_FUSE_WAIT=1 STRATA_FUSE_HITS=1 STRATA_HEAD_MIX_MULTI=1` | Phase 0-B。gfx12 向け群のため gfx1101 では no-op の可能性あり（それも判定結果として記録） |
| A6 | `pf_hc_region` | `STRATA_PF_HC_REGION=1 STRATA_EMB_REUSE_ACCOUNT=1` | Phase 0-B。prefill VRAM 回収系、未実測 |
| A7 | `wmma_v2_only` | `STRATA_WMMA_UNSLOTH=0 STRATA_WMMA_GEMM_V2=1` | Phase 0-C。UNSLOTH が V2 を遮蔽している件の 16K prefill 判定 |
| A8 | `ssd_keepalive_off` | `STRATA_SSD_KEEPALIVE=0` | PLE Direct 経路の単独効果 |
| A9 | `kv_k8v4` | `--kv k8v4`（int8 の代替） | Phase 0-E。非 bit-exact のため分離ゲート（KLD は参考値、採否は pen 判断） |

対象外（判定済み）: `STRATA_L2_PF=2`（KLD 0.006608 で却下確定）、`combo_all6` 系の全合成（干渉で悪化を確認済み）。
別枠: `STRATA_L3_PF=1` の 128K needle 測定はコンテキスト長が違うため、このスイープ（32K）には入れない。

## B. 測る前に配線・実装が要る（スイープ不可）

| 項目 | 実態（`9d0838d1f` ツリーで確認） |
|---|---|
| alesha-v3 ループ | 読込+アリーナ確保は動作するが `session_verify` 経路で発火しない。配線が先 |
| DFlash2 | エンジン本体（`engine/src/core/dflash2.cpp`）と変換ツール（`tools/q4_dflash2_convert.py`）はあるが、Qwen4 用ドラフトパックの作成が未実施。パックを作れば `--draft dflash2 --draft-model PACK` でアーム化できる |
| `STRATA_LOOP_LAYER_K2` | `engine/include/strata/core/v7_think_controls.hpp` のヘッダのみ。engine/src のどこからも include されていない = 死にコード |
| `STRATA_OCTAVE_KV_GFX1101` | `engine/include/strata/kernels/octave_kv_gfx1101.hpp` のヘッダのみ。未配線 |
| SAM ドラフタ | Neon 側のモジュールヘッダのみで、Qwen4 経路に配線なし |
| `STRATA_RESIDENT_SEAL_UNMAPPED` / `STRATA_ARENA_FIX_PIN_FALLBACK` / `STRATA_HIP_ASYNC_PRELOAD` / `STRATA_MTP_KV_RING` / `STRATA_QSA_IDX_FP16` | **名前が docs（ブリーフ/ランブック/Neon監査）にしか存在せず、エンジンコード内に無い**。Wave 10 ブリーフ Phase 1/2 の実装項目だが、`9d0838d1f` 時点で未実装（別名実装の有無は agy 側で要確認） |

## C. モデル導入が要る（エンジン作業ではない）

- Arm D: JA Head（`output-head-ja-q8_0.gguf` 生成）+ PLaMo 3 モデル導入
- Arm E: Gemma 4 モデル導入

## スイープの進め方（`run_opt_sweep_all.py`）

1. **Stage 1 ふるい分け**: A1〜A9 + base を JA/code・128トークン・1回で測定（アームあたり約1分、全体約15〜20分）
2. **Stage 2 確定**: 平均 decode が base 比 +0.5% 以上かつ KLD ≤ 0.006 のアームだけ、JA/code 256トークン×2回 + p16k×2回で確定測定
3. **Stage 3 自動コンボ**: 勝ちアームを利得順に1つずつ積み、改善が続く限り採用（KLD ゲート維持）。全合成の二の舞を避けるため貪欲法
4. 各アームは子プロセス分離 + 420秒タイムアウト。クラッシュ/ハングは記録して次へ進む。結果はアームごとに `sweep_all_summary.json` へ追記され、中断しても再実行で続きから再開する
5. 判定基準: 採用 = ゲイン ≥ +1% かつ KLD ≤ 0.006 / pen 判断 = KLD 0.006〜0.010 / 却下 = それ以外。`kv_k8v4` は常に pen 判断行き
