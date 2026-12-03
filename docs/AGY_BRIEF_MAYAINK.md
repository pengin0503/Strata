# AGY Brief — MayaInk-AMD 転用候補の実装 (M-A / M-B / M-D-chunk / M-C)

対象リポジトリ: `pengin0503/Strata`、ブランチ **`rx7800xt-opt`**（このファイルがあるブランチ）。
背景: `docs/RX7800XT_NEXT_ROADMAP.md` **§6** を先に読むこと。本 brief はその実装手順。

## 環境と前提

- 対象機: Ryzen 7 9700X / 32 GB DDR5 / RX 7800 XT (gfx1101, 16 GB) / Windows、この 1 台専用
- モデル: Abiray `Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-IQ3_S.gguf` + DFlash 2、KV fp8
- 参考実装: https://github.com/FeliksMaks/MayaInk-AMD (MIT、v1.5.2)。**読むのは `OPTIMIZATION.md` / `BENCHMARKS.md` / `CHANGELOG.md` と該当カーネルだけ**。コードの直接コピーはしない（系譜と構造が違う）。考え方だけをこちらのコードに合わせて実装する
- 参考値（相手・ISTA パック・FP16 KV・ctx 8K）: 7800 XT で decode 82.9（短）/ 77.8（4K 後）、prefill 2,508 @4K

## 現在のベースライン（この brief 作成時点の README 値、Step 0 で再測する）

- Bench prefill (4K): 2,237.1 tok/s / Bench decode (4K, plain): 64.6 tok/s
- Probe plain (code / chat): 73.97 / 73.94 tok/s / Probe DFlash 2 (code / chat): 106.25 / 70.29 tok/s
- Max context: 128K 常用 / 192K 検証済み（KV pre-size、`STRATA_INK_KV_PRESIZE_MAX_CTX=32768` が app host 既定）

## 絶対ルール

1. **ベースライン先行**: Step 0 の再測が終わるまでコードを変えない
2. **1 変数ずつ**: 1 ステップ = 1 変更。各ステップで A/B（交互 2〜3 回、中央値）を取る
3. **2 回失敗で停止**: 同じステップで 2 回失敗（ビルド不能・パリティ不一致・悪化の再現）したら、そのステップを打ち切り、理由を結果ファイルに書いて次へ進まず報告する
4. **テスト整合性**: テストやゲートを弱めない・スキップしない。仕様変更でテストを直す場合は旧/新/理由を結果ファイルに明記
5. **bit-identical ゲート（M-E 以外の全ステップ）**: `--selfcheck --kv fp8` クリーン + greedy 生成トークンがベースラインと完全一致。不一致ならその変更は採用しない
6. **リリース/タグ禁止**。コミットは `rx7800xt-opt` へ、ステップ毎に分け、メッセージに実測値を含める
7. 結果は `docs/MAYAINK_PORT_RESULTS.md` に逐次記録（生の数値を書く。良し悪し両方）

## やらないこと（実施済み・対象外、§6.2）

- REQ8 的な dense 再量子化（Q8_G32 で実施済み）
- 型別 expert 専用カーネル（Phase 1 で 48/48 完了済み）
- rel-pos bias の in-kernel 計算 / UD-IQ4_XS 対応 / IK2_PIPE 的な dispatch 統合
- §6.3 の「試して捨てた」一覧にある手法の再試行

## Step 0 — ベースライン再測

- `--bench`（4K）と probe（plain / DFlash 2、code / chat）を各 2 回測り、中央値を結果ファイルに記録
- `STRATA_HIP_PROF=2` のプロファイルも 1 回取り、小さい内積カーネル群（router、loop gate 系、sink、combine、merge、`res_ctrl` 群）の ms/tok と全体比を記録する（M-A の対象選定に使う。prof モードは graph capture を無効化するので、絶対値でなく内訳比として使うこと）

## Step 1 — M-A: 小さい内積カーネルのロード先行バッチ化

考え方（Maya `OPTIMIZATION.md` の decode 節）: 逐次ループ

```
for (i = lane; i < K; i += 32) a += h2f(w[i]) * x[i];   // 毎ステップ load 待ち
```

を、先に N 本（Maya は 24）まとめてロードしてから**同じ加算順序で** FMA する形に変える。結果は bit-identical、消えるのは load レイテンシの連鎖だけ。

手順:
1. Step 0 のプロファイルで重い順に小内積カーネルを特定する。候補: loop gate の BF16 GEMV 群（`k_bf16_gemv` 系）、`res_ctrl` 群（`down_hiocc3` / `up3` 等）、attention sink、MoE combine、attn merge。router（`k_f32_gemv_hiocc`）は hiocc 化済みなので、逐次ロード型になっている箇所だけが対象
2. カーネル群ごとに 1 つずつ適用し、その都度 A/B + bit-identical ゲート。通過しなかった群は戻す
3. 先行本数は 24 を起点に、レジスタ圧で occupancy が落ちる場合は 12 / 8 も試す（それ以上は深追いしない）
4. 目標感: 合計で plain decode +3% 以上なら採用継続。群単位で +1% 未満しか出ないものは戻してよい

## Step 2 — M-B: 出力ヘッドの複数ブロック先行ロード

- unembed（`F_Q8ROW` LDS 経路）のブロック処理で、次 2〜3 ブロック分のロードを先行発行する（Maya v1.5.2 の Q6_K 3 ブロック in-flight と同じ発想をこちらの形式に合わせて）
- A/B + bit-identical ゲート。plain で変化がなくても DFlash 2 (code) で効く場合があるので両方測る

## Step 3 — M-D (chunk のみ): Prefill chunk 4096 の A/B

- コード変更なし。prefill chunk 2048（現行）vs 4096 を、context 48K / 64K / 128K の 3 条件で A/B（prefill tok/s と VRAM 余量を記録）
- Maya の知見: 4096 は +4〜8% だが VRAM +約 1.3 GB、カードが満杯に近い条件では逆転する。128K pre-size と競合する条件では採用しない
- 結果が条件依存なら「どの条件でどちら」という形で結果ファイルに残し、既定値は変えない（変える場合は理由を明記）

## Step 4 — M-C: FP8 KV decode attention の WMMA 化（大きめ、Step 1〜3 の後に判断）

- 着手前に設計メモを結果ファイルに書く: 現行 `k3_flash_splitkv_part` 系のどこを WMMA (16x16x16 FP16) 経路に置き換えるか、FP8→FP16 ビット操作変換（値を exact/256 として作り、256 を logit / value スケールへ畳み込む方式）をどう入れるか
- ゲート: bit-identical は求めない（演算経路が変わる）。代わりに greedy parity（ベースラインとのトークン一致、128K で 64 トークン）+ 153K needle 相当の長文脈チェック + selfcheck を必須とする。不一致が near-tie で説明できない場合は採用しない
- 計測は 4K / 32K / 128K の 3 文脈長で decode を測る（長文脈ほど効く想定）

## 完了報告

- `docs/MAYAINK_PORT_RESULTS.md` に全ステップの生数値・採用可否・理由を揃え、最終コミットまで push する
- README の数値更新はこの brief の範囲外（実測が締まってから別途判断する）
