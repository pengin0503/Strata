# Phase C (Wave 8–11) 実装前レビュー補足 & 外部候補リスト（2026-12-10）

- **対象ブランチ / 基準**: `rx7800xt-opt`（Wave 7C `e2d843df` / 設計書 `15acce31` / `lxe` 抽出 `4424503c`）
- **対象設計書**: `docs/MIX1_WAVE8_10_DESIGN.md`
- **不変条件**: `0-SSD`（`pswpin_delta == 0 && pswpout_delta == 0`, `STRATA_DRIVE_TEMP` UNSET）、`STRATA_HC_Q8=0`、`STRATA_KV_FP8=0`、`ΔKLD <= 0.005`（bit-exact 優先）、新最適化はデフォルト OFF（opt-in）、`engine/src/split/`・`engine/src/inkling2/` 保護、`LGPL-3.0-or-later` 準拠。

## 1. 最新コミット・設計書に対する実装前チェック（5点）

1. **256K（`--kv k8v4`）時の prefill ピーク VRAM 上限**
   - 設計書の `14.30 GiB` は常駐合計であり、prefill 中の活性値・WMMA スクラッチ・HIP Graph ワークスペースが乗ると `linux-display` 上限（`15,360 MiB`）に接触しやすい。
   - 動的 ubatch や長文脈 prefill を導入する際は、`peak_vram <= STRATA_HIP_SAFE_CAP_MIB - 512 MiB` を満たすよう **長文脈時に prefill chunk を自動縮小するキャップ** を必須にする。
2. **FR-Spec 56K（`57.8 MiB`）の 64 MiB MALL 競合**
   - 推論中は活性値・GDN state・一部重みも 64 MiB MALL を共有するため、48K（`49.5 MiB`）→ 56K（`57.8 MiB`）拡大で MALL 追い出しにより 1-step レイテンシが微増する可能性がある。
   - **「48K のまま EN 枠を削って漢字を増やす配分」と「56K 案」の両方**を日本語 A/B で比較して採否を決める。
3. **Wave 8A（DPP reduction）のレーン集約バグ防止**
   - `row_shr:4 / row_shl:4` は XOR ではなくシフトであり、全レーンへ同じ総和を配る用途では値がズレる（`ds_swizzle` の方が XOR を直接書け、または末尾 `readlane(0)` で明示的にブロードキャストする）。
   - 実装時は必ず `SPILL == 0` 確認と `diff == 0`（または `mean_ΔKLD < 1e-6`）を通す。
4. **Stage 4（`strata-mix --serve`）の `temperature > 0` 時の MTP と `RESUME n`**
   - 実運用デフォルトが `temperature=0.6` のため、`temperature > 0` で MTP を単純に OFF にすると実用速度が大きく低下する（`136 → ~63 tok/s` 級）。Stage 4 では最初から **rejection sampling（`temperature > 0` 対応の投機デコード）** を組み込む前提とする。
   - `RESUME n`（マルチターン prefix 再利用）は GDN recurrent state / PLE conv history の不整合で出力が壊れないよう、完全一致 prefix のみ再利用し不一致時は安全にフル prefill へフォールバックする回帰テストを入れる。
5. **最新コミット `66045f2a`（`.ps1` の `STRATA_THINK_DEFAULT_BUDGET=768`）の Win11 動作確認**
   - `tools/LAUNCH-QWEN4-35B-PRESETS-WIN11.ps1` および `tools/RUN-PR11-THINK-PRESETS-WIN11.ps1` が全行書き換わっている（CRLF→LF 等の改行コード変更の可能性）。Windows PowerShell 5.1 での起動・文字化け有無を確認する。
   - 重いコード推論で思考が途中で切れる場合は、`max-quality-server` のみ `1536–2048` 程度（または環境変数上書き）を検討する。

## 2. Phase C 外部部品・手法候補（優先順位：`1 → 4 → 2 → 9`）

各項目は Phase C（Wave 8–11）の候補アームとして扱い、同条件 A/B の実測と既存ゲート（bit-exact / `ΔKLD` / `0-SSD`）で採否を判定する。著者申告の数値は前提にしない。

### 導入前の共通ガードレール（4点）
- **ライセンス境界**: 本リポジトリは `LGPL-3.0-or-later`。参照元のライセンスを確認し、`GPL-3.0-only` コードの直接流用を避ける（クリーンルーム実装または互換ライセンスのみ採用）。
- **動的 ubatch の VRAM/0-SSD 保護**: 空き VRAM 貸し出し時は必ず `STRATA_HIP_SAFE_CAP_MIB` と `swap_delta == 0` を厳守する。
- **MIX1 構造への適合**: W4A16 系カーネルは `mix-s` の MAD1 展開後の FP16/BF16 GEMM 層に適用できる範囲へ限定する。
- **`gfx1100 → gfx1101` 再スイープ**: 7900 XTX（96 CU / 96 MB IC）向けチューニング値はそのまま使わず、RX 7800 XT（60 CU / 64 MB IC）でタイル・warp・occupancy を再計測する。

### 候補一覧（12項目）
1. **freriadoc/Avalon** (`https://github.com/freriadoc/Avalon`) — *優先1*
   - 現行 `mix-s` の弱点である prefill（16K `1,788 t/s`）対策。移植候補: (a) 動的 ubatch（空き VRAM 貸し出し）、(b) Qwen4 形状向け FP16 prompt カーネル、(c) GDN linear-attention カーネル融合（起動回数 53→39）。expert prefetch / Hosted MoE / RAM arena は全エキスパート VRAM 常駐のため対象外。MTP 適応は `--spec auto` 実装済みのためコストモデル分のみ検討。
2. **nasone32/llama.cpp-RDNA3-7900xtx-opt** (`https://github.com/nasone32/llama.cpp-RDNA3-7900xtx-opt`) — *優先3*
   - RDNA3/3.5 向けカーネルチューニング集（FA / TOP_K wave32-native / MMQ / MMVQ / GDN / routed MoE）＋ RDNA Boost パッチ系列。同梱 MoE expert cache は prefill 低下のため対象外、カーネルチューニング側のみ参照。
3. **warpfront/hipfire** (`https://github.com/warpfront/hipfire`)
   - 失敗知識チェックリストとして参照（PR #28 の ROCm 7.2 誤コンパイル 3 件：`__restrict__`、大 LDS + `launch_bounds` でのブロック欠落、FP16 dequant の sc/zp を FP32 保持しないと argmax 反転）。現行 ROCm 10.2 での再現有無は未確認。
4. **vllm-project/vllm PR #40977** (`https://github.com/vllm-project/vllm/pull/40977`) — *優先2*
   - `M<=5` は HIP skinny GEMM / `M>5` は Triton fused dequant の Hybrid W4A16（gfx11/12 対応）。関連する JartX/vllm 側コミットの RDNA3 実測トリック 2 点（WMMA v4 タイル `64x32`、ROCm InstCombine による `v_dot2_f32_bf16` 畳み込み回避の union+ポインタキャスト）を参照。
5. **0xE2E/qwen4-engine** (`https://github.com/0xE2E/qwen4-engine`)
   - 全最適化 OFF と bit-identical な exact プロファイル設計のみ参照（copy drafting は既存 Auto-SAM / ngram と同系）。
6. **Dankpaws/DankAttn** (`https://github.com/Dankpaws/DankAttn`)
   - DFlash2 selector の Gumbel ノイズ結合は `T > 0` サンプリング向け、QSA block select 分散は 512K–1M 文脈向けのため参照扱い。
7. **satellitedown/qwengine** (`https://github.com/satellitedown/qwengine`)
   - DFlash2 / MTP / prompt-lookup の 3 ドラフタ統合コストモデルのみ参照（Blackwell / NVFP4 固有部は対象外）。
8. **ddk103/strata-ddkRDNA3** (`http://githot.net/projects/ddk103/strata-ddkRDNA3`)
   - 旧ベース（0.1.49.1 / Windows HIP / Flash-Next）のためスイッチの効く/効かない知見は現行 0.2.x / `mix` での再検証を前提に参照。
9. **apollosenvy/kernel-anvil** (`https://github.com/apollosenvy/kernel-anvil`) — *優先4*
   - `(量子化種, N, K)` 形状ごとの `nwarps` / `rows_per_block` 実機自動チューニング機構を「MIX1 GEMV の形状別 launch 設定自動探索」として移植検討（公称倍率 2.25x は基準値が低いため割り引く）。
10. **lxe/inference-optimization** (`https://github.com/lxe/inference-optimization`)
    - CC0-1.0。gfx11/12 系＋Strata 由来の 58 件を `docs/research/lxe-inference-optimization-extract-2026-12-10.md`（commit `4424503c`）に抽出済み。抽出分のみ使用。
11. **SILVERTHRONE32 RDNA3 INT4 WMMA レポート** (`https://sachinmahesh.com/rdna3-int4-report.pdf`)
    - `v_wmma_i32_16x16x16_iu4` 直接実行方式と decode 起動削減（847→236）のみ参照（量子化方式自体はモデル差し替えになるため対象外）。
12. **llamaperf.com RX 7900 XTX 実測レポート集** (`https://llamaperf.com/gpu/rx-7900-xtx/reports?sort=fastest-pp`)
    - `suffix-v3 drafting` を追加ドラフタ候補として記録（参考データ）。
