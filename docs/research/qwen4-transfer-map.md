# Inkling → Qwen4-35B-A3B 最適化棚卸し・転用判定マップ

作成: 2026-12-04  
対象環境: Windows 11 / Ryzen 7 9700X / 32 GB DDR5 (31.19 GB) / AMD Radeon RX 7800 XT (`gfx1101`, 16 GB VRAM)  
対象モデル: Qwen4-35B-A3B (`q4_lite`: 40層 = GDN×30 + QSA×10 / hidden 2048 / 256 experts top-8 + shared / 語彙 248,320 / n-gram 10M @ layer 2 / ネイティブ MTP 1層 / Vision 無効)

## 転用判定一覧

| 項目 | Inkling (`rx7800xt-opt`) での実測効果 | 判定 | Qwen4 での適用先・理由 |
| :--- | :--- | :---: | :--- |
| **Two-tier KV Stage 1** (`STRATA_INK_KVQ=1`, pinned host exact tier + prefill layer streaming) | **実測済** (`kvq-ab-results.md`, `kvq-followup-results.md`): 32K で Global KV 515→128 MiB (`prefill -0.8%`, `decode -0.6%`)。128K で `prefill +56.8%` (782.7→1227.4 ppts) / `decode -49.8%` (21.1→10.6 tps)。153K で `prefill +77.0%` (621.6→1100.5 ppts) / `decode -36.8%` (15.5→9.8 tps)。 | **adapt** | 32K では VRAM 節約＋速度ほぼ無傷だが、長文脈 decode は全量 hydration でトレードオフ。Qwen4 は QSA 10層＋GDN 30層で KV 構造が異なるため、VRAM 逼迫時の長文脈 prefill 向け手法として必要に応じ適合検討。 |
| **Two-tier KV Stage 2 / 3 / 4** (K2V1 圧縮 tier + two-tier decode + async LRU prefetch) | **実測済** (`kvq-followup-results.md`): 32K で chunk fit ~221s、decode **2.6 tps** (Stage 2) / **2.4 tps** (Stage 3, 96/192 plans abandoned) vs 53.3 tps baseline。 | **dead** | 性能が実用域から 1 桁以上乖離しており、Qwen4 への転用価値なし。 |
| **RDNA3 Fast Path** (`STRATA_INK_RDNA3=1`: Q8_G32 dense trunk + BF16 解放 + wave32 splitkv) | **実測済** (`kvq-ab-results.md`): 32K `--kv fp8` で `prefill 1235.4→1971.8 ppts (+59.6%)`, `decode 42.9→53.3 tps (+24.2%)`。 | **adapt** | SWA fused prefill 自体は Qwen4 (GDN+QSA) には非該当だが、**Q8_G32 dense trunk 量子化＋BF16 解放**と **gfx1101 wave32 向けチューニング**は 16 GB VRAM / 32 GB RAM 制約下で最優先の適用候補。 |
| **Fast 16-elem WMMA w2 prefill decode** (`b76a54224`, `4bb0f5a18`) | **実測済** (commit `b76a54224`): 4K prefill **2237.1 tok/s (+60.7% vs upstream)** (IQ4_NL / Q2_0 16-elem 展開)。 | **adapt** | Qwen4 エンジン側で HIP/gfx1101 の WMMA prefill 経路を使う場合、16-elem 展開によるレジスタ/LDS 効率化手法は IQ3_S / Q4_K_M 向けに適合可能。 |
| **Program A2** (`STRATA_INK_KSPLITS16`, `STRATA_INK_FDOT2`) | **未計測** (VM 実装のみ、PC A/B 未実施)。 | **adapt** (要実測) | 実測が無いため推測で transfer にしない。gfx1101 の FP8/split-K 調整自体は形状非依存の側面があるため、Qwen4 ベースライン確立後に必要なら個別検証。 |
| **Program A3** (`STRATA_INK_TYPE_FAST2`: IQ1_S / IQ2_XS w13 + type-42 w2) | **未計測** (VM 実装のみ)。 | **dead** | Inkling 固有の量子化パック（IQ1_S/IQ2_XS/type-42）向けであり、Qwen4 (UD-IQ3_S / UD-Q4_K_M) には非該当。 |
| **MayaInk M-A / M-B** (`STRATA_INK_MA_LOADBATCH`, `STRATA_INK_MB_PRELOAD`) | **未計測** (VM code prep のみ、PC ビルド・ベンチ未実施)。 | **adapt** (要実測) | 実測が無いため transfer にしない。GEMV / unembed preload のアイデア自体は一般的だが、まず Qwen4 ベースラインを確立してから検討。 |
| **DFlash2 系投機デコード** | Inkling 向け実装。 | **dead** | Qwen4 はネイティブ MTP 1層（`llama.cpp` 実測でコード +13%、受理率 90.15%）を持つため、DFlash2 系は不要。 |
| **Tiled ViT full attention** (`65f0fdd1c`, PR #7112) | **実測済**: 1024px 2.64s / 2048px 9.73s on RX 7800 XT。 | **dead** (初期対象外) | 本移植では Vision を明示的に無効化しテキストのみを対象とするため対象外。 |

## Step 1 以降へのインプット（優先方針）
1. **最優先**: PR #7774 の `q4_lite` を `gfx1101` (HIP) でクリーンにビルド・動作させ、Inkling 既存経路の bit 一致を維持する。
2. **メモリ配置**: 本環境は RAM 31.19 GB（`llama.cpp` で 29.6–30.4 GB と逼迫）・VRAM 16 GB が主制約。PLE テーブルは `--ple-gguf` で mmap / 外部参照し、MTP (`blk.40`) は trunk から除外して 32K 文脈から立ち上げる。
3. **後続最適化**: KLD ゲート合格・ベースライン計測後、実測効果の高い **gfx1101 wave32 / Q8 dense trunk / WMMA prefill** の知見を優先して適合検討する。
