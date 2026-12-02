# 先行実装メモ — 自力実装の前に必ず確認する2リポジトリ

Gemini の指摘を受けて 2026-12-02 に Muse が実物を確認した記録。Phase 2 以降の実装（INT8 KV、arch デフォルト表、カーネル融合・起動削減）に着手する前に、まずこちらを精査すること。手間を大きく損するレベルの近さがある。

## 1. nicejunjie/Strata-rdna3 — https://github.com/nicejunjie/Strata-rdna3

- Strata の RDNA3 改変版（MIT ライセンス、コード再利用は出典明記で可）。対象は 9950X3D + RX 7900 XTX（gfx1100）×1〜2、Linux 中心。2026-12-02 時点でも更新継続中
- ベースは旧世代の Strata（`apps/` レイアウト、エンジン 0.1.4x 世代）なので、コードはそのままでは入らない。**移植元・参考実装**として使う
- うちに効く中身:
  - **gfx1100 デフォルトスイッチ表**: エンジンが起動時に gfx1100 用の実測スイッチ（1 GPU で36個）をデフォルト適用する仕組み（`STRATA_GFX1100_DEFAULTS=0` で無効化可）。Phase 1 Step 2（arch_default_env の gfx1101 行）の**直接の参考実装**。詳細は向こうの `docs/RDNA3_SETTINGS.md`
  - **KV int8 カーネル**: `include/strata/kernels/kv_q8.hpp` / `kv_q4.hpp` / `kv_stream.hpp` と、パリティテスト一式（`src/kernels/kv_*_parity.cpp`）。本番設定で `--kv int8` を使用。Gemini レポートの Group-64 INT8 KV 案を自力で書く前に必ず読むこと（なお向こうの本番モデルは Qwen3.8-Flash-Next で、Inkling での検証は別途必要）
  - **hipBLASLt テーブル**: `tools/hip/gfx1100-hipblaslt-100500.txt` ほか複数バージョン。gfx1101 用ではないが、Phase 1 Step 1 の書式・調整フローの実物見本になる
  - `rdna3/configs/` に IQ3 の 1GPU/2GPU 設定、`rdna3/run.py` / `bench.py` がある
- 注意: デュアル GPU のテンソル並列と Linux 固有の仕組み（KFD キューの sysfs 制御など）が中心で、pen の単一 7800 XT / 16 GB / Windows にはそのまま合わない部分が多い

## 2. SaloQT/rdna4-amd-infer — https://github.com/SaloQT/rdna4-amd-infer

- RX 9070 XT（RDNA4 / gfx1201）向けの独立エンジン（hanw/amd.c 系譜 + 独自カーネル315個）。Inkling 2 のカーネル融合・起動削減の研究記録が厚い（`docs/research/` の 40 ラウンド分の研究バンク、`engine/kernels/ie_inkling_*.inc`）
- **ライセンス表記なし** — コードのコピーは不可。手法・設計の参考として読むだけに留めること
- RDNA4 前提（WMMA の仕様が RDNA3 と違う）かつ別エンジンなので、移植ではなく「起動回数をどこまで削れるか」「融合の切り口」の上限感覚を掴むための資料。Persistent Megakernel を検討する際の比較対象（向こうでも 753 launches/step 程度が現状とされる）
