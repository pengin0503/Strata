# `agy` セッション外部コンテキスト追記ログ（Phase C〜）

- **開始日**: `2026-12-10`
- **用途**: PC 上の `agy`（Neon）が compact をまたいで保持したい最新の気づき・実測メモ・LoRA A/B 観察・ボトルネック仮説を自由に追記する外部メモリ。既存の `docs/MIX1_OPT_LOG.md` / `docs/AGY_LAST_HANDOFF.md` / `docs/RX7800XT_MEASURED_LEDGER.md` はそのまま保持し、ここは Phase C 以降の軽量ワーキングメモリとして使う。

---

## 2026-12-10 初期状態スナップショット
- **ブランチ**: `rx7800xt-opt`（PR #25 `feat/phase-c-stage4-hardware-free` CI グリーン・マージ待ち）
- **既知の即時修正**: `terminal/serve/server.py` の `import random` 欠落
- **最優先候補順**: Prefill 系 `1 (Avalon) → 4 (vLLM #40977 + JartX/vllm) → 2 (nasone32) → 9 (kernel-anvil)`（適用面は `MIX1 FWHT128+L=12` 復号後の FP16/BF16 GEMM `M > 5`、`gfx1100 → gfx1101` 60 CU / 64 MiB MALL 再スイープ必須）
- **追加検証テーマ**: `mix-s` 向け Runtime LoRA（Attention / GDN 射影 / Shared Expert / `lm_head`, `r=16–32`, FP16 残差）の品質・速度 A/B（`M9`）およびハードウェアカウンタ・ホスト/PLE・長文脈スケーリング計測（`M10`–`M12`）

<!-- agy: 以降の実測メモや仮説をここに時系列追記 -->
