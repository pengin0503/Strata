# `agy` セッション外部コンテキスト追記ログ（Phase C〜）

- **開始日**: `2026-12-10`
- **用途**: PC 上の `agy`（Neon）が compact をまたいで保持したい最新の気づき・実測メモ・LoRA A/B 観察・ボトルネック仮説を自由に追記する外部メモリ。既存の `docs/MIX1_OPT_LOG.md` / `docs/AGY_LAST_HANDOFF.md` / `docs/RX7800XT_MEASURED_LEDGER.md` はそのまま保持し、ここは Phase C 以降の軽量ワーキングメモリとして使う。

---

## 2026-12-10 初期状態スナップショット
- **ブランチ**: `rx7800xt-opt`（PR #25 `feat/phase-c-stage4-hardware-free` CI グリーン・マージ待ち）
- **既知の即時修正**: `terminal/serve/server.py` の `import random` 欠落
- **最優先候補順**: Prefill 系 `1 (Avalon) → 4 (vLLM #40977 + JartX/vllm) → 2 (nasone32) → 9 (kernel-anvil)`（適用面は `MIX1 FWHT128+L=12` 復号後の FP16/BF16 GEMM `M > 5`、`gfx1100 → gfx1101` 60 CU / 64 MiB MALL 再スイープ必須）
- **LoRA 運用前提（2026-12-10 ユーザー確認）**: 既存の日本語改善 LoRA を導入済みで、現時点で新規 LoRA を作る予定はなし。`M9` はベース `mix-s` vs 既存日本語改善 LoRA 適用時の品質・速度・VRAM A/B 実測に集中する。
- **計測領域（`M1`–`M16`）と負荷分離**: `METRICS_AND_PROBES_REGISTRY.json` v1.2.0 で Tier 0（常時ON・誤差 <0.1%）／Tier 1（`rocprofv3`/`perf`/`hip-trace` 診断単発・A/B速度ラン分離）／Tier 2（品質別枠）＋集約 JSON（1ラン ≤400 tokens）による `agy` トークン節約ポリシーを定義済み。

<!-- agy: 以降の実測メモや仮説をここに時系列追記 -->
