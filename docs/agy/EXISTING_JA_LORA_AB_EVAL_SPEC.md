# 既存日本語改善 LoRA A/B 評価仕様書（`M9` / Tier 2 品質別枠）

- **最終更新**: `2026-12-10`
- **運用前提（2026-12-10 ユーザー確認）**: 既存の日本語改善 LoRA が導入済みで、現時点で新規 LoRA を学習・作成する予定はない。`M9` は **ベース `Qwen4-35B-A3B-mix-s`（Arm A）vs ベース + 既存日本語改善 LoRA（Arm B）** の効果とコストを定量比較することに集中する。
- **負荷区分**: **Tier 2（別枠の品質評価ラン）**。速度ベンチマーク（Tier 0）へは一切干渉しない（誤差 `0%`）。

## 1. 同条件 A/B 比較の固定条件

- **モデル**: `Qwen4-35B-A3B-mix-s.mix` + `Q5_1` PLE + `1207` MTP + `k8v4`
- **固定変数**: 同一プロンプト・同一シード（greedy `T=0` を主系、必要時 `T=0.6` を副系）・同一 `ctx_len`・同一 OS プロファイル
- **記録対象**:
  - **コスト側（Tier 0 同等境界計測）**: `lora_vram_overhead_mib`, `lora_decode_overhead_pct`（Code / JA）, `lora_prefill_overhead_pct`（16K）, `pswpin/pswpout/pgmajfault == 0`
  - **品質側（Tier 2）**: `lora_delta_kld_vs_base`（ベースに対する分布変化量の可視化。LoRA は意図的に分布を動かすためハードリジェクトではなく「変化量と品質改善の対比」として記録）, `lora_ja_fluency_score`, `lora_instruction_follow_score`, `think_loop_incidents`, `tool_call_parse_accuracy`

## 2. 日本語・実用 6 軸プロンプトセット（計 12 問の軽量固定セット）

| 軸 | 問数 | 何を測るか（既存日本語改善 LoRA の効き目と副作用） |
| --- | --- | --- |
| 1. 自然な日本語・敬語・語彙選択 | 2 | 翻訳調・不自然な助詞・不自然な漢字混じりの減少 |
| 2. 長文文脈維持（要約・照合） | 2 | 指示の取りこぼし・主語ズレがないか |
| 3. 技術解説（日本語＋英語専門用語） | 2 | 専門用語の正確さと日本語説明の明瞭さの両立 |
| 4. コーディング・デバッグ（日本語指示） | 2 | **副作用チェック**: 日本語 LoRA でコード品質や識別子精度が落ちていないか |
| 5. 構造化出力 / Tool Call JSON | 2 | **副作用チェック**: JSON スキーマ遵守・厳密フォーマットが崩れていないか |
| 6. `<think>` 思考ループ耐性 | 2 | 思考トークン暴走・同語反復（`think_loop_incidents`）が増減したか |

## 3. `agy` 向け集約 JSON 出力フォーマット（`<= 250 tokens`）

```json
{
  "run_id": "2026-12-10_M9_existing_ja_lora_ab",
  "arm_a": "mix-s-base",
  "arm_b": "mix-s-plus-existing-ja-lora",
  "lora_vram_overhead_mib": 0.0,
  "lora_decode_ja_delta_pct": 0.0,
  "lora_decode_code_delta_pct": 0.0,
  "lora_prefill_16k_delta_pct": 0.0,
  "lora_delta_kld_vs_base": 0.0,
  "ja_6axis_scores": {
    "fluency": "B>A",
    "context": "A=B",
    "tech_ja": "B>A",
    "code_side_effect": "A=B",
    "json_tool_call": "A=B",
    "think_loop_incidents": { "arm_a": 0, "arm_b": 0 }
  },
  "verdict": "KEEP_ENABLED"
}
```
