# Qwen4-35B-A3B DFlash 2 移植ハンドオフ（次回すぐ着手用）

- 作成日: 2026-12-05
- ブランチ: `rx7800xt-opt`
- 現状: **ビルド・起動・グラフキャプチャ（25 ms）・256 トークン完走までは達成済み**。ただしドラフト受入率が `0 / 1275 (0.000)` のため、数値パリティの不一致箇所を特定・修正すれば稼働する段階。

---

## 1. すでにローカル配置・完了済みのファイル

- **HF 原本**: `K:\Qwen4-35B-A3B\dflash2-raw\` (`RadixArk/Qwen4-35B-A3B-Dflash2`: `config.json`, `model.safetensors` 790.3 MB)
- **Strata パック**: `K:\Qwen4-35B-A3B\dflash2-qwen4-q4.pack`（81 テンソル, 405.4 MB, `--q4_0` パック済み）
- **Qwen4 全語彙テーブル**: `K:\Qwen4-35B-A3B\draft_vocab_qwen4_full.bin`（`int32` 0..248319）
- **ベンチマークスクリプト**: `bench-results/run_wave24_dflash2.py`
- **完了済みのジオメトリ一般化**（Flash-Next 経路は 100% ビット互換維持）:
  - `engine/include/strata/kernels/dflash2.hpp`: `df2_attention(..., int nh = 32, int nkv = 8)`
  - `engine/src/kernels/cuda/dflash2.cu`: `attn_part_kernel`, `attn_part_wmma_gfx11_kernel`, `attn_merge_kernel` を `n_qgrp = nh >> 2`, `kvh = qgrp / (n_qgrp / nkv)` へ一般化（Qwen4: `NH=16, NKV=2, GQA=8`）
  - `engine/src/core/dflash2.cpp`: `shape_qwen4` (`16/2/2048`) を許可し、`N_` / `N_/32` へ一般化、`df2_attention` へ `NH_, NKV_` を渡すよう変更

---

## 2. 受入率 0/1275 の原因候補（次回ここから順に確認）

`K:\Qwen4-35B-A3B\dflash2-raw\config.json` の仕様と、Flash-Next 向け `dflash2.cu` / `verify.cpp` の差異:

1. **Tap 抽出（最優先確認）**:
   - Qwen4-35B-A3B は 4-stream Hyper-Connection (`R[4][2048]`) を持つ。`config.json` の `target_layer_ids: [19, 23, 27, 31, 35]` に対し、`verify.cpp` / `prefill.cpp` の `window_taps` がどのテンソル（stream 0 か、mixed hidden state か、出力前か後か）を tap しているか確認する。
   - `STRATA_DF2_TAP_DUMP=FILE`（`generate.cpp:243` に既存）で tap 値をダンプし、PyTorch / SGLang 側の hidden states と比較できる。
2. **RMSNorm 規約**:
   - `RadixArk/Qwen4-35B-A3B-Dflash2` は `"use_gemma_norm": false`（標準 `w * x`）。`dflash2.cu` 内の `rms_norm` / `conv_rms_quant_kernel` が `(1 + w) * x`（Gemma 規約）になっていないか確認する。
3. **RoPE 規約**:
   - `config.json` は `"rope_theta": 10000000`, `"partial_rotary_factor": 1.0`, `"rope_is_neox_style": true`。`dflash2.cu` の `df2_rope_table_inv` / `df2_rope_apply` が全 128 次元 NeoX スタイルで一致しているか確認する。
4. **出力ヘッド / Selector**:
   - `dflash2_pack.py` は `incoai/Qwen3.8-Flash-Next-DFlash2` 前提で書かれているため、`RadixArk/Qwen4-35B-A3B-Dflash2` の `model.safetensors` のテンソル名・転置・selector codebook 形式と `dflash2_pack.py` の期待が一致しているか確認する。

---

## 3. 再現コマンド

```powershell
Set-Location K:\Strata
python K:\Strata\bench-results\run_wave24_dflash2.py
```

成功基準: `speculation ... drafts accepted` が 0 ではなく有意な受入率（目安 40–70%+）になり、`decode_tps` が MTP 基準（`ja` 117.60 / `code` 142.99 tok/s）を上回ること。
