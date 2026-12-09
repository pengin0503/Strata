# XeStrata MIX1 vs Strata: RX 7800 XT (`gfx1101`) 技術検証と `mix-s` / `mix-m` 採否決定

## 1. 事実確認（プロジェクト実在性と技術根拠）

- **プロジェクト実在性**: **本物**。`MistVVK/XeStrata`（[GitHub](https://github.com/MistVVK/XeStrata) / [Releases](https://github.com/MistVVK/XeStrata/releases) / [技術詳細](https://github.com/MistVVK/XeStrata/blob/main/docs/DETAILS.ja.md)）は、upstream Strata（MIT）および `ggml`/`llama.cpp`（MIT）をベースに派生した **GNU LGPL v3** フォークであり、[GIGAZINE（2026-11-18）](https://gigazine.net/news/20261118-xestrata/) でも取り上げられている。
- **MIX1 の技術構成**: `FWHT128 + L=12` トレリス量子化、`Full-Hessian GPTQ`、`LLM-jp v4 + midtraining-v2` 較正を組み合わせ、2-bit〜3-bit 帯の KL ダイバージェンスを大きく抑える方式。
- **比較条件の注意点**: ベンチマーク図の横軸「モデル本体サイズ (GiB)」は **共有 PLE（Per-Layer Embeddings）を除いた本体サイズ**（6,483 評価位置・全 18 モデル同一 BF16 PLE 条件）。実運用 VRAM 計算では、本体サイズに加えて KV キャッシュ・MTP・GPU LoRA・ランタイム作業領域を必ず上乗せする必要がある。

## 2. RX 7800 XT での採否決定：`mix-s` を採用（`mix-m` は不採用）

| 候補 | 本体サイズ（共有 PLE 除く） | 全体 KL ↓ | 日本語 `ja_multi` KL ↓ | Ubuntu Headless (`15.50 GiB`) 余白 | Win11 WDDM (`14.50 GiB`) 余白 | RX 7800 XT 判定 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`mix-s`** | **12.44 GiB** | **0.199** | **0.186** | **+3.06 GiB** | **+2.06 GiB** | **採用（推奨）** |
| `mix-m` | 15.23 GiB | 0.143 | 0.101 | +0.27 GiB | -0.73 GiB（溢れ） | 不採用（VRAM 圧迫・RAM 流出） |
| `gsq-iq3_s` (参考) | 15.47 GiB | 0.202 | 0.197 | +0.03 GiB | -0.97 GiB（溢れ） | `mix-s` が 3.03 GiB 軽量かつ低 KL |

### 採用理由

1. **VRAM 余白と 0-SSD / 0-RAM-Spill の両立**: `mix-m` (`15.23 GiB`) は Ubuntu Headless (`15,872 MiB = 15.50 GiB`) でも残余が `0.27 GiB`（約 `276 MiB`）しかなく、KV キャッシュや MTP を載せた瞬間に DDR5 RAM へ溢れてデコード速度が急落する。Windows 11 WDDM (`14,848 MiB = 14.50 GiB`) では起動時点で VRAM を超過する。
2. **`mix-s` が `gsq-iq3_s` をパレート支配**: `mix-s` (`12.44 GiB`) は `gsq-iq3_s` (`15.47 GiB`) より **`3.03 GiB` 小さい**にもかかわらず、全体 KL (`0.199` vs `0.202`)・日本語 KL (`0.186` vs `0.197`) の両方で上回る。Ubuntu Headless で **`3.06 GiB`**、Win11 でも **`2.06 GiB`** の余白を確保でき、長文コンテキスト（`96K–256K`）と MTP を VRAM 内で安定稼働させやすい。

## 3. Strata 導入時の 2 つの制約（ライセンスと `gfx1101` 実測速度）

1. **ライセンス境界（LGPL v3 vs MIT）**: `MistVVK/XeStrata` は **GNU LGPL v3** であり、upstream Strata（MIT）へソースコードをそのままコピー・移植してはならない。
   - **短期運用**: XeStrata の公式バイナリを別プロセス/別ディレクトリで独立評価し、`mix-s` の実効 `tok/s` を計測する。
   - **Strata 本体統合**: 必要であれば論文・公開仕様に基づくクリーンルーム MIT 実装（`FWHT128 + L=12` トレリス復号カーネル）として別 PR で設計する。
2. **`gfx1101` でのトレリス復号 ALU コスト**: トレリス量子化はメモリ帯域（624 GB/s）を節約する一方で、FWHT + トレリス復号の ALU 演算量が増える。RX 7800 XT 上で既存の Win11 ベースライン（`126.42 tok/s`）や Ubuntu ROCm 10.2 目標に対して **品質/速度トレードオフを A/B 実測**してから主力採用を確定する。
