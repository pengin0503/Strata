# RX 7800 XT (`gfx1101`) + Ryzen 7 9700X 第 3 段階 最適化調査・設計書

作成日: 2026-12-02  
対象ブランチ: `rx7800xt-opt`（ベース: Strata 0.2.23 / `strata-inkling` 0.1.70）  
対象環境: Ryzen 7 9700X (Zen 5 / AVX-512) / DDR5-5600 32GB / RX 7800 XT 16GB (`gfx1101`, 60 CU, 64MB Infinity Cache, 624 GB/s GDDR6)  
対象モデル: Abiray Unbound v3.1 GSQ-RCO IQ3_S + DFlash 2 + KV `fp8` (64K)

---

## 0. 第 2 段階完了時点のベースラインとプロファイル内訳

第 2 段階（commit `7e2744623`）までの累計成果:
- **Prefill (4096 tok)**: `1,391.9` → **`2,143.8 tok/s` (+54.0%)**
- **Plain Decode (4096 tok 後 `--bench`)**: `42.5` → **`50.8 tok/s` (+19.5%)**
- **Plain Decode (`inkling_probe` code / chat)**: `49.8 / 49.7` → **`57.8 / 58.4 tok/s` (+16.0% / +17.5%)**
- **DFlash 2 Decode (`inkling_probe` code / chat)**: `72.8 / 45.7` → **`75.9 / 51.7 tok/s`**
- **`--selfcheck --kv fp8`**: `PASS`

第 2 段階エンジンの `STRATA_HIP_PROF=2` 内訳（`prompt=4096`, `kv=fp8`）:
- **Prefill (`B=2048`, 後半チャンク `tot=920.1ms`)**:
  - `moe_w13`: **361.3ms (39.3%)**
  - `moe_w2_post`: **176.7ms (19.2%)** → **MoE 合計 538.0ms (58.5%)**
  - `attn`: 137.0ms (14.9%)
  - `qkvrg`: 102.9ms (11.2%)
  - `wo_post`: 60.4ms (6.6%)
  - `res_ctrl`: 58.0ms (6.3%)
- **Decode (`B=1`, pos 4096, `tot=21.8ms`)**:
  - `moe_w13`: **5.35ms (24.5%)**
  - `moe_w2_post`: **3.05ms (14.0%)** → **MoE 合計 8.40ms (38.5%)**
  - `qkvrg`: 3.35ms (15.4%)
  - `attn`: 2.85ms (13.1%)
  - `wo_post`: 2.40ms (11.0%)
  - `res_ctrl`: 2.10ms (9.6%)
  - `unemb`: 1.90ms (8.7%)

---

## 1. ターゲット A（最優先・効果最大）: Prefill MoE（IQ3_S）の LDS LUT ＆ 16 要素一括デコード

### 現状のボトルネック
Prefill 時間の **58.5%（538ms / 920ms）** を占める Grouped WMMA MoE カーネル群が、`CODE_GGUF_RAW`（IQ3_S）の重み展開時に汎用関数 `hip_gguf_decode_8_f16()` を 1 スレッドあたり 2 回呼んでいる。

該当箇所（`engine/src/inkling2/hip/ink_hip_codecs.hip.h`）:
- `k_moe_grouped_w13_wmma`（L4683-4684）
- `k_moe_grouped_w2_wmma`（L4939-4940）
- `k_moe_grouped_w13_wmma_128`（L6736-6737）
- `k_moe_grouped_w2_wmma_128`（対応する `CODE_GGUF_RAW` 展開部）

問題点:
1. 1 回の 16 要素展開（`col` と `col + 8`）ごとに、グローバルメモリの `kInkIq3SGrid`（512 × 4B = 2 KB）を **4 回ランダムロード**している。
2. `col` と `col + 8` は必ず同一の 32 要素サブブロック（`ib = (col & 255) >> 5`）に属するにもかかわらず、`d`（fp16）・`sc`（scale）・`qh`（high bits）を 2 回重複してバイト単位ロード＆計算している。

### 設計案
1. 各 WMMA カーネルの既存 LUT 用 LDS（`s_e4m3` / `s_sf4`）と `union` で `uint32_t iq3s[512]`（2,048 B）を共有（**追加 LDS ゼロ**）。
2. `desc.gu_code == CODE_GGUF_RAW && hdr->gu_type == 21u`（`w2` は `dn_type == 21u`）のとき、ブロック先頭で 256 スレッド並列に 2 命令で `s_lut.iq3s` へロード。
3. 16 要素一括デコード関数 `hip_iq3s_decode_16_f16_lds(wr, col, ext_sc, s_iq3s, out0, out1)` を新設し、`d` / `sc` / `qh` を 1 回だけ読んで 4 個の grid エントリを LDS から取得、FP16 ペア化して `sW` へ書き込む。

### 期待効果とリスク
- **期待効果**: Prefill MoE（538ms）の大幅短縮により、Prefill 4096 tok で **2,144 → 2,500〜2,800 tok/s** 帯を狙える。
- **精度・リスク**: 計算式は元の `hip_gguf_decode_8_f16` と等価であり、精度劣化リスクは極めて低い（`--selfcheck` で検証）。

---

## 2. ターゲット B（長コンテキスト 16K〜64K 対策）: Decode Split-KV の 8 分割化

### 現状のボトルネック
`engine/src/inkling2/hip/ink_hip_backend.hip.cpp`:
- L5260: `sc_splitkv_part_` が `KSPLITS = 4` 固定で確保されている。
- L6430 / L6443: `k3_flash_splitkv_part<FP8, 4>` / `k3_flash_splitkv_reduce<4>` が `dim3(c_.n_head, B, 4)` で起動されている。

問題点:
- RX 7800 XT は **60 CU** を持つが、`B=1, n_head=16, KSPLITS=4` では **64 ブロック** しか起動されない（60 CU に対して 1 ウェーブ＋4 ブロックの tail effect）。
- コンテキストが 16K〜64K に伸びると、Global Attention 8 層の `attn` 時間が支配的になる。

### 設計案
1. `sc_splitkv_part_` の確保サイズを `8` 分割分に拡張（`std::max(B, 4) * c_.n_head * 8 * 130 * 4`、増分はわずか約 133 KiB）。
2. `B == 1 && !is_swa`（Global Attention、かつコンテキストが長い場合）に `k3_flash_splitkv_part<FP8, 8>` / `k3_flash_splitkv_reduce<8>`（`16 × 8 = 128 blocks` = 60 CU × 2.13 wave）を使用。
3. 短い SWA（window 1024）や `B > 1` は現行の `KSPLITS = 4` を維持。

### 期待効果とリスク
- **期待効果**: 16K〜64K コンテキスト後半での Decode 速度低下を緩和。
- **精度・リスク**: `k3_flash_splitkv_part` / `reduce` はすでに `KSPLITS` テンプレート化されており、数値誤差もオンライン softmax の結合誤差のみ（KLD 実質ゼロ）。

---

## 3. ターゲット C（128K コンテキスト・VRAM 削減向け）: `trunk_q8` 後の BF16 重み解放

### 現状
- `ink_hip_backend.hip.cpp` L2198 で `q8_qkvrg` / `q8_wo`（約 435 MiB）を量子化生成した後も、元の BF16 `trunk_qkvrg_` / `trunk_bf16_[wo]`（約 820 MiB）が VRAM に残存している。
- 調査した全参照箇所（L6074, L6146, L7963, L8035, L9301, L9325）は **Prefill（`B > 16`）** と **`exact_rows_` 経路** のみ。

### 設計案
- Prefill（`B > 16`）でも `q8_qkvrg` / `q8_wo` をタイル展開して WMMA GEMM を行うカーネルを追加できれば、初期化時に BF16 重みを解放し **VRAM 約 -820 MiB** を純減できる。
- これにより、現行 IQ3_S のまま **128K コンテキスト（KV `fp8` = 2.0 GiB）＋ DFlash 2（0.55 GiB）の完全 VRAM 常駐** が現実的になる。

### 優先度とリスク
- Prefill 側 Q8 WMMA カーネルの新規作成と KLD 検証が必要なため、ターゲット A・B の後に実施するのが安全。

---

## 4. ターゲット D（参考・優先度低）: `unemb`（1.90ms / 8.7%）

- `engine/src/inkling2/hip/ink_hip_ops.hip.h` L3288 の `k_unembed_softcap` は語彙 200,058 × 2304 を読む完全メモリ帯域律速。
- 624 GB/s の RX 7800 XT で既に理論帯域の約 70〜80% に達しており、単体での改善余地は小さいため優先度は低い。

---

## 5. 次セッションでの推奨実装順

1. **ターゲット A（Prefill MoE IQ3_S LDS 16 要素一括デコード）** → 4096 / 16384 tok prefill A/B 計測 & `--selfcheck`
2. **ターゲット B（Global Attention Split-KV 8 分割）** → 16K / 32K / 64K での Decode A/B 計測 & `--selfcheck`
3. （128K が必要になった場合）**ターゲット C（BF16 Trunk 解放）** の検討
