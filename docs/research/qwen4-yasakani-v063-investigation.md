# YASAKANI v0.6.3 調査メモ（2026-12-05、Muse が repo を直接読解）

対象: github.com/yasakani-dev/yasakani @ v0.6.3（Apache-2.0、完全公開）。
Neon 第2ラウンドの調査範囲には YASAKANI は含まれていない（重複なし）。

## Prefill 約3倍の中身
- v0.6.3 の Qwen4 差分は `src/qwen4/` の16ファイル、+6,697/−1,432 行。「5ラウンドの CUDA 最適化」。
- 核心は **活性化側の動的 Q8 量子化 + INT8 Tensor Core GEMM**: `k_quant_q8_prefill` で入力を Q8 化し、
  `launch_q4_linear_tc_m8_q8_sk2`（TC / m8 タイル / Q8 活性 / sk2）で低ビット重みと直接乗算。
  重みを BF16 に dequant してから GEMM する従来路を回避している（フォーク Wave 9 の fused-dequant と表裏の発想）。
- 併用: HC 専用 prefill パス（`launch_q4_hc_pre_prefill`）、PDL（Programmatic Dependent Launch、カーネル間
  オーバーラップ。HIP に直接相当なし、Graph capture が近い）、prefill プロファイラ新設。
- 移植性: 概念は gfx1101 の INT8 WMMA で再現可能なクラス。コードは CUDA 前提（mma.sync / cp.async /
  PDL、Blackwell sm_120a の mxf4nvf4 パスは gfx1101 に相当物なし）。

## PLE の扱い（pen の全常駐方針との関係）
- `--ple-mode`: 1=FP8 pinned（ホスト RAM ピン留め）、2=Q4 pinned（約10 GB）、3=mmap（ピン確保失敗時の
  フォールバック、v0.6.3 の「16GB PC 修正」はこれ）、4=VRAM。
- つまり YASAKANI の本線も「PLE は約4ビットで RAM 常駐」。フォークの PLE 再量子化計画（2.3 bpw で
  約5.8 GB）の方向性が裏付けられた。SSD 直読みは彼らも本線にしていない。

## DFlash2
- `q4_dflash2.cu` が +1,717 行の大改修。Decode 最大値（5090 で 1,209 tok/s）の主役。
- Neon の Wave 11 計画と同一アルゴリズム・同一モデル形状の**公開参照実装**が手に入った。
  Wave 11 の設計時に読ませると設計リスクが下がる。

## YASAKANI 自体の gfx1101 移植コスト
- Qwen4 部分だけで約 27,700 行（カーネル+エンジン+ヘッダ）。ホスト側は C ABI
  （`include/yskn_qwen4_abi.h`）で綺麗に分離されているが、カーネル群は CUDA べったり。
- 丸ごと移植は数 Wave 級の別プログラム。フォーク側に同等部品（MTP、WMMA GEMM、GDN chunked、
  PLE 計画、DFlash2 計画）が揃っているため、現実解は「発想＋参照実装の輸入」。

## 数字の再確認（投稿値、RTX 5090 実測）
- Decode: 先読み有効、12GB 版 平均833/最大1,209、16GB 版 平均780/最大1,045 tok/s。
- Prefill: 最大 12,285 tok/s（16K で約4.1秒→1.4秒）。
- 帯域比例（5090 ≒3,352 GB/s vs 7800 XT 624 GB/s）では、フォーク実測と同水準帯。
