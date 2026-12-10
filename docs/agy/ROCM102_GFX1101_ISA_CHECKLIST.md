# ROCm 10.2 (`Clang 24.0.0`) × `gfx1101`（RX 7800 XT）ISA・プロファイル監査チェックリスト

- **最終更新**: `2026-12-10`
- **対象**: `agy`（Neon）が Phase C（Track 1 / 3 / 4 / 5 / 8）のカーネル設計・実測チューニング時に参照する機械向け技術チェックリスト。

---

## 1. `gfx1101`（RDNA 3）ハードウェア定数（実測設計基準）

| 項目 | 値 | 設計上の意味 |
| --- | --- | --- |
| **CU / WGP** | `60 CU` / `30 WGP` | Grid 数は `60`（または `30`）の整数倍・高波数に揃える。`64 WG` は `1.07 WG/CU` の Tail Effect で 2 波目を踏む |
| **Wavefront** | `Wave32`（既定） | RDNA 3 WMMA は Wave32 前提。`__AMDGCN_WAVEFRONT_SIZE == 32` |
| **LDS** | `128 KiB / WGP`（`64 KiB / CU`） | 32 バンク（4 B 幅）。FP16 タイルは `BK + 8`（例：`32 + 8 = 40 halfs`）パディングでバンクコンフリクト回避 |
| **VGPR** | `384 KiB / WGP`（`192 KiB / CU`） | 高占有率維持のため、可能なら `<= 96 VGPR/lane`（最低でも `<= 128`）を目安にし、スクラッチスピル `0` を確認 |
| **L2 / MALL** | `L2 4 MiB` / `MALL 64 MiB` | MoE エキスパート・KV ブロックのワーキングセットが `64 MiB` MALL に乗るか常に意識する |
| **WMMA 命令** | `v_wmma_f32_16x16x16_f16` / `bf16` | アキュムレータは必ず `f32`（`ΔKLD <= 0.005` 維持） |

---

## 2. `llvm-objdump` 監査手順（ROCm 10.2 / Clang 24.0.0）

新規・改変カーネルをベンチに回す前に、必ずバイナリ / `.hsaco` を逆アセンブルして以下 5 点を機械的にチェックする：

```bash
/opt/rocm/llvm/bin/llvm-objdump -d --mcpu=gfx1101 <kernel.hsaco_or_binary> | less
```

1. **スクラッチスピル 0 確認**: `scratch_store_*` / `scratch_load_*` が出現していないか（出現＝レジスタスピルで大幅劣化）。
2. **VGPR / SGPR メタデータ確認**: `.vgpr_count`・`.sgpr_count`・`.lds_size` が想定占有率（最低 4+ waves/SIMD）を満たしているか。
3. **WMMA 発行密度**: `v_wmma_f32_16x16x16_f16` の間に不要な型変換・アドレス計算・`s_waitcnt` が挟まっていないか。
4. **LDS / Global ロード合体**: `ds_read_b128` / `global_load_b128` が生成されているか（細切れの `b16`/`b32` になっていないか）。
5. **バリア頻度**: 内側 K ループ内で `s_barrier` が過剰に増えていないか（ダブルバッファリングで隠蔽できるか）。

---

## 3. 実測プロファイル・自動チューニング手順

1. **Roofline 監査**: `python3 tools/audit_rdna3_roofline.py` で Compute-bound（Prefill WMMA）と Bandwidth-bound（Decode / MoE）の境界を確認。
2. **hipBLASLt 安全チューニング**: `bash tools/TUNE-HIPBLASLT-SAFE-LINUX.sh`（VRAM 安全天井内で形状別アルゴリズムを探索）。
3. **Verify Window / 投機プロファイル**: `python3 tools/rocm_verify_window_profiler.py` で MTP / Auto-SAM / DFlash2 の受理率とコスト比を計測。
4. **10 分連続・熱/電力ドリフト確認**: `bash tools/BENCH-SUSTAINED-10M-RX7800XT-LINUX.sh` + `python3 tools/rocm_power_thermal_cost.py`。
5. **HIP Graph A/B**: `bash tools/ROCM-HIPGRAPH-AB-LINUX.sh`（優位性が実測で確認できた場合のみ有効化）。
