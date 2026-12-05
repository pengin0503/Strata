# Wave 15: RX 7800 XT WDDM VRAM 排他制御 & GDN/QSA ビット完全一致融合仕様

作成日: 2026-12-05  
対象ベースブランチ: `pengin0503/Strata` (`rx7800xt-opt`, `207c10965`)

## 1. Desktop App WDDM VRAM 排他制御スーパーバイザ（既定 OFF）

`app/host/server/wddm-vram-supervisor.mjs`（単体テスト `tests/wddm_vram_supervisor_test.mjs` 全 4 項目 PASS）を実装:
- `STRATA_WDDM_VRAM_SUPERVISOR=1`（既定 OFF）で有効化。OFF 時は外部プロセス・Job Object・VRAM 待機を一切生成しない。
- **Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`)**: ホスト異常終了時に子 GPU エンジン・サイドカーを OS カーネルレベルで即回収。
- **2 サンプル連続 WDDM 静粛ゲート**: RX 7800 XT（WDDM 予算 15,408 MiB）の `DedicatedUsage <= 512 MiB` かつ `SharedUsage <= 128 MiB` を連続 2 回確認するまで次モデル起動をブロック（タイムアウト時は `WDDM_VRAM_NOT_QUIESCENT` でフェイルクローズ）。
- **Qwen4 専用 PLaMo 3 自動停止**: Gemma 4 や非 Qwen4 モデルへ切替える際、VRAM 静粛待機の前に必ず PLaMo 3 サイドカーを停止（HTTP → Job Object → PID ファイル `taskkill` の 3 段フォールバック）。

## 2. RX 7800 XT (`gfx1101`) GDN/QSA 厳密融合スイッチ一覧（すべて既定 OFF・$\Delta\text{KLD}=0$）

| フラグ | 対象ファイル | 効果・不変条件 |
|---|---|---|
| `STRATA_GDN_CHUNK=1\|2` | `gdn_chunk.cu`, `prefill/kernels.cu` | HIP 制限を解除し `SP=128` + XOR バンクスウィズル `j ^ (r & 31)` で LDS 65,536 B（RDNA 3 64 KiB 上限ちょうど・バンク競合 0） |
| `STRATA_GDN_PAIR_GROUPED=1` | `prefill/kernels.cu` | 同一 Key ヘッド `qh` を共有する 2 Value ヘッドをペアリングし `q`/`k` ロード共有（`11,392 B` LDS・ビット完全一致） |
| `STRATA_QSA_IDX_PAIR=1` | `native_bf16.cu`, `verify.cpp` | `indexer.k_proj` + `indexer.q_proj` BF16 MMVF を単一カーネル起動に融合（ビット完全一致） |
| `STRATA_QSA_GATE_Q8=1` | `native_mmvq.cu`, `verify.cpp` | `native_qsa_gate_apply` + `native_quantize_q8_1` を融合し `attn32_` HBM 往復を削減（ビット完全一致） |
| `STRATA_RDNA_PAIR=1` | `rdna_mmvq.cu`, `native_mmvq.cu`, `verify.cpp` | 同型量子化ペア（`Q6_K`/`Q4_K`/`Q5_K`/`IQ4_XS`/`IQ3_S`）の `wqkv + wg` / `wk + wv` 融合（ビット完全一致） |
| `STRATA_QSA_KV_PAIR=1` / `STRATA_RDNA_MIX=1` | `rdna_mmvq.cu`, `native_mmvq.cu`, `verify.cpp` | QSA `wk + wv` の異種量子化ペアを含む単一起動融合（`n_out1 % 8 == 0` 条件・ビット完全一致） |

※ Windows 11 + ROCm 10.2 (`gfx1101`) での実機ビルド・実機ベンチは未実施（ユーザー側 PC にて実施予定）。
