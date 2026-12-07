# RX 7800 XT Round 4: 5大実測ギャップ解消 & Qwen4-35B-A3B 深掘り最適化仕様

> **対象**: `pengin0503/Strata` (`rx7800xt-opt`) / AMD Radeon RX 7800 XT 16GB (`gfx1101`, PPT 212W, ~1050mV) + Ryzen 7 9700X / Windows 11  
> **確定計測前提**: 監視ツール = **HWiNFO64**（Shared Memory `Global\HWiNFO_SENS_SM2` 優先 / CSV フォールバック）、電気代単価 = **31円/kWh**

---

## 1. 実測時に追加取得する 5 大メトリクスとハーネス一覧

| # | 計測対象 | 新設ファイル (`tools/`) | 取得する主要指標 |
|---|---|---|---|
| **1** | **持続性能（Burst vs 10分連続）** | `win11_hwinfo_telemetry.py`<br>`BENCH-SUSTAINED-10M-RX7800XT-WIN11.ps1` | 256tok バースト p50 vs 600秒連続生成 `tok/s` 乖離率、30秒バケット別 `SCLK/MCLK/Hotspot/TBP(W)/mV` |
| **2** | **セッション単位（20ターン会話）** | `bench_multiturn_20t.py`<br>`datasets/multiturn_20t_ja_code.jsonl`<br>`BENCH-MULTITURN-20T-WIN11.ps1` | 前ターン KV/GDN 再利用率、ターン毎増分 prefill (ms)、`<think>` 剥離リワインド種別 (`live/reply_replaced/rewind_keep/full_park`)、20T 総時間 |
| **3** | **タスク品質の物差し（KLDの先）** | `task_quality_harness.py`<br>`datasets/strata_task_bench_v1.json` | 固定18問（JA 6 + 実行可能Python 6 + 推論 6）、Hard/Soft 漢字漏れ・中国語語彙検出（LPFchan LoRA 発動判定）、思考/回答トークン・時間・`GOLD/SILVER/REJECT` |
| **4** | **Cold / Warm TTFT 実測** | `ttft_harness_rx7800xt.py` | `cold_proc` vs `warm_uncached` (empty/4K/16K/64K/192K, nonce付 `cached_tokens==0` 強制) vs `warm_hit`、5タイムスタンプ分解、二峰性ストール自動警告 |
| **5** | **電力実測 (W) → 1M tok コスト** | `win11_hwinfo_telemetry.py` | HWiNFO64 SM2/CSV 台形則積分 → `J/tok`, `kWh/1M tok`, **円/1M tok (@ 31円/kWh)**（GPU単体 & システムAC全体）、Gemini 4 Neon API 実質コスト比較軸 |

### 1.1 重要な実コード上の注意点
- **`--adapt-async 1` の Win11 挙動**: `engine/include/strata/core/win_hip_risky.hpp` により Windows HIP ではデフォルト拒否される（Event 4101 TDR 防止）。本線 Multi-turn は `--turn-token 248045 --conversation-cache-rewind-keep 4096 --prompt-cache-tail --short-read 128` を軸にする。
- **TTFT SSE 遅延**: `terminal/serve/server.py` の `Handler` に `disable_nagle_algorithm = True` が未設定のため、`role` チャンク＋初回実トークンの 2 連続フラッシュで Windows Loopback Nagle+Delayed ACK 遅延が乗り得る。

---

## 2. Qwen4-35B-A3B 深掘り最適化調査（Round 4 結論）

### 2.1 Step 17 → PR #20 の `+1.6〜2.7 ms/round` 膨張原因（特定完了）
- **原因コミット・箇所**: `e3d069771` にて `engine/src/kernels/cuda/iq_kernels.cu` の `native_gu_fused_kernel<TG>` (`L6972–7078`) と `native_down_lds_kernel<TD>` (`L6692–6784`) へ、`STRATA_QWEN4_SUBWARP` と `STRATA_EXP8_DYN_LDS_NT` が**テンプレート引数ではなくランタイム引数**として直挿しされた。
- **メカニズム**: デフォルト OFF でも AMDGPU LLVM が `row_dot2_64_sub16` や `row_dot_16_sub8` の展開ループを保持し、カーネル全体の VGPR 膨張・Occupancy 低下が発生。
- **未計上 `~1.71 ms/round` ロスの正体**: `engine/src/core/verify.cpp:4444–4451` の `cudaStreamSynchronize(cs_)` が `ms_wait` の外側にあるため、Layer 39 `post` + Output HC + `lm_head`（`STRATA_Q6_PACKED=1` 横取り被害中）+ 1-block `sample_tokens`（`verify_kernels.cu:1319-1350` が `gfx11` を除外）が計上外になっていた。
- **回復見込み**: テンプレート分離 + `gfx11` multi-block argmax 解禁 + `Q6/Q8_PACKED=0` 解除で **`ja 126.4 → 141–148 tok/s` / `code 161.0 → 180–190+ tok/s`**。

### 2.2 `p16k` 64-tok デコード二峰性ストール（141–148 ↔ 41–64 tok/s）の根本原因
- **主因**: 16K プリフィル直後の遷移区間（`Prefill` 補助バッファ・hipBLASLt ワークスペース残存 → `lent` 再充填 → `Verifier::init()` → 初回 `capture(1/3)`）で、ベンチスクリプトの `--vram-reserve-mib 512` が `kWddmAutoReserveMib=2560` をバイパスした結果、Windows WDDM Local VRAM バジェットを微超過し、**メイン重み／KV 一部が Shared System Memory（PCIe 経由）へサイレント退避**していた（`mtp` は 3.455ms で不変なのに `wait for rings` だけ 3.15×〜5.4× に膨張する事実と完全一致）。
- **修正方針**: `--vram-reserve-mib 512` 廃止（1536+ 確保）、WDDM 二重控除修正、`Verifier::capture(1/3)` の計測外事前ウォームアップ、`Prefill::release()` 時の hipBLASLt 解放、`DXGI NON_LOCAL.CurrentUsage` 監視ログ追加。

### 2.3 `gfx1101` Prefill WMMA 開通 ＋ 6指標テレメトリ最小差分
- `fused_tile_rule.hpp`, `moe_fused_q36.hpp`, `moe_fused_iq.cu` (`moe_swizzle_pf<8>` MALL スウィズル + `T_Q6_K` down + `s_setprio`), `moe_fused_iq_q36.cu`, `q36_engine.cu` の 5 ファイル最小差分で `native_h11p_kernel` を `gfx1101` へ開通し、`p16k 4,500–5,000+ tok/s` を狙う設計を確定。
- `phase_sampling.hpp` + `q36_engine.cu` (`DONE` 末尾 `key=value` 拡張 + `TELEMETRY {...}`) + `server.py`/`core.py` で `prompt_tokens`, `cached_tokens`, `thinking_tokens`, `answer_tokens`, `ttft_ms`, `tpot_ms` を全経路出力。

### 2.4 思考トークン 30〜60% 削減（4層アーキテクチャ）
1. `phase_x_thinking_proxy.py` の SSE 化＋軽量難易度ルーター（`reasoning_effort="low"` 基本、難問のみ `high`/`xhigh`）
2. `hold=N:ID` の 2 段階 Soft Wrap-up（80%到達で KV 保持のまま収束句注入）＋ `<think>` 内限定 `NoWait` バイアス（`Wait`/`Hmm` 等抑制）＋ RPDI-EE（追加 Forward なし早期終了）
3. `build_reasoning_control_vector.py` の実機隠れ状態抽出（Anti-Overthinking CVEC）
4. EAT（`</think>` 直後エントロピー）ゲート → 低確信度のみ Online-Abort DeepConf へエスカレーション。

### 2.5 持続性能 × 電力効率スイートスポット（31円/kWh）
- **HW スイートスポット**: `strata.exe` 専用 Adrenalin プロファイルで **最大コア周波数 1,850–1,950 MHz + UV 1,030–1,050 mV + VRAM 2,514–2,550 MHz (Fast Timing)**。
- **統合試算（`ja` 32K）**: 現状 10 分連続想定 **~120 tok/s @ 212W（0.566 tok/s/W, GPU単体 15.21円/1M tok）** → `Q8/Q6_PACKED=0` + `MTP Q4_0` 専用化 + コア上限最適化で **~144 tok/s @ 155W（0.929 tok/s/W, GPU単体 9.27円/1M tok / -39%）**、最大効率設定で **~138 tok/s @ 138W（1.000 tok/s/W, GPU単体 8.61円/1M tok）**。
