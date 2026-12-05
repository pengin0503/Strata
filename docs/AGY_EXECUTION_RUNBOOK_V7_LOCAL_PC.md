# `agy` ローカル実機 実行ランブック（Qwen4-35B-A3B × RX 7800 XT v7.0 完全版）

> **対象エージェント**: `agy`（Windows 11 ローカル PC / `K:\Strata`）
> **対象ブランチ**: `rx7800xt-opt`（PR #3・#4・#5・#6 マージ後）
> **対象ハードウェア**: Windows 11 / AMD Radeon RX 7800 XT (`gfx1101`, 60 CU, Wave32, 64 KB LDS, 64 MB IC, 16 GB GDDR6, WDDM 予算 15,408 MiB, ヘッドレス計算専用) / AMD Ryzen 7 9700X (Zen 5, 8C/16T, 単一 CCD, 2-CU iGPU 表示専用) / 32 GB DDR5-5600 / ROCm 10.2.0 (HIP 7.17.0) / Adrenalin 26.11.2

---

## 0. 絶対不変条件（毎ステップ必ず検証・違反時は即ロールバック）

1. **`ink_*`（188 ファイル）は 1 バイトも変更禁止。**
2. **新規エンジン最適化はすべて環境変数 opt-in（既定 OFF）** とし、未設定時は既存挙動とビット一致を維持する。
3. **推論中 SSD I/O = 0 B**（PLE 含め完全 RAM/VRAM 常駐）。
4. **品質ゲート必須通過**:
   - `ΔKLD ≤ 0.006`（`tools/quality_gate_runner.py compare`）
   - Greedy Top-1 一致（ビット同一最適化の場合）
   - 128K / 256K / 512K Needle-in-a-Haystack **3/3**
   - 日本語簡体字・ハングル混入 **0.00%**
   - `gfx1101` カーネル VGPR/SGPR スピル **0**（`tools/zero_spill_audit.ps1`）
5. **厳禁事項（絶対に踏まない）**:
   - `GPU_MAX_HW_QUEUES=6`（ハングする。必ず `1` または `2`）
   - 上流 PR `#8020`–`#8023`（`.strata` `q4lite` 専用のため直接適用不可）
   - 生の `v_dot4_i32_i8` インライン ASM（必ず `__builtin_amdgcn_sudot4` を使用）
   - 512K/1M への YaRN 適用（Qwen4 はネイティブ 1M 学習済のため有害）
   - DFloat11/rANS 可逆圧縮・9700X iGPU 推論・負ベクトル加算による中国語抑制・4-bit BnB QLoRA

---

## Stage 0: PR #3〜#6 マージ後の初期ビルド & ベースライン固定 (`w9_final`)

```powershell
cd K:\Strata
git checkout rx7800xt-opt
git pull origin rx7800xt-opt

# 1. Release ビルド（gfx1101）
cmake --build build --config Release --parallel 8

# 2. C++ 単体テスト実行（gfx11_extra_test & v7_all_optimizations_test）
ctest --test-dir build -C Release -R gfx11_extra_test --output-on-failure
# v7_all_optimizations_test（単体コンパイル＆実行）
cl /std:c++17 /O2 /EHsc /I engine\include engine\src\core\v7_all_optimizations_test.cpp /Fe:build\v7_all_optimizations_test.exe
.\build\v7_all_optimizations_test.exe

# 3. Zero-Spill 監査
.\tools\zero_spill_audit.ps1 -BuildDir .\build

# 4. ベースライン起動（既定 OFF）＆基準出力キャプチャ
.\tools\strata_launch_rx7800xt.ps1 -Binary .\build\Release\strata-serve.exe -Model K:\models\Qwen4-35B-A3B-UD-IQ3_S.gguf -Mode baseline -Port 8080
# 別ターミナルで基準を保存:
python .\tools\quality_gate_runner.py capture --endpoint http://127.0.0.1:8080/v1/chat/completions --out baseline_w9.json
```

---

## Stage 1: 即日効果確認（実装済み opt-in スイッチ & Phase X 一式）

### 1A. `STRATA_GFX1101_V7=1`（完全脱 SSD + ROCm 10.2 `< 5 µs`）
```powershell
$env:STRATA_GFX1101_V7 = "1"
.\tools\run_v7_e2e_win11.ps1 -RepoRoot K:\Strata -Model K:\models\Qwen4-35B-A3B-UD-IQ3_S.gguf -Mode coding -SkipBuild -RunNeedle
python .\tools\quality_gate_runner.py compare --endpoint http://127.0.0.1:8080/v1/chat/completions --baseline baseline_w9.json --out report_v7_base.json
```
- 確認項目: ログに `PleReader: STRATA_PLE_RAM_NOPIN=1 loaded ... (SSD I/O = 0 B)` が出ること、`report_v7_base.json` で `all_pass: true`。

### 1B. Decoupled $k_1/k_2$（帯域 -25% / -50% 実測）
```powershell
# k1=6, k2=16（帯域 -25%, MMLU +0.75 pp 狙い）
.\tools\strata_launch_rx7800xt.ps1 -Binary .\build\Release\strata-serve.exe -Model K:\models\Qwen4-35B-A3B-UD-IQ3_S.gguf -Mode decoupled_k6 -PinZen5
python .\tools\quality_gate_runner.py compare --endpoint http://127.0.0.1:8080/v1/chat/completions --baseline baseline_w9.json --out report_decoupled_k6.json

# k1=4, k2=16（帯域 -50% / PCIe -44% 狙い）
.\tools\strata_launch_rx7800xt.ps1 -Binary .\build\Release\strata-serve.exe -Model K:\models\Qwen4-35B-A3B-UD-IQ3_S.gguf -Mode decoupled_k4 -PinZen5
python .\tools\quality_gate_runner.py compare --endpoint http://127.0.0.1:8080/v1/chat/completions --baseline baseline_w9.json --out report_decoupled_k4.json
```

### 1C. 日本語純化 `NoZhLeak` 厳密 `w=0` パッチ（推論コスト 0%）
```powershell
# 1. Dry-run 監査
python .\tools\patch_qwen4_ja_nozhleak.py --input K:\models\Qwen4-35B-A3B-UD-IQ4_XS.gguf --report nozhleak_audit.json
# 2. 非破壊コピーパッチ生成（利用時は top_k=20 または min_p=0.01 併用）
python .\tools\patch_qwen4_ja_nozhleak.py --input K:\models\Qwen4-35B-A3B-UD-IQ4_XS.gguf --output K:\models\Qwen4-35B-A3B-UD-IQ4_XS-NoZhLeak.gguf --apply
```

### 1D. Phase X 思考プロキシ＆補助ツール群
```powershell
# 逡巡トークン減点・ハード </think> 上限・コード保護英語抑制・動的 EN/JA ルーティング
python .\tools\phase_x_thinking_proxy.py --upstream http://127.0.0.1:8080 --port 8081
# 50 ターン超 ReFold 3 階層台帳:       python .\tools\refold_ledger_manager.py --help
# 512K QSA 密注意フォールバック検証:   python .\tools\qsa_dense_fallback_verifier.py --help
# 1M-10M+ RLM マップリデュース:        python .\tools\rlm_10m_context_runner.py --help
# B=4 並列 DeepConf-high + V1-Infer:  python .\tools\deepconf_v1_infer.py --help
# Hashline 編集 / 契約ガード:          python .\tools\hashline_edit_mcp.py --help / phase_x_mcp_verifier_bridge.py --help
```

---

## Stage 2: Wave 10 上流＆派生フォークのチェリーピック（1 件ずつ計測）

各アイテムを **1 コミットずつ** 適用し、毎回 `cmake --build` → `zero_spill_audit.ps1` → `quality_gate_runner.py compare` を通すこと。

1. **`nicejunjie 231566c3`（GraphLauncher）**: HIP Graph 再利用・起動遅延短縮。
2. **本家 clean cherry-pick**: PR `#7999`・`#8028`・`#7884`・`#6301`（VRAM +1.6 GiB）。
3. **HIP GDN chunk 解除 → `#8024`**: 先に HIP GDN chunk のスタブ解除を行ってから `#8024` を適用。
4. **`rdna3-moe-tuning`（`toreanjoel`）4 コミット**: RDNA 3 向け MoE チューニングを opt-in 移植。
5. **hipBLASLt 実機チューニング（1 ケース 1 プロセス隔離）**:
   ```powershell
   .\tools\tune_hipblaslt_safe.ps1 -Binary .\build\Release\strata-bench.exe -OutDir .\tuning\gfx1101
   ```

---

## Stage 3: 実装済み C++17 最適化モジュール（8 本）の推論ホットパス本結線（Wave 11〜15）

以下のヘッダーは **すべて PR #6 で実装・単体テスト通過済み**。`agy` はこれらを推論ループ／HIP カーネルへ 1 つずつ結線し、都度品質ゲートを通過させる。

| Wave | 実装済みヘッダー | 結線先ファイル | 実装要件・検証ポイント |
| --- | --- | --- | --- |
| **Wave 11** | `strata/core/v7_think_controls.hpp` + `native_gdn.cu` (`STRATA_GDN_READONLY=1`) | `engine/src/core/layer.cpp` | `STRATA_LOOP_LAYER_K2=1` 有効時、`v7_should_loop_layer(cfg.loop, layer, is_prefill)` が真の層（既定 16..23, `decode_bypass=true`）で Pass 1 を GDN 読み取り専用実行→`v7_apply_damped_euler_f32` ($H_1 = 0.5 H_0 + 0.5 g(H_0)$)→Pass 2 で GDN コミット。デコード減速 0%・追加 VRAM 0 B を確認。 |
| **Wave 11** | `strata/core/swireasoning.hpp` | `engine/src/core/verify.cpp` | `STRATA_SWIREASONING_ENTROPY_H > 0` 時にトップ K 確率のシャノンエントロピーから `swireasoning_step` を更新し、潜在モード時は `swireasoning_mix_embedding_f32` でソフト埋め込みを次ステップ入力へ供給。 |
| **Wave 11** | `strata/core/expert_steering.hpp` | `engine/src/core/layer.cpp` / `verify.cpp` | `STRATA_PLAN_EXPERT_SUPPRESS` で `<think>` 中の計画エキスパートへ負バイアス、`STRATA_TEGU_BETA` で MTP ロジットとの時間軸コントラスト復号 `tegu_ccd_contrast_logits` を適用。 |
| **Wave 11/15** | `strata/spec/ubtree_verify.hpp` | `engine/src/core/dflash2.cpp` / `mtp.cpp` | `block_verify_accept_len` による無損失 Block Verification（受理率 +5–8%）および 32–64 ノード UBTree 導入。 |
| **Wave 12** | `strata/ngram/ple_cp2.hpp` | `engine/src/ngram/ple_reader.cpp` | `STRATA_PLE_CP2=1` 追加。ロード時に `ple_cp2_quantize_row` で 20B PLE を **5.44 GB** へ均一 CP 2-bit 圧縮常駐し、`issue()` で `ple_cp2_dequantize_row` 復号（`UD-IQ4_XS` と 32 GB RAM 共存）。 |
| **Wave 12** | `strata/core/octave_kv.hpp` | `engine/src/kernels/cuda/kv_q4.cu` / `qsa_decode_attn.cu` | `STRATA_OCTAVE_KV=1` で `octave_kv_is_fp16_protected`（先頭 4 + 直近 64）を FP16 保護、中間トークンを 3-bit K / 4-bit V（512K = 2.37 GiB）へ圧縮する HIP 融合カーネルを実装し、`octave_quantize_group32` 参照実装とパリティ検証。 |
| **Wave 13** | `strata/core/mira_tier_policy.hpp` | `engine/src/core/expert_cache.cpp` | `STRATA_MIRA_TIER=1` で `mira_compute_split`（95–98% HOT + 2–5% STAGE）と `mira_admission_score` を適用し、256-MoE キャッシュスラッシングを防止。 |
| **Wave 14** | `strata/core/gdn_thought_surgery.hpp` & `strata/core/rom_csc_exit.hpp` | `engine/src/core/session.cpp` / `verify.cpp` | 分岐点での 60 MiB `GdnSnapshotRing` 保存/0.3 ms 復元、途中切断時の `gdn_tf_rewind_head_f32`、`rom_csc_should_exit` 早期終了を接続。`</think>` 境界 Layer 24 残差をダンプし `tools/l24_certainty_probe.py train` で <10 KB プローブを学習。 |
| **Wave 14–16** | `native_gdn.cu` / `megakernel_gdn.cu` | `engine/src/kernels/cuda/` | GDN 30 層（ReplaySSM + LeapQuant 17.81 MiB IC 常駐 + TreeWY + `__builtin_amdgcn_sudot4`）および 60-CU Persistent Megakernel（150ms TDR ガード付き）を構築。 |

---

## Stage 4: Phase Y 夜間 8 時間自律カーネル進化（`ShinkaEvolve`）

RX 7800 XT 1 枚の時分割 4 フェーズ（Qwen4 変異生成 → 9700X 8 コア並列 `hipcc` ビルド＆Zero-Spill 監査 → アイドル GPU で 6–8 形状 KLD ＆ 128 MB IC フラッシュ計測 → MAP-Elites 更新）を夜間実行する。

- **優先ターゲット順**: ① `native_gdn.cu`（GDN 30 層）→ ② `Octave KV` → ③ `qsa_decode_attn.cu` → ④ Skinny MoE GEMV（$M=1\text{–}8$）
```powershell
python .\tools\shinkaevolve_gfx1101_eval.py --candidate <候補.cu> --build-dir .\build --baseline-json baseline_w9.json
```

---

## Stage 5: Phase Z クラウド 1 回オフライン RLVR 強化（$45–$90）

1. 設定生成:
   ```powershell
   python .\tools\phase_z_rlvr_lora_config.py --out phase_z_qwen4_rlvr.json
   ```
2. 1× H200 または 2× H100 上で **BF16 LoRA（`packing=False`、対象は QSA / GDN `qkv,z,out` / Shared Expert のみ、Dr. GRPO + DAPO + ShorterBetter SOL）** を実行。
3. BF16 ベースへマージ（複数アダプタ統合時は `tools/wudi_harc_moe_merge.py` 使用）。
4. **`<think>` トレース＋日本語＋コードを含む `imatrix`** で `UD-IQ4_XS` / Strata Compact へ再量子化。
5. `tools/patch_qwen4_ja_nozhleak.py --apply` で厳密 `w=0` 日本語純化を適用し、`Stage 1` へ投入。

---

## 付録: `agy` への 1 行起動プロンプト（そのままコピペ可能）

> `docs/AGY_EXECUTION_RUNBOOK_V7_LOCAL_PC.md` を最初から最後まで読み込み、不変条件（`ink_*` 非改変・既定 OFF・`GPU_MAX_HW_QUEUES=1`・`ΔKLD ≤ 0.006`・Zero-Spill・SSD I/O 0 B）を厳守しながら、Stage 0 から順に自動実行・計測・実装を進めてください。各 Stage 完了ごとに実測 `tok/s`・`ΔKLD`・VRAM/RAM 使用量・Zero-Spill 結果を報告してください。
