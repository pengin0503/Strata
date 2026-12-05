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

# 0. Wave 10/13 パッチ一括適用（確認のみなら -CheckOnly、巻き戻しは -Revert）
.\tools\apply_wave10_patches.ps1
git apply .\patches\wave13_pool_plan_zen5_6w.patch

# 1. Release ビルド（gfx1101）
cmake --build build --config Release --parallel 8

# 2. C++ 単体テスト実行（gfx11_extra_test & v7_all_optimizations_test）
ctest --test-dir build -C Release -R gfx11_extra_test --output-on-failure
cl /std:c++17 /O2 /EHsc /I engine\include engine\src\core\v7_all_optimizations_test.cpp /Fe:build\v7_all_optimizations_test.exe
.\build\v7_all_optimizations_test.exe

# 3. Zero-Spill 監査
.\tools\zero_spill_audit.ps1 -BuildDir .\build

# 4. ベースライン起動（既定 OFF）＆基準出力キャプチャ
.\tools\strata_launch_rx7800xt.ps1 -Binary .\build\Release\strata-serve.exe -Model K:\models\Qwen4-35B-A3B-UD-IQ3_S.gguf -Mode baseline -Port 8080
python .\tools\quality_gate_runner.py capture --endpoint http://127.0.0.1:8080/v1/chat/completions --out baseline_w9.json
```

---

## Stage 1: 即日効果確認（実装済み opt-in スイッチ & Phase X 一式）

### 1A. `STRATA_GFX1101_V7=1` ＋ Wave 10 即効スイッチ
```powershell
$env:STRATA_GFX1101_V7 = "1"
$env:STRATA_GGUF_HEADER_CACHE = "1"
$env:STRATA_QSA_SEL_BATCH = "64"
$env:STRATA_L2_PF = "2"
$env:STRATA_DP4A_LDS_PAD = "1"
$env:STRATA_KQ512_MIN = "2"
$env:STRATA_ZEN5_6WORKERS = "1"
.\tools\run_v7_e2e_win11.ps1 -RepoRoot K:\Strata -Model K:\models\Qwen4-35B-A3B-UD-IQ3_S.gguf -Mode coding -SkipBuild -RunNeedle
python .\tools\quality_gate_runner.py compare --endpoint http://127.0.0.1:8080/v1/chat/completions --baseline baseline_w9.json --out report_v7_base.json
```
- 確認項目: `STRATA_PLE_RAM_NOPIN=1` ログ（SSD I/O = 0 B）および `report_v7_base.json` で `all_pass: true`。

### 1B. Decoupled $k_1/k_2$（帯域 -25% / -50% 実測）
```powershell
.\tools\strata_launch_rx7800xt.ps1 -Binary .\build\Release\strata-serve.exe -Model K:\models\Qwen4-35B-A3B-UD-IQ3_S.gguf -Mode decoupled_k6 -PinZen5
python .\tools\quality_gate_runner.py compare --endpoint http://127.0.0.1:8080/v1/chat/completions --baseline baseline_w9.json --out report_decoupled_k6.json
```

### 1C. 日本語純化 `NoZhLeak` 厳密 `w=0` パッチ & Phase X ツール群
```powershell
python .\tools\patch_qwen4_ja_nozhleak.py --input K:\models\Qwen4-35B-A3B-UD-IQ4_XS.gguf --output K:\models\Qwen4-35B-A3B-UD-IQ4_XS-NoZhLeak.gguf --apply
python .\tools\phase_x_thinking_proxy.py --upstream http://127.0.0.1:8080 --port 8081
```

---

## Stage 2: Wave 10 上流チェリーピック & 残り 8 件の大型実機改修（Neon 監査完全網羅）

各項目を **1 コミットずつ** 実装し、`cmake --build` → `zero_spill_audit.ps1` → `quality_gate_runner.py compare` を通過させること。

1. **上流・派生チェリーピック**: `nicejunjie 231566c3`（GraphLauncher）、本家 `#7999` / `#8028` / `#7884` / `#6301`、HIP GDN chunk 解除→`#8024`、`rdna3-moe-tuning` 4 コミット、`.\tools\tune_hipblaslt_safe.ps1`。
2. **Wave 10–14 大型実機改修（8 件・相互排他ルール厳守）**:
   - `STRATA_RESIDENT_SEAL_UNMAPPED=1`（`generate.cpp:12117`, `expert_source.cpp:3128`）: 常駐完了後の `map_view()` 再マップ抑止。
   - `STRATA_ARENA_FIX_PIN_FALLBACK=1`（`expert_source.cpp:6817, 6918`）: `need_ranges` クリア時に `padded_=false` へ戻し `load_experts_direct` を復活（Working Set -2〜4 GB 実測確認）。
   - `STRATA_HIP_ASYNC_PRELOAD=1`（`expert_cache.cpp:864-898`, `generate.cpp:9793-9816`）: 2 スロット非同期 H2D で起動時 VRAM 充填 ~2× 高速化。
   - `STRATA_MTP_KV_RING=1`（`layer.cpp:738-756`, `mtp.cpp:513-538`）: MTP 用フル KV をリング KV 化（512K 約 -587 MiB。DFlash 2 移行時は二重計上しないこと）。
   - `STRATA_QSA_IDX_FP16=1`（`layer.cpp:799`, `qsa_select.cu`）: `idx_pooled` の FP16 格納（非 bit-exact のため単独 `ΔKLD ≤ 0.006` + Needle 3/3 ゲート）。
   - `STRATA_VERIFY_DEVICE_HITS_HYBRID=1` + `STRATA_PCIE_HOT_TOKEN_FIRST=1`（`generate.cpp:5581-5588`）: `DEVICE_HITS=1` 時の `--pcie-frac=0.0` 強制ロックアウト解除（**`STRATA_FUSE_HITS=1` と相互排他：有効時は `STRATA_FUSE_HITS=0` を強制**）。
   - `STRATA_ZEN5_SIMD=1`（`iq_avx512.cpp:183-199` `vpermb`, `dot_avx512.cpp:1057` `dot_iq4_nl_q8_0_zmm` / `dot_iq3_s_q8_K_x4`）: Zen 5 AVX-512 VBMI/VNNI 最適化。
   - DFlash 2 CJK 3 段ガード（`generate.cpp`: `STRATA_Q4X_DFLASH_CJK=0.33` / `STRATA_Q4X_DFLASH_NGRAM=1` / `STRATA_Q4X_DFLASH_LAZY=1`）＋ `STRATA_ATTN_V3=1`（`qsa_decode_attn.cu:372` の `#if !defined(__HIPCC__)` opt-in 解放）。

---

## Stage 3: 実装済み C++17 モジュール（10 本）の推論ホットパス本結線（Wave 11〜15）

すべて PR #6 で単体テスト通過済み。1 件ずつ結線して品質ゲートを回すこと。

| Wave | 実装済みヘッダー | 結線先 | 要点 |
| --- | --- | --- | --- |
| **Wave 11** | `strata/core/v7_think_controls.hpp` + `native_gdn.cu` (`STRATA_GDN_READONLY=1`) | `layer.cpp` | `STRATA_LOOP_LAYER_K2=1`（Layers 16..23, `decode_bypass=true`） |
| **Wave 11** | `strata/spec/sam_drafter.hpp` + `strata/spec/ubtree_verify.hpp` | `generate.cpp` / `spec/controller.cpp` / `dflash2.cpp` | $O(1)$ `SamDrafter` + `CascadeRouter` + `STRATA_ADAPTIVE_SPEC=1` + Block Verification |
| **Wave 11** | `strata/core/swireasoning.hpp` + `strata/core/expert_steering.hpp` | `layer.cpp` / `verify.cpp` | SwiReasoning 潜在思考切替・計画エキスパート抑制・TeGu/CCD |
| **Wave 12** | `strata/ngram/ple_cp2.hpp` + `strata/core/octave_kv.hpp` | `ple_reader.cpp` / `kv_q4.cu` / `qsa_decode_attn.cu` | 均一 CP 2-bit PLE（5.44 GB）・Octave KV（`k3v4` + FP16 4+64 窓） |
| **Wave 13** | `strata/core/mira_tier_policy.hpp` | `expert_cache.cpp` | Mira Small-VRAM（95–98% HOT + 2–5% STAGE） |
| **Wave 14** | `strata/core/gdn_thought_surgery.hpp` + `strata/core/rom_csc_exit.hpp` + `strata/kernels/gfx11_nt_load.hpp` | `session.cpp` / `verify.cpp` / `moe_fused_iq.cu` | 60 MiB スナップショット & `TF-Rewind`・ROM_CSC・L24 残差ダンプ・`STRATA_GFX11_NT_WEIGHTS` / `NH_WPE` |

---

## Stage 4 & 5: Phase Y 夜間自律進化 & Phase Z クラウド RLVR
- **Phase Y**: `python .\tools\shinkaevolve_gfx1101_eval.py --candidate <候補.cu> --build-dir .\build --baseline-json baseline_w9.json`（優先順: ① GDN 30 層 → ② Octave KV → ③ QSA → ④ Skinny MoE GEMV）
- **Phase Z**: `python .\tools\phase_z_rlvr_lora_config.py --out phase_z_qwen4_rlvr.json` → 1× H200 / 2× H100（$45–$90）→ BF16 マージ ＋ `tools/wudi_harc_moe_merge.py` → `<think>` 込み `imatrix` 再量子化 → `NoZhLeak` 適用

---

## `agy` への 1 行起動プロンプト（そのままコピペ可能）

> `docs/AGY_EXECUTION_RUNBOOK_V7_LOCAL_PC.md` を最初から最後まで読み込み、不変条件（`ink_*` 非改変・既定 OFF・`GPU_MAX_HW_QUEUES=1`・`ΔKLD ≤ 0.006`・Zero-Spill・SSD I/O 0 B）を厳守しながら、Stage 0 から順に自動実行・計測・実装を進めてください。各 Stage 完了ごとに実測 `tok/s`・`ΔKLD`・VRAM/RAM 使用量・Zero-Spill 結果を報告してください。
