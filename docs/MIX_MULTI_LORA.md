# `strata-mix` マルチ LoRA 技術ガイド（RX 7800 XT / Qwen4-35B-A3B-mix-s）

`strata-mix` で複数の LoRA アダプタ（例：`OS-Software` 日本語 Fix LoRA + `wolfiesch/Qwen4-35B-A3B-omp-v3-lora`）を **0-SSD 不変条件** のまま同時に重ね掛け（加算スタック）するための仕様・設定・VRAM 予算・動的スケール変更・変換/マージ・ベンチマーク・検証手順をまとめた実用リファレンスです。

---

## 1. 概要と対応フォーマット

`strata-mix` の LoRA ローダー（`engine/src/mix/mix_gguf_lora.hpp` / `engine/src/mix/mix_main.cpp`）は、起動時に指定された複数の LoRA をすべて **FP16 GPU バッファ**へ展開し、各射影層の出力に対して順序どおり加算（`y += eff_scale * B(A x)`）します。

### 対応ファイル形式とデータ型

| 形式 | 拡張子 | 対応データ型（ロード時に FP16 へ統一変換） | 用途・制限 |
| --- | --- | --- | --- |
| **GGUF LoRA (v2 / v3)** | `.gguf` | `F16` (`ttype=1`) / `BF16` (`ttype=30`) / `F32` (`ttype=0`) / `Q8_0` (`ttype=8`) | 全層（QSA / GDN / Shared Expert / MoE `ffn_down_exps` / `output.weight`）対応。`adapter.lora.alpha` 未設定または `0.0` の場合は `lora_b` に焼き込み済みとして `eff_scale = user_scale` を適用 |
| **LM Head LoRA** | `.lhl` | `F16` / `F32` | `output.weight`（`2048 -> vocab`）専用。GPU 実行の対応ランクは `1..64` |

> **スケール計算式**:
> `eff_scale = (alpha > 0) ? (user_scale * alpha / rank) : user_scale`
> `user_scale == 0.0` を指定した場合はファイルの整合性のみ検証し、VRAM を消費せずスキップされます。

### `Qwen4-35B-A3B-mix-s.mix` 全ターゲット対応表（全 40 層）

| モジュール区分 | 対象層数 | GGUF ベーステンソル名（`.lora_a` / `.lora_b`） | 形状 (`K_in -> N_out`) | 内部スロット / 備考 |
| --- | :---: | --- | --- | --- |
| **QSA（Full Attention）** | 10 層 | `blk.L.attn_q.weight` | `2048 -> 8192` | `attn_q` |
| | | `blk.L.attn_k.weight` | `2048 -> 512` | `attn_k` |
| | | `blk.L.attn_v.weight` | `2048 -> 512` | `attn_v` |
| | | `blk.L.attn_output.weight` | `4096 -> 2048` | `attn_out` |
| **GDN（Gated DeltaNet）** | 30 層 | `blk.L.attn_qkv.weight` | `2048 -> 8192` | `gdn_qkv` |
| | | `blk.L.attn_gate.weight` | `2048 -> 4096` | `gdn_z` |
| | | `blk.L.attn_qkv_gate.weight` | `2048 -> 12288` | **自動分割** → `gdn_qkv` + `gdn_z`（次節参照） |
| | | `blk.L.ssm_out.weight` | `4096 -> 2048` | `attn_out`（QSA の `attn_output` と共通スロット） |
| **共有エキスパート** | 全 40 層 | `blk.L.ffn_gate_shexp.weight` | `2048 -> 512` | `sh_gate`（`stream2` 上で非同期実行） |
| | | `blk.L.ffn_up_shexp.weight` | `2048 -> 512` | `sh_up`（`stream2` 上で非同期実行） |
| | | `blk.L.ffn_down_shexp.weight` | `512 -> 2048` | `sh_down`（`stream2` 上で非同期実行） |
| **ルーテッド MoE** | 全 40 層 | `blk.L.ffn_down_exps.weight` | `512 -> 2048` (`n_exp=256`) | `moe_down`（3D テンソル `dims = [512, r, 256]` / `[r, 2048, 256]`） |
| **出力層（LM Head）** | 1 箇所 | `output.weight`（または `.lhl`） | `2048 -> vocab` | `lm_head`（1本目は MTP ドラフターへも自動接続） |

未対応テンソル名が GGUF 内に含まれる場合はエラー終了せず `skipped_tensors` として警告ログを出力し、対応済みペアのみ安全にロードします。

---

## 2. `wolfiesch/Qwen4-35B-A3B-omp-v3-lora` の仕組み

`omp-v3-lora`（GDN 層に融合テンソル `attn_qkv_gate` を持つ形式）を `strata-mix` の分割済み GDN カーネルへ誤差なく適用するため、以下の 4 つの最適化と整合処理を行っています。

### 2.1 融合テンソル `attn_qkv_gate` の自動分割

`mix_gguf_lora.hpp` は `blk.L.attn_qkv_gate.weight`（`2048 -> 12288`）を検出すると、出力行次元（`n_out = 12288`）を次の境界で自動的に 2 分割します。

- **行 `[0 .. 8192)`** → `layers[L].gdn_qkv`（`kQwen4GdnQkvRows = 8192`）
- **行 `[8192 .. 12288)`** → `layers[L].gdn_z`（`kQwen4GdnZRows = 4096`）

ロード時のログに `split_qkv_gate=30` と表示されれば、全 30 層の GDN 融合テンソルが正常に分割されています。

### 2.2 ランク 32 保持による `alpha / rank = 1.0` の厳密維持

`omp-v3-lora` では `attn_qkv_gate` の `lora_b` がブロック対角構造（前半 8192 行と後半 4096 行でランク 32 を共有、`adapter.lora.alpha = 32.0`）を持ちます。分割時にランクを 16 へ切り詰めず **`rank = 32` のまま保持** することで、

$$\text{eff\_scale} = \text{user\_scale} \times \frac{\alpha}{\text{rank}} = \text{user\_scale} \times \frac{32}{32} = \text{user\_scale} \times 1.0$$

が保たれ、`omp-lora` / `llama.cpp` 実装と数値的に完全一致するスケーリングを維持します（通常ターゲットが `rank = 16, alpha = 32` の場合は `eff_scale = user_scale * 2.0` として個別に計算されます）。

### 2.3 共有 `A` 行列による VRAM / GEMV 最適化

分割後の `gdn_qkv` と `gdn_z` は完全に同一の `A` 行列（`[32, 2048]` FP16 = 128 KiB/層）を参照します。`mix_main.cpp` の `load_lora()` は `src.gdn_qkv.a_f16 == src.gdn_z.a_f16` を自動判定し、GPU メモリ上に **`shared_A` を 1 回だけ確保** して両エントリから共有します。

- **VRAM 削減**: 30 層分の重複 `A` バッファを排除し、`omp-v3-lora` 全体の GPU 常駐サイズを **約 48 MiB** に抑えます。
- **キャッシュ効率 / GEMV 最適化**: 同一ポインタ `shared_A` を連続参照するため、RDNA3 L2 キャッシュのヒット率が向上し、`gdn_qkv` / `gdn_z` 間の余分なメモリ転送を防ぎます。

### 2.4 FWHT 非回転活性化への加算

`Qwen4-35B-A3B-mix-s.mix` のベース重みは Fast Walsh-Hadamard Transform（FWHT-128）回転空間で量子化されており、ベース GEMV には回転済み活性化（`d_xr`, `d_mix_rot`, `d_sh_ar`）が入力されます。一方、GGUF LoRA は元の非回転モデル空間で学習されています。

`strata-mix` は各層で以下のように **非回転活性化へ LoRA を直接適用** し、ベース射影結果へ加算します。

| 射影箇所 | ベース MAD1 GEMV 入力（FWHT 回転済み） | LoRA `B(A x)` 入力（非回転） | 加算先バッファ |
| --- | --- | --- | --- |
| QSA `q/k/v` / GDN `qkv/z` | `d_xr = fwht128(d_x)` | **`d_x`** | `d_qkv`, `d_k`, `d_v`, `d_z` |
| QSA `attn_output` / GDN `ssm_out` | `d_mix_rot = fwht128(d_mix_out)` | **`d_mix_out`** | `d_y` |
| Shared Expert `gate` / `up` | `d_xr = fwht128(d_x)` | **`d_x`** | `d_sh_g`, `d_sh_u`（`stream2`） |
| Shared Expert `down` | `d_sh_ar = fwht128(d_sh_a)` | **`d_sh_a`** | `d_sh_y`（`stream2`） |
| LM Head `output.weight` | `d_x`（非回転） | **`d_x`** | `d_logits` |

これにより、FWHT 逆変換コストを一切増やさず、回転空間の不一致による品質劣化も完全に回避できます。

---

## 3. 複数 LoRA スタックの使い方

以下では **`OS-Software` 日本語 Fix LoRA（倍率 `1.0`）** と **`wolfiesch/Qwen4-35B-A3B-omp-v3-lora`（倍率 `0.8`）** を同時適用する実例を示します。

### 3.1 `strata-mix` CLI

CLI フラグは複数回指定でき、指定順にロード・加算されます。

```bash
# 1) --lora-scaled / --lora で複数スタック（推奨）
./build/strata-mix \
  --mix /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --mtp /models/Qwen4-35B-A3B-MTP.strata --spec auto \
  --lora /models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf \
  --lora-scaled /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf 0.8 \
  --ctx 65536 --kv int8 --graph 1 --serve
```

```bash
# 2) 環境変数 STRATA_MIX_LORAS で指定（セミコロン区切り、path@scale 形式）
# ※ CLI の --lora / --lora-scaled が 1 つも指定されていない場合に自動読込
export STRATA_MIX_LORAS="/models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf@1.0;/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.8"
./build/strata-mix \
  --mix /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --ctx 65536 --kv int8 --graph 1 --serve
```

```bash
# 3) --lora-info で実モデルをロードせず LoRA の構成・分割数・VRAM を見積もり確認
./build/strata-mix \
  --lora-info \
  --lora /models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf \
  --lora-scaled /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf 0.8
```

- `--lora <path>` の直後に `--lora-scale <scale>` を置く書式も利用可能です。
- `scale=0.0` を指定するとロード検証のみ行い推論からは無効化できます。

### 3.2 `terminal/serve` 設定 JSON（`loras`）

`terminal/serve/mix_serve_adapter.py` および `terminal/serve/server_parts/engines.py` は、`loras` キー（配列・オブジェクト・セミコロン区切り文字列）を正規化し、自動的に `--lora` / `--lora-scaled` 引数へ変換します。

```json
{
  "model_path": "/models/Qwen4-35B-A3B-mix-s.mix",
  "ple_path": "/models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf",
  "os_profile": "linux-display",
  "n_ctx": 65536,
  "kv_format": "auto",
  "frspec_profile": "48k-ja",
  "temperature": 0.6,
  "mtp_rejection_sampling": true,
  "loras": [
    {
      "path": "/models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf",
      "scale": 1.0,
      "enabled": true
    },
    {
      "path": "/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf",
      "scale": 0.8,
      "enabled": true
    }
  ]
}
```

- `enabled: false` の行は起動引数から除外されるため、パスを消さずに一時 ON/OFF できます。
- 単一 LoRA の後方互換キーとして `"lora"` または `"lora_path"` + `"lora_scale"` も受け付けます。
- `scale == 1.0` は `--lora <path>`、それ以外は `--lora-scaled <path> <scale>` として `strata-mix` へ渡されます。

### 3.3 Desktop UI（`7800XT` バーの `LoRA` パネル）

`app/host/src/components/rx7800xt/Rx7800XtMixDesktopBar.tsx` / `app/host/src/lib/mixServeDesktopBridge.mjs` に統合されたマルチ LoRA UI から操作できます。

1. 入力欄横の **`7800XT`** トグルボタンをクリックして設定バーを開く（必要なら右端の **常時表示** をチェック）。
2. プリセット行の **`LoRA`** ボタン（適用中は `LoRA (2)` と表示）をクリックして **`マルチLoRAスタック（GGUF / .lhl 複数同時適用）`** パネルを展開。
3. **`+ LoRAを追加`** で行を追加し、以下を設定：
   - **有効チェックボックス**: 行単位で即時 ON/OFF
   - **パス入力欄**: `.gguf` または `.lhl` の絶対パス
   - **倍率スライダー**: `0.00` 〜 `2.00`（`0.05` 刻み、デフォルト `1.00`）
4. 設定は `localStorage`（`strata.rx7800xt.mixUiPrefs.v1`）へ自動保存され、有効行のみが `STRATA_MIX_LORAS="path1@scale1;path2@scale2"` としてバックエンド環境変数へ渡されます。サマリーバッジにも `LoRA:2` が表示されます。

### 3.4 `scripts/mix_lora_tool.py`（`inspect` / `plan`）

実機ロード前に GGUF テンソル構成・`attn_qkv_gate` 分割有無・FP16 VRAM 増加量・OS 別起動プランを確認するユーティリティです。

```bash
# 1) 単体または複数 LoRA のテンソル構成・alpha/rank・FP16 VRAM 消費量を検査
python3 scripts/mix_lora_tool.py inspect \
  /models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf \
  /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf

# 2) OS プロファイル・コンテキスト長・KV 形式に対する VRAM 予算と起動コマンドを算出
python3 scripts/mix_lora_tool.py plan \
  --os-profile linux-display \
  --ctx 65536 \
  --kv auto \
  --lora /models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf@1.0 \
  --lora /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.8
```

---

## 4. RX 7800 XT (16 GiB) VRAM 予算表と 0-SSD 維持条件

### 固定ベースライン（Dual LoRA 構成）

| 項目 | 計算根拠（`mix_serve_adapter.py` 準拠） | 常駐 VRAM |
| --- | --- | ---: |
| `Qwen4-35B-A3B-mix-s.mix` 本体 | `12.437 GiB × 1024` | `12,735.5 MiB` |
| 固定ランタイム / GDN・PLE 状態 | `0.44 GiB × 1024` | `450.6 MiB` |
| 既存 LoRA（例：`OS-Software` 日本語 Fix） | FP16 GPU 常駐 | `~240.0 MiB` |
| `omp-v3-lora`（共有 `A` 行列最適化込み） | FP16 GPU 常駐 | `~48.0 MiB` |
| **ベース + Dual LoRA 小計（KV 除く）** | | **`13,474.1 MiB` (~13.16 GiB)** |

> **KV キャッシュ単価**（`KV_MIB_PER_1K`）: `FP16 = 20.0 MiB/1K` / `INT8 = 11.0 MiB/1K` / `K8V4 = 7.68 MiB/1K`（`FP8` は禁止）。
> **Prefill スクラッチ**: `0.45 MiB/tok` × `prefill_chunk`（`2048`→`921.6 MiB` / `1536`→`691.2 MiB` / `1024`→`460.8 MiB` / `512`→`230.4 MiB` / `256`→`115.2 MiB`）。

### OS プロファイル別 VRAM 収まり表（Dual LoRA `+288 MiB` 込み・512 MiB 安全マージン基準）

| OS プロファイル | 上限 (`safe_cap`) / 安全天井 (`-512 MiB`) | コンテキスト & KV | KV VRAM | 常駐合計 | 推奨 Prefill Chunk（推定ピーク） | 判定（0-SSD） |
| --- | --- | --- | ---: | ---: | --- | --- |
| **Win11 WDDM** (`win11-wddm`) | `14,848 MiB` / `14,336 MiB` | 32K `FP16` | `640 MiB` | `14,114 MiB` | `256` (`14,229 MiB`) | **収まる** |
| | | 32K `INT8` | `352 MiB` | `13,826 MiB` | `1024` (`14,287 MiB`) | **余裕あり（推奨）** |
| | | 64K `INT8` | `704 MiB` | `14,178 MiB` | `256` (`14,293 MiB`) | **収まる** |
| | | 96K `K8V4` | `737 MiB` | `14,211 MiB` | `256` (`14,327 MiB`) | **上限付近** |
| | | 96K `INT8` | `1,056 MiB` | `14,530 MiB` | — | **不可**（`K8V4` へ切替） |
| **Ubuntu Display** (`linux-display`) | `15,360 MiB` / `14,848 MiB` | 32K `FP16` | `640 MiB` | `14,114 MiB` | `1536` (`14,805 MiB`) | **余裕あり** |
| | | 64K `INT8` | `704 MiB` | `14,178 MiB` | `1024` (`14,639 MiB`) | **余裕あり（推奨）** |
| | | 96K `INT8` | `1,056 MiB` | `14,530 MiB` | `512` (`14,760 MiB`) | **収まる** |
| | | 128K `K8V4` | `983 MiB` | `14,457 MiB` | `512` (`14,687 MiB`) | **収まる** |
| | | 192K `K8V4` | `1,475 MiB` | `14,949 MiB` | — | **マージン超過**（Headless 推奨） |
| **Ubuntu Headless** (`linux-headless`) | `15,872 MiB` / `15,360 MiB` | 32K `FP16` | `640 MiB` | `14,114 MiB` | `2048` (`15,036 MiB`) | **フル Chunk OK** |
| | | 96K `INT8` | `1,056 MiB` | `14,530 MiB` | `1536` (`15,221 MiB`) | **余裕あり** |
| | | 192K `K8V4` | `1,475 MiB` | `14,949 MiB` | `512` (`15,179 MiB`) | **収まる（推奨）** |
| | | 256K `K8V4` | `1,966 MiB` | `15,440 MiB` | `256` (`15,555 MiB`) | **Dual LoRA はタイト**（※） |

> ※ **Ubuntu Headless で 256K `K8V4` を 512 MiB マージン付きで運用する場合**: `omp-v3-lora` 単体（`~48 MiB`）に絞ると常駐 `15,200 MiB` + chunk `256`（`115 MiB`）= **`15,315 MiB <= 15,360 MiB`** となり安全マージン内へ収まります。

### 0-SSD 維持条件（必須不変条件）

1. **`STRATA_DRIVE_TEMP` を設定しない**（`unset STRATA_DRIVE_TEMP`。`mix_serve_adapter.py` / Desktop Bridge は自動的に unset します）。
2. **精度・安定性フラグを固定する**: `STRATA_HC_Q8=0`、`STRATA_KV_FP8=0`。
3. **OS 別上限を明示する**: `STRATA_HIP_SAFE_CAP_MIB` を `14848`（Win11）/ `15360`（Ubuntu Display）/ `15872`（Ubuntu Headless）に設定し、推定ピーク VRAM を `safe_cap - 512 MiB` 以下に保つ（`STRATA_MIX_PREFILL_CHUNK` を段階的に縮小）。
4. **スワップ・NVMe 退避ゼロの確認**: 実行前後の `/proc/vmstat`（`pswpin` / `pswpout`）が増加していないこと、および `rocm-smi --showmeminfo vram` が `safe_cap` 未満であることを確認する。

---

## 5. 動的スケール変更（`LORA_LIST` / `LORA_SCALE` & HTTP API）

`strata-mix --serve` は **`12.437 GiB` のベースモデルを再ロードせず**、推論セッションの途中で各 LoRA の倍率をリアルタイム変更できます。内部では `set_lora_scale(idx, new_scale)` が全 40 層（QSA / GDN / Shared Expert / MoE）と `lm_head`（および MTP ドラフター）の `eff_scale = base_ratio * new_scale` を更新し、`invalidate_graphs()` で HIP Graph を自動再キャプチャするため、VRAM の再確保や 0-SSD 逸脱は発生しません。

### 5.1 `--serve` ワイヤプロトコル（`LORA_LIST` / `LORA_SCALE`）

起動時の `INFO` 行に `loras=<count> lora_active=<active>` が出力され、ターン間で以下のコマンドを送信できます（`idx` は 0 始まりのロード順）。

| コマンド | 説明 | 正常レスポンス例 |
| --- | --- | --- |
| `LORA_LIST` | ロード済み LoRA の一覧と現在倍率・アクティブ数を取得 | `LORA 0 scale=1 path=/models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf`<br>`LORA 1 scale=0.8 path=/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf`<br>`OK LORA_LIST count=2 lora_active=2` |
| `LORA_SCALE <idx> <scale>` | 指定インデックスの倍率を即時変更（`0.0` でゼロオーバーヘッド一時バイパス） | `OK LORA_SCALE idx=1 scale=0.500000` |
| `LORA_LAYER_MASK <idx> <start> <end> <scale>` | 指定レイヤ範囲 `[start, end]`（`0..39`）のみ有効倍率を更新し HIP Graph を再構築 | `OK LORA_LAYER_MASK idx=1 start=10 end=29 scale=0.500000` |

```text
# --serve 標準入出力のやり取り例
> LORA_LIST
< LORA 0 scale=1 path=/models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf
< LORA 1 scale=0.8 path=/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf
< OK LORA_LIST count=2

> LORA_SCALE 1 0.5
< OK LORA_SCALE 1 0.500000

> LORA_SCALE 0 0.0
< OK LORA_SCALE 0 0.000000
```

- 範囲外インデックス・`NaN`・`±inf`・引数不足は `ERR ...` を返して既存スケールを維持し、セッションは継続します。
- 倍率変更後も会話プレフィックスが一致すれば KV キャッシュ再利用（`RESUME`）が機能します。

### 5.2 Serve / OpenAI 互換 HTTP API（`GET /v1/loras` / `POST /v1/loras/scale`）

`terminal/serve`（`server_parts/http_api.py`）経由で稼働中の `strata-mix` に対して、HTTP からモデル再起動なしで LoRA 一覧取得と倍率変更を行えます（以下は `http://127.0.0.1:8080` の例）。

```bash
# 1) 現在ロードされている LoRA 一覧と倍率を取得（未ロード時は空配列）
curl -s http://127.0.0.1:8080/v1/loras | jq .

# 2) 2 本目（index=1: omp-v3-lora）の倍率を 0.8 -> 0.5 に動的変更
curl -s -X POST http://127.0.0.1:8080/v1/loras/scale \
  -H "Content-Type: application/json" \
  -d '{"index": 1, "scale": 0.5}' | jq .

# 3) 1 本目（index=0: 日本語 Fix）を一時無効化（scale=0.0、VRAM 保持のままバイパス）
curl -s -X POST http://127.0.0.1:8080/v1/loras/scale \
  -H "Content-Type: application/json" \
  -d '{"index": 0, "scale": 0.0}' | jq .
```

- ベースモデル（`12.437 GiB`）や常駐 LoRA バッファ（日本語 Fix `~240 MiB` + `omp-v3` `~48 MiB`）を再読込しないため、A/B 比較やプロンプト別の効き具合調整を即座に切り替えられます。

---

## 6. HuggingFace `safetensors` → GGUF 変換 & 複数 LoRA 事前マージ（`scripts/mix_lora_merge.py`）

HuggingFace PEFT 形式（`adapter_model.safetensors` + `adapter_config.json`）から `strata-mix` 互換の FP16 GGUF v3 LoRA への変換、および複数 GGUF LoRA の代数的事前マージを行うツールです。

### 6.1 `from-safetensors`（HuggingFace PEFT → FP16 GGUF v3 変換）

PEFT ディレクトリ（または `--safetensors` / `--config` の個別パス）からテンソル名を `strata-mix` 互換 GGUF v3 形式へ変換します。

```bash
# 1) HuggingFace PEFT ディレクトリから FP16 GGUF v3 を生成
python3 scripts/mix_lora_merge.py from-safetensors \
  /models/hf_loras/my-qwen4-adapter \
  -o /models/loras/my-qwen4-adapter-f16.gguf \
  --architecture qwen4moe \
  --strict

# 2) ファイルパスを明示指定し、JSON サマリーを出力する例
python3 scripts/mix_lora_merge.py from-safetensors \
  --safetensors /models/hf_loras/my-qwen4-adapter/adapter_model.safetensors \
  --config /models/hf_loras/my-qwen4-adapter/adapter_config.json \
  -o /models/loras/my-qwen4-adapter-f16.gguf \
  --json

# 変換直後に strata-mix 互換性と FP16 VRAM を検査
python3 scripts/mix_lora_tool.py inspect /models/loras/my-qwen4-adapter-f16.gguf
```

### 6.2 `merge`（複数 GGUF LoRA の事前マージ）

2 本以上の GGUF LoRA を指定倍率（`path@weight`）で代数的に合成し、1 本の FP16 GGUF v3 LoRA へ出力します。

```bash
# OS-Software 日本語 Fix (~240 MiB, 1.0) + omp-v3-lora (~48 MiB, 0.8) を 1 本へ事前マージ
python3 scripts/mix_lora_merge.py merge \
  /models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf@1.0 \
  /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.8 \
  -o /models/loras/qwen4-ja-fix-plus-omp-v3-merged-f16.gguf \
  --json
```

**ランタイム加算スタックとの使い分け**:
- **ランタイム複数スタック（`--lora` / `--lora-scaled`）**: 推論中に `LORA_SCALE` / `POST /v1/loras/scale` で各 LoRA の倍率を個別調整・一時バイパスしたい場合に推奨。
- **事前マージ（`mix_lora_merge.py merge`）**: 運用倍率が固定済みで、起動オプションを 1 本に簡素化したい場合に有効。

---

## 7. A/B/C ベンチマーク & ΔKLD 検証（`scripts/bench_mix_lora.py`）

RX 7800 XT 上で **A（`base`: LoRA なし、自動追加）/ B（単体 LoRA）/ C（複数 LoRA スタック・マージ）** の速度・ピーク VRAM・0-SSD 監査・ロジット `ΔKLD=0.0` ベースラインを一括検証するスクリプトです。

```bash
# 1) --dry-run: 実モデルを起動せず、サニタイズ済みコマンド・環境変数・VRAM 予算（512 MiB マージン）を事前確認
python3 scripts/bench_mix_lora.py \
  --dry-run \
  --binary ./engine/build/hip-gfx1101/strata-mix \
  --model /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --os-profile linux-display \
  --ctx 65536 \
  --kv int8 \
  --case ja-fix=/models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf@1.0 \
  --case dual=/models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf@1.0;/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.8

# 2) 実機 A/B/C ベンチマーク + FP32 ロジット保存 + Markdown レポート出力（--md-out）
python3 scripts/bench_mix_lora.py \
  --binary ./engine/build/hip-gfx1101/strata-mix \
  --model /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --mtp /models/Qwen4-35B-A3B-MTP.strata --spec auto \
  --os-profile linux-display \
  --ctx 65536 \
  --kv int8 \
  --n-gen 64 \
  --case zero-check=/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.0 \
  --case ja-fix=/models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf@1.0 \
  --case dual=/models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf@1.0;/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.8 \
  --logits-dir /tmp/mix_lora_logits \
  --md-out bench_mix_lora_report.md

# 3) --compare-logits: 保存済み FP32 ロジット同士を比較して ΔKLD=0.0 / Top-1 一致率を単体検証
python3 scripts/bench_mix_lora.py \
  --compare-logits /tmp/mix_lora_logits/base.logits.bin /tmp/mix_lora_logits/zero-check.logits.bin
```

**合格基準**:
- **0-SSD 不変条件**: `STRATA_DRIVE_TEMP` 未設定、`/proc/vmstat` の `pswpin` / `pswpout` 増加 `0`、ピーク VRAM が `safe_cap`（`14848` / `15360` / `15872 MiB`）未満かつ `512 MiB` 安全マージン内。
- **品質ベースライン**: `base` と `scale=0.0` ケースの `--compare-logits` 比較で **`ΔKLD = 0.0`** かつ Top-1 一致率 100% であること。

---

## 8. Ubuntu 24.04.5 LTS (ROCm 10.2) ビルド & テスト一括実行ガイド

### 8.1 テスト一括実行ガイド（CTest / `g++` / `unittest` / `node --test`）

GPU を使わず CPU のみで実行できる全レイヤーの回帰テストです。リポジトリルート（`strata-RX7800XT`）から実行します。

```bash
# 1) CMake / CTest（C++17 マルチ LoRA・エッジケース・Q8_0/inspect の 3 テストを一括実行）
cmake -S engine -B engine/build/cpu-tests -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=OFF \
  -DSTRATA_ENABLE_CUDA=OFF \
  -DBUILD_TESTING=ON
cmake --build engine/build/cpu-tests \
  --target test_mix_multi_lora test_mix_lora_edge_cases test_mix_lora_q8_inspect \
  -j"$(nproc)"
ctest --test-dir engine/build/cpu-tests -R "test_mix_.*lora" --output-on-failure

# 2) 単体 g++（CMake を使わず個別に即時コンパイル・実行する場合）
for src in test_mix_multi_lora test_mix_lora_edge_cases test_mix_lora_q8_inspect; do
  g++ -std=c++17 -O2 -Wall -Wextra -Iengine/include -Iengine/src/mix \
    "tests/${src}.cpp" -o "/tmp/${src}" && "/tmp/${src}"
done

# 3) Python unittest（serve アダプタ・ツール・ワイヤプロトコル・ベンチマーク・マージ関連を一括実行）
python3 -m unittest \
  tests/test_mix_serve_adapter.py \
  tests/test_mix_lora_tool.py \
  tests/test_mix_serve_lora_protocol.py \
  tests/test_bench_mix_lora.py -v
# 追加された mix LoRA テストも含めて一括検出実行する場合:
python3 -m unittest discover -s tests -p "test_*mix*lora*.py" -v

# 4) Node.js テスト（Desktop UI / Bridge の LoRA パネル設定永続化・STRATA_MIX_LORAS 生成）
node --test app/host/tests/mix-serve-desktop-bridge.test.mjs
```

### 8.2 ROCm 10.2 (`gfx1101`) での `strata-mix` ビルド

```bash
# ROCm 10.2 環境確認
rocm-smi --showproductname --showmeminfo vram
which hipcc

# CMake / Ninja で gfx1101 単一アーキテクチャビルド
cmake -S engine -B engine/build/hip-gfx1101 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON \
  -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1101
cmake --build engine/build/hip-gfx1101 --target strata-mix -j"$(nproc)"
```

### 8.3 実機スモークテスト（2 本スタック + 0-SSD 確認）

```bash
unset STRATA_DRIVE_TEMP
export STRATA_HC_Q8=0
export STRATA_KV_FP8=0
export STRATA_HIP_SAFE_CAP_MIB=15360   # Win11: 14848 / Ubuntu Headless: 15872
export STRATA_MIX_PREFILL_CHUNK=1024

# 1) 事前検査（モデル未ロード）
./engine/build/hip-gfx1101/strata-mix --lora-info \
  --lora /models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf \
  --lora-scaled /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf 0.8

# 2) 実モデル + 2 LoRA スタックで単発生成スモーク
./engine/build/hip-gfx1101/strata-mix \
  --mix /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --mtp /models/Qwen4-35B-A3B-MTP.strata --spec auto \
  --lora /models/loras/OS-Software-Qwen4-35B-A3B-ja-fix.gguf \
  --lora-scaled /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf 0.8 \
  --ctx 65536 --kv int8 --graph 1 \
  --ids 151644,872,198,108386,151645,198,151644,77091,198 \
  --max-tokens 64
```

### 確認ポイント（正常ログの目安）

- 1 本目・2 本目それぞれに `GGUF LORA LOADED [1]: ...` / `GGUF LORA LOADED [2]: ...` が出力されること。
- `omp-v3-lora` の行に **`split_qkv_gate=30`** と **`+48.xx MiB FP16 VRAM`** 相当の軽量消費が表示されること。
- 実行ログの `PRE-LOAD VRAM` および推論中の `rocm-smi --showmeminfo vram` が `STRATA_HIP_SAFE_CAP_MIB` 未満に収まり、swap 発生ゼロ（0-SSD）であること。

---

## 9. `Qwen4-35B-A3B` `+α` LoRA カタログ & 推奨マルチスタック構成

既存の **`Japanese-Fix`** と **`omp-v3`** に加え、`strata-mix`（RX 7800 XT / 0-SSD）上で同時スタック可能な **`+α` LoRA カタログ（全 7 種）** をまとめています。全エントリは `scripts/mix_lora_tool.py presets`（`LORA_ALPHA_CATALOG`）からも参照・VRAM 予算チェックが可能です。

### 9.1 `+α` LoRA カタログ一覧（全 7 種）

| LoRA（カタログ ID） | Hugging Face リポジトリ / ファイル名 | ファイルサイズ / FP16 VRAM | ターゲット層 | 推奨倍率 | スタック互換・チューニングメモ |
| --- | --- | ---: | --- | :---: | --- |
| **Japanese-Fix**<br>(`japanese_fix`) | ローカル / OS-Software<br>`Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf` | `~240 MiB` | 全 40 層（Attention / GDN / Shared Expert 等） | `1.0` | 日本語語彙・文体補正の基準アダプタ。すでに Heretic ベースのため、`OpenUncensored r2` 併用時は後者の倍率を控えめにする |
| **omp-v3**<br>(`omp_v3`) | `wolfiesch/Qwen4-35B-A3B-omp-v3-lora`<br>`Qwen4-35B-A3B-omp-v3-lora-f16.gguf` | `~48 MiB` | 全 40 層 Dense Trunk（QSA `q/k/v/o`・GDN 融合 `attn_qkv_gate` / `ssm_out`） | `0.8`<br>（3 種併用時 `0.5–0.8`） | 推論・指示追従を強化（共有 `A` 行列最適化込み）。`Swiftfly 2.0`・`Pi Coding` と Dense Trunk 層が重複するため 3 種併用時は倍率を抑える |
| **Swiftfly 2.0**<br>(`swiftfly_2_0`) | `ponzles/Swiftfly-2.0-Qwen4-35B-A3B-LoRA-GGUF`<br>`Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf` | `~43 MiB` | Dense Trunk（QSA / GDN Attention・射影層） | `0.7`<br>（3 種併用時 `0.5–0.8`） | 軽量・高速な汎用チャットおよび推論強化。`omp-v3`・`Pi Coding` とターゲットが重複するため同時積載時は過ステアリングに注意 |
| **STEM RFT v4**<br>(`stem_rft_v4`) | `changgunbao/Qwen4-35B-A3B-STEM-LoRA`<br>`qwen4_stem_rft_v4.gguf` | `~1 MiB` | **`blk.11` / `blk.15` / `blk.19`**（特定 3 層） | `0.5`<br>（Vision 時は動的 `0.0`） | 数学・科学・論理推論を補強する超軽量 RFT。他 LoRA との干渉が極めて小さく、Vision リクエスト時は `POST /v1/loras/scale` で一時バイパス推奨 |
| **CoT Compress RFT**<br>(`cot_compress_rft`) | `changgunbao/Qwen4-35B-A3B-STEM-LoRA`<br>`qwen4_cot_compress_rft.gguf` | `~2 MiB` | 少数ターゲット層（RFT 軽量アダプタ） | `0.8` | 思考連鎖（`<think>`）を圧縮してトークン効率を改善。超軽量で他アダプタと高相性 |
| **Pi Coding Agent LoRA**<br>(`pi_coding_070`) | `AtomicChat/Qwen4-35B-A3B-Pi-LoRA`<br>`Qwen4-35B-A3B-Pi-LoRA-f16.gguf` | `~48 MiB` | Dense Trunk（QSA / GDN Attention・射影層） | `0.5`<br>（3 種併用時 `0.5–0.8`） | コーディング・エージェント対話特化。`omp-v3`・`Swiftfly 2.0` と Dense Trunk 層を共有するため 3 種同時適用時は倍率を控えめに調整 |
| **OpenUncensored rank-2 LoRA**<br>(`uncensored_r2`) | `OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA`<br>`Qwen4-35B-A3B-Uncensored-LoRA.gguf` | `~138 MiB` | 全 40 層（rank-2） | `0.35–0.5`<br>（カタログ既定 `0.5`） | 表現制約の緩和（rank-2）。`Japanese-Fix`（Heretic ベース）と重ねる際は `0.35–0.5` の控えめな倍率を維持。PEFT safetensors からは `mix_lora_merge.py from-safetensors` で変換可能 |

> カタログ合計（全 7 種）: `240 + 48 + 43 + 1 + 2 + 48 + 138 = 520 MiB`（ヘッダ・アラインメント端数込み **`~521 MiB`**）。

### 9.2 互換性・チューニング上の重要ポイント

1. **`Japanese-Fix` × `OpenUncensored r2` の重複緩和**:
   `Japanese-Fix` 自体がすでに Heretic ベースで検閲緩和されているため、`OpenUncensored r2` を重ねる場合は倍率を **`0.35–0.5`** と控えめに保ち、出力の崩れや過剰なトーン変化を防いでください。
2. **Dense Trunk 3 種（`omp-v3` / `Swiftfly 2.0` / `Pi Coding`）の同時スタック調整**:
   これら 3 本はいずれも Dense Trunk 側の Attention / GDN 射影層をターゲットに共有します。3 本すべてを同時に積む場合は、過ステアリング（過補正）を避けるため各倍率をやや下げて **`0.5–0.8`** の範囲に収めることを推奨します。
3. **`STEM RFT v4`（`blk.11/15/19`, `~1 MiB`）の Vision 動的バイパス**:
   テキスト・コード推論では **`scale=0.5`** を推奨しますが、Vision（画像入力）リクエスト時はベースモデルを再ロードせず `POST /v1/loras/scale` で動的に **`scale=0.0`** へ切り替え、終了後に `0.5` へ戻してください。

   ```bash
   # 例: index=2 にロードされた STEM RFT v4 を Vision リクエスト中だけ 0.0 へバイパス
   curl -s -X POST http://127.0.0.1:8080/v1/loras/scale \
     -H "Content-Type: application/json" \
     -d '{"index": 2, "scale": 0.0}' | jq .

   # テキスト / コード推論へ戻す際に scale=0.5 へ復帰
   curl -s -X POST http://127.0.0.1:8080/v1/loras/scale \
     -H "Content-Type: application/json" \
     -d '{"index": 2, "scale": 0.5}' | jq .
   ```

4. **`OpenUncensored r2`（PEFT safetensors → GGUF 変換）**:
   Hugging Face から PEFT `adapter_model.safetensors` 形式で取得した場合は、`scripts/mix_lora_merge.py from-safetensors` で `strata-mix` 互換 FP16 GGUF v3 へ変換できます。

   ```bash
   python3 scripts/mix_lora_merge.py from-safetensors \
     /models/hf_loras/Qwen4-35B-A3B-Uncensored-LoRA \
     -o /models/loras/Qwen4-35B-A3B-Uncensored-LoRA.gguf \
     --architecture qwen4moe \
     --strict

   python3 scripts/mix_lora_tool.py inspect \
     /models/loras/Qwen4-35B-A3B-Uncensored-LoRA.gguf
   ```

### 9.3 全 7 種フルスタック（`~521 MiB`）VRAM 予算サマリー（0-SSD・512 MiB 安全マージン）

ベースモデル（`12,735.5 MiB`）+ 固定ランタイム（`450.6 MiB`）+ 全 7 種 LoRA（`~521 MiB`）= **常駐小計 `13,707 MiB`（KV 除く）**。全 7 本同時積載であっても、適切な KV 形式と Prefill Chunk を選べば 3 つの OS プロファイルすべてで **0-SSD 不変条件 + `512 MiB` 安全マージン** 内に収まります。

| OS プロファイル | 上限 (`safe_cap`) / 安全天井 (`-512 MiB`) | コンテキスト & KV | KV VRAM | 常駐合計（7 LoRA 込み） | 推奨 Prefill Chunk（推定ピーク） | 判定（0-SSD / 512 MiB マージン） |
| --- | --- | --- | ---: | ---: | --- | --- |
| **Win11 WDDM** (`win11-wddm`) | `14,848 MiB` / `14,336 MiB` | 32K `INT8` | `352 MiB` | `14,059 MiB` | `512` (`14,289 MiB`) | **収まる（推奨）** |
| | | 64K `K8V4` | `492 MiB` | `14,199 MiB` | `256` (`14,314 MiB`) | **収まる** |
| **Ubuntu Display** (`linux-display`) | `15,360 MiB` / `14,848 MiB` | 32K `INT8` | `352 MiB` | `14,059 MiB` | `1536` (`14,750 MiB`) | **余裕あり** |
| | | 64K `INT8` | `704 MiB` | `14,411 MiB` | `512` (`14,641 MiB`) | **収まる（推奨）** |
| | | 96K `K8V4` | `737 MiB` | `14,444 MiB` | `512` (`14,675 MiB`) | **収まる** |
| **Ubuntu Headless** (`linux-headless`) | `15,872 MiB` / `15,360 MiB` | 64K `INT8` | `704 MiB` | `14,411 MiB` | `2048` (`15,333 MiB`) | **フル Chunk OK** |
| | | 96K `INT8` | `1,056 MiB` | `14,763 MiB` | `1024` (`15,224 MiB`) | **余裕あり** |
| | | 128K `K8V4` | `983 MiB` | `14,690 MiB` | `1024` (`15,151 MiB`) | **収まる（推奨）** |

```bash
# カタログ定義と全プリセット（ja_omp_v3 / ja_omp_stem / coding_pi_compact / ja_swiftfly_uncensored / full_alpha_all）の OS 別 VRAM 予算を一括確認
python3 scripts/mix_lora_tool.py presets --ctx 32768 --kv int8
python3 scripts/mix_lora_tool.py presets --ctx 65536 --kv k8v4
```

### 9.4 コピー＆ペースト用 CLI & `STRATA_MIX_LORAS` 実例

#### A. 4-LoRA 推奨スタック（`ja_omp_stem`: `~291 MiB`）

標準の `Japanese-Fix` + `omp-v3` に超軽量な `STEM RFT v4`（`~1 MiB`）と `CoT Compress RFT`（`~2 MiB`）を追加した、日常・理系・長文向けの実用バランス構成です（Dual LoRA 比で `+3 MiB` のみ）。

```bash
# 1) CLI フラグで指定（Ubuntu Display / 64K INT8 例）
./build/strata-mix \
  --mix /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --mtp /models/Qwen4-35B-A3B-MTP.strata --spec auto \
  --lora /models/loras/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf \
  --lora-scaled /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf 0.8 \
  --lora-scaled /models/loras/qwen4_stem_rft_v4.gguf 0.5 \
  --lora-scaled /models/loras/qwen4_cot_compress_rft.gguf 0.8 \
  --ctx 65536 --kv int8 --graph 1 --serve

# 2) 環境変数 STRATA_MIX_LORAS で指定
export STRATA_MIX_LORAS="/models/loras/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf@1.0;/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.8;/models/loras/qwen4_stem_rft_v4.gguf@0.5;/models/loras/qwen4_cot_compress_rft.gguf@0.8"
./build/strata-mix \
  --mix /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --mtp /models/Qwen4-35B-A3B-MTP.strata --spec auto \
  --ctx 65536 --kv int8 --graph 1 --serve
```

#### B. 7-LoRA フルスタック（`full_alpha_all`: `~521 MiB`）

全 7 種を同時ロードし、Dense Trunk 重複 3 種（`omp-v3` / `Swiftfly 2.0` / `Pi Coding`）を `0.5–0.65`、`OpenUncensored r2` を控えめな `0.4` にチューニングした構成例です（必要に応じて起動後に `POST /v1/loras/scale` で個別 ON/OFF・微調整が可能）。

```bash
# 1) CLI フラグで指定（Ubuntu Display / 64K INT8 または Win11 / 32K INT8 例）
./build/strata-mix \
  --mix /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --mtp /models/Qwen4-35B-A3B-MTP.strata --spec auto \
  --lora /models/loras/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf \
  --lora-scaled /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf 0.65 \
  --lora-scaled /models/loras/Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf 0.6 \
  --lora-scaled /models/loras/qwen4_stem_rft_v4.gguf 0.5 \
  --lora-scaled /models/loras/qwen4_cot_compress_rft.gguf 0.8 \
  --lora-scaled /models/loras/Qwen4-35B-A3B-Pi-LoRA-f16.gguf 0.5 \
  --lora-scaled /models/loras/Qwen4-35B-A3B-Uncensored-LoRA.gguf 0.4 \
  --ctx 65536 --kv int8 --graph 1 --serve

# 2) 環境変数 STRATA_MIX_LORAS で指定
export STRATA_MIX_LORAS="/models/loras/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf@1.0;/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.65;/models/loras/Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf@0.6;/models/loras/qwen4_stem_rft_v4.gguf@0.5;/models/loras/qwen4_cot_compress_rft.gguf@0.8;/models/loras/Qwen4-35B-A3B-Pi-LoRA-f16.gguf@0.5;/models/loras/Qwen4-35B-A3B-Uncensored-LoRA.gguf@0.4"
./build/strata-mix \
  --mix /models/Qwen4-35B-A3B-mix-s.mix \
  --ple /models/Qwen4-35B-A3B-PLE-IQ4_NL.gguf \
  --mtp /models/Qwen4-35B-A3B-MTP.strata --spec auto \
  --ctx 65536 --kv int8 --graph 1 --serve
```

---

## 10. 1000x+ 掛け算マルチ LoRA シナジーアーキテクチャ（Track 10）

単体アダプタ（無最適化）に対して **1000x+ の掛け算効果**（`capability_coverage × orthogonality_gain × vram_compression × kernel_fusion_gain × mtp_synergy`）を引き出すための統合アーキテクチャです。

### 10.1 6 アダプタ / 5 Hugging Face リポジトリ完全対応表（`Japanese-Fix` + `omp-v3` + 4 `+α` リポジトリ）

| 役割 / ID | Hugging Face リポジトリ | 既定ファイル | FP16 / Q8_0 VRAM | 主な強み |
| --- | --- | --- | ---: | --- |
| **Japanese-Fix**<br>(`japanese_fix`) | [`OS-Software/Qwen4-35B-A3B-Japanese-Fix-LoRA`](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Japanese-Fix-LoRA) | `Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf` | `~240 MiB` / `~127.5 MiB` | 日本語語彙・文体・敬体補正（全40層ベース） |
| **omp-v3**<br>(`omp_v3`) | [`wolfiesch/Qwen4-35B-A3B-omp-v3-lora`](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora) | `Qwen4-35B-A3B-omp-v3-lora-f16.gguf` | `~48 MiB` / `~25.5 MiB` | 推論・指示追従（GDN `attn_qkv_gate` 共有 `A` 行列最適化） |
| **Swiftfly 2.0**<br>(`swiftfly_2_0`) | [`ponzles/Swiftfly-2.0-Qwen4-35B-A3B-LoRA-GGUF`](https://huggingface.co/ponzles/Swiftfly-2.0-Qwen4-35B-A3B-LoRA-GGUF) | `Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf` | `~43 MiB` / `~22.8 MiB` | 高速チャット応答 & Dense Trunk 推論強化 |
| **STEM RFT v4**<br>(`stem_rft_v4`) | [`changgunbao/Qwen4-35B-A3B-STEM-LoRA`](https://huggingface.co/changgunbao/Qwen4-35B-A3B-STEM-LoRA) | `qwen4_stem_rft_v4.gguf` | `~1 MiB` / `~0.5 MiB` | `blk.11/15/19` 理系・数学補強（Vision 時は `0.0` でゼロ負荷） |
| **CoT Compress RFT**<br>(`cot_compress_rft`) | [`changgunbao/Qwen4-35B-A3B-STEM-LoRA`](https://huggingface.co/changgunbao/Qwen4-35B-A3B-STEM-LoRA) | `qwen4_cot_compress_rft.gguf` | `~2 MiB` / `~1.1 MiB` | `<think>` 思考トークン圧縮・レイテンシ短縮 |
| **Pi Coding Agent**<br>(`pi_coding_070`) | [`AtomicChat/Qwen4-35B-A3B-Pi-LoRA`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Pi-LoRA) | `Qwen4-35B-A3B-Pi-LoRA-f16.gguf` | `~48 MiB` / `~25.5 MiB` | コーディング・ツール呼出・エージェント対話強化 |
| **OpenUncensored r2**<br>(`uncensored_r2`) | [`OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA) | `Qwen4-35B-A3B-Uncensored-LoRA.gguf` | `~138 MiB` / `~73.3 MiB` | 表現制約の緩和（`0.35–0.5` 推奨） |

### 10.2 TIES / DARE / Gram-Schmidt 直交マージ & `Q8_0` ~47% VRAM 圧縮

`scripts/mix_lora_merge.py` は単なる単純加算（`additive`）だけでなく、アダプタ間の干渉を排除する合成手法と **`Q8_0` 量子化出力** を備えています。

- **Gram-Schmidt 直交射影（`--method orthogonal`）**: 先行アダプタと平行な方向成分を除去し、複数 Dense Trunk アダプタ（`omp-v3` + `Swiftfly 2.0` + `Pi Coding`）の過ステアリングを防止。
- **TIES-Merging（`--method ties --ties-density 0.5`）**: 上位マグニチュードのデルタのみ残して符号多数決で衝突を解消。
- **DARE（`--method dare`）**: ランダムドロップ＋再スケーリングによる疎合成。
- **`Q8_0` 圧縮（`--out-dtype q8_0`）**: 32 要素ブロックあたり `34 bytes`（FP16 は `64 bytes`、比率 `34/64 = 0.53125`）で保存し、**VRAM 消費を約 46.9%（~47%）削減**。全 7 種フルスタックでも `~521 MiB → ~277 MiB` へ圧縮可能。
- **干渉診断（`synergy-matrix`）**: ペアごとのコサイン類似度・干渉スコア・直交推奨倍率を事前算出。

```bash
# 1) 干渉マトリクスと直交推奨倍率を確認
python3 scripts/mix_lora_merge.py synergy-matrix \
  /models/loras/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf@1.0 \
  /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.8 \
  /models/loras/Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf@0.7 \
  /models/loras/Qwen4-35B-A3B-Pi-LoRA-f16.gguf@0.5

# 2) Gram-Schmidt 直交マージ + Q8_0 (~47% VRAM 圧縮) で 1 本へ統合
python3 scripts/mix_lora_merge.py merge \
  /models/loras/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf@1.0 \
  /models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.8 \
  /models/loras/Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf@0.7 \
  --method orthogonal --out-dtype q8_0 \
  -o /models/loras/qwen4-orthogonal-merged-q8_0.gguf --json
```

### 10.3 Fused LDS Batch GEMV & ゼロオーバーヘッド・ランタイムディスパッチ

`engine/src/mix/mix_main.cpp` と `engine/src/mix/mix_mtp_drafter.hpp` では、複数 LoRA 同時適用時の GPU カーネル起動コストとミュート時負荷を最小化しています。

- **Fused LDS Batch GEMV & 共有 `A` ペアカーネル**: `mix_dense_lora_add_f16_f32` / `mix_dense_lora_pair_shared_a_add_f16_f32` により、`A x` 中間結果を LDS（`d_layer_lora_z`）で再利用して `gdn_qkv` と `gdn_z` を 1 カーネルで加算。
- **ゼロスケール完全スキップ（`scale == 0.0f`）**: Verify / Decode / Prefill / MoE `moe_down` / `lm_head` および `MixMtpDrafter::add_lora`・`apply_loras` の全ディスパッチ経路で `scale == 0.0f` を即時スキップ。Prefill の `p_slot_eid` H2D 転送や融合 SwiGLU+FWHT 判定も `has_active_lora()` で制御するため、ミュート中のアダプタは **GPU 計算オーバーヘッドゼロ**。
- **レイヤーマスキング（`LORA_LAYER_MASK <idx> <start_layer> <end_layer> <scale>`）**: 特定層区間（例：`blk.11..19`）のみ倍率を動的に切り替え、対象と MTP の HIP Graph を安全に無効化・再キャプチャ。

### 10.4 タスク連動ダイナミック・オートルーティング（`/v1/loras/route` & `/v1/loras/telemetry`）

`terminal/serve` HTTP API および Desktop UI（`Rx7800XtMixDesktopBar` の **Auto-Router** トグル & タスク別クイックルートボタン）は、リクエストの性質に応じてロード済み LoRA 倍率を自動調整します。

- **`POST /v1/loras/route`**: タスク意図（`vision` / `coding` / `stem` / `japanese` / `full_synergy`）および画像添付有無（`has_images`）を受け取り、`LORA_SCALE` 経由で非同期に再ロードなしで倍率を最適化（例：`Vision Safe` では `stem_rft_v4` を `0.0` にミュート）。
- **`GET /v1/loras/telemetry`**: 現在のアクティブ LoRA 数（`lora_active`）、VRAM ヘッドルーム、シナジー倍率、各アダプタの有効倍率を JSON で返却。

### 10.5 KLD-Pareto スイープ（`scripts/bench_mix_lora.py`）

`scripts/bench_mix_lora.py` の `compute_kld_pareto_frontier()` により、ベースモデル（`ΔKLD = 0.0`、既定 OFF 不変条件）に対するロジット KL ダイバージェンス（`kld_warn_threshold = 0.15` nats）とスループット・能力スコアの **Pareto フロンティア** を自動探索し、品質劣化を抑えつつ最大の掛け算シナジーを得る倍率組み合わせを選定できます。

- **必須不変条件**: `0-SSD`（`STRATA_DRIVE_TEMP` 未設定）、`STRATA_HC_Q8=0`、`STRATA_KV_FP8=0`、LoRA 無効時（または `scale=0.0`）は **`ΔKLD = 0.0`** を厳密維持。
