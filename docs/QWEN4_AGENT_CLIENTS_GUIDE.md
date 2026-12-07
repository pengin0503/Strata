# Qwen4-35B-A3B ローカルコーディングエージェント連携ガイド（RX 7800 XT / Linux ROCm）

`tools/SERVE-RX7800XT-LINUX.sh` で起動した Strata OpenAI 互換サーバー（デフォルト: `http://127.0.0.1:8080/v1`）を、各種ローカルコーディングエージェント・チャット UI から即座に使うための設定集です。

- **対象環境**: RX 7800 XT（`gfx1101`, 16 GiB VRAM）+ Ryzen 7 9700X + 32 GB DDR5 / Ubuntu 24.04.5 LTS + ROCm 10.2.0
- **対象モデル**: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`（`IQ3_XXS`）+ `Q5_1` PLE
- **サーバー起動（デフォルト `256k-coding`）**:
  ```bash
  ./tools/SERVE-RX7800XT-LINUX.sh --profile 256k-coding
  # 設定確認のみ行う場合:
  ./tools/SERVE-RX7800XT-LINUX.sh --profile 256k-coding --dry-run
  ```
- **Model ID**: `GET http://127.0.0.1:8080/v1/models` で確認可能（ランチャー生成名: `Qwen4-35B-A3B-RX7800XT-Linux-<profile>`）。API キーはローカル接続のため任意のダミー文字列（例: `strata-local`）を指定します。

---

## 1. 推奨サンプリングパラメータ（Qwen4-35B-A3B）

Strata 側で思考フェーズと回答フェーズの温度を分離（`--think-temp 0.9 --answer-temp 0.6`）しているため、クライアント側では反復抑制ペナルティを無効化し、低確率トークンのみを安全にカットする設定を推奨します。

| パラメータ | 推奨値 | 設定場所 | 意図・注意点 |
| :--- | :--- | :--- | :--- |
| `presence_penalty` | `0.0` | クライアント | **必須**。0 より大きくすると日本語チャット（特に `ja-kit` native head 使用時）や長文コードで語彙崩れ・異常停止を誘発 |
| `top_k` | `20` | クライアント | `<= 40` を維持。`ja-kit` 併用時のノイズトークン抑制にも有効 |
| `min_p` | `0.05` | クライアント | 低確率テールを動的に切り落とし、思考の破綻を防止（最低 `0.01` 以上） |
| `top_p` | `0.95` | クライアント | `min_p` と併用する標準的な核サンプリング上限 |
| `--think-temp` / `--answer-temp` | `0.9` / `0.6` | サーバー（自動） | `256k-coding` / `japanese-chat` / `512k-zero-ssd` でランチャーが自動付与。クライアント側 `temperature` は `0.6` に揃える |

---

## 2. クライアント別コピペ設定

### 2.1 Cline / Roo Code（VS Code 拡張）

`256k-coding` プロファイル（コンテキスト `262144`）で起動した Strata に **OpenAI Compatible** として接続します。

1. サーバー起動:
   ```bash
   ./tools/SERVE-RX7800XT-LINUX.sh --profile 256k-coding --host 127.0.0.1 --port 8080
   ```
2. Cline / Roo Code の設定画面で **API Provider: `OpenAI Compatible`** を選び、以下を入力（または設定 JSON に反映）します。

```json
{
  "apiProvider": "openai",
  "openAiBaseUrl": "http://127.0.0.1:8080/v1",
  "openAiApiKey": "strata-local",
  "openAiModelId": "Qwen4-35B-A3B-RX7800XT-Linux-256k-coding",
  "openAiCustomModelInfo": {
    "maxTokens": 16384,
    "contextWindow": 262144,
    "supportsImages": false,
    "supportsPromptCache": true,
    "inputPrice": 0,
    "outputPrice": 0,
    "temperature": 0.6
  }
}
```

> **補足**: Roo Code のモデル詳細設定でカスタムボディ（`extra_body` 等）を指定できる場合は、`presence_penalty: 0.0`, `top_k: 20`, `min_p: 0.05`, `top_p: 0.95` を併せて指定してください。

---

### 2.2 Continue.dev（`~/.continue/config.yaml`）

VS Code の Continue サイドバー（⚙️ → Open Config）から `~/.continue/config.yaml` に貼り付けます。

```yaml
name: Strata RX7800XT Local
version: 1.0.0
schema: v1

models:
  - name: Qwen4-35B-A3B (256k-coding)
    provider: openai
    model: Qwen4-35B-A3B-RX7800XT-Linux-256k-coding
    apiBase: http://127.0.0.1:8080/v1
    apiKey: strata-local
    roles:
      - chat
      - edit
      - apply
    capabilities:
      - tool_use
    defaultCompletionOptions:
      contextLength: 262144
      maxTokens: 16384
      temperature: 0.6
      topP: 0.95
      topK: 20
      presencePenalty: 0.0
    requestOptions:
      timeout: 300000
      extraBodyProperties:
        min_p: 0.05
        top_k: 20
        presence_penalty: 0.0
```

---

### 2.3 Open WebUI（`japanese-chat` プロファイル）

日本語チャット用途では `japanese-chat` プロファイル（任意で `--native-head` / `--script-ban` 付き）を使用します。

1. サーバー起動（Docker コンテナの `host.docker.internal` から接続する場合は `--host 0.0.0.0` を指定。外部公開しないようローカルファイアウォールで `8080/tcp` を保護してください）:
   ```bash
   ./tools/SERVE-RX7800XT-LINUX.sh --profile japanese-chat \
     --host 0.0.0.0 --port 8080 \
     --native-head /models/Qwen4-35B-A3B-ja-kit/strata/output-head-ja-cond-a20-q6_k.gguf \
     --script-ban /models/Qwen4-35B-A3B-ja-kit/script_ban.txt
   ```
2. Open WebUI 起動（Docker）:
   ```bash
   docker run -d \
     --name open-webui \
     -p 3000:8080 \
     --add-host=host.docker.internal:host-gateway \
     -e OPENAI_API_BASE_URL=http://host.docker.internal:8080/v1 \
     -e OPENAI_API_KEY=strata-local \
     -e ENABLE_OLLAMA_API=false \
     -v open-webui:/app/backend/data \
     --restart unless-stopped \
     ghcr.io/open-webui/open-webui:main
   ```
   > **Linux Docker で `--host 127.0.0.1` のまま接続したい場合**: `-p 3000:8080` と `--add-host` の代わりに `--network host` を使い、`-e OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1`（Open WebUI は `http://127.0.0.1:8080` とポート競合するため `-e PORT=3000` も併用）を指定できます。
3. Open WebUI のモデル設定（詳細パラメータ）で以下を設定:
   - `temperature`: `0.6` / `top_p`: `0.95` / `top_k`: `20` / `min_p`: `0.05` / `presence_penalty`: `0.0`

---

### 2.4 curl & Python `openai` SDK スモークテスト

#### curl（モデル一覧 & 疎通確認）

```bash
# 1. エンドポイント・モデル確認
curl -s http://127.0.0.1:8080/v1/models | python3 -m json.tool

# 2. 推奨サンプリングパラメータでの生成テスト
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer strata-local" \
  -d '{
    "model": "Qwen4-35B-A3B-RX7800XT-Linux-256k-coding",
    "messages": [
      {"role": "user", "content": "Pythonでフィボナッチ数列を返す簡潔な関数を書いてください。"}
    ],
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.05,
    "presence_penalty": 0.0,
    "max_tokens": 512
  }' | python3 -m json.tool
```

#### Python `openai` SDK（`pip install openai`）

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="strata-local",
)

resp = client.chat.completions.create(
    model="Qwen4-35B-A3B-RX7800XT-Linux-256k-coding",
    messages=[
        {"role": "user", "content": "Strataサーバーの接続確認です。一言で応答してください。"}
    ],
    temperature=0.6,
    top_p=0.95,
    presence_penalty=0.0,
    max_tokens=256,
    extra_body={
        "top_k": 20,
        "min_p": 0.05,
    },
)

print(resp.choices[0].message.content)
```

---

## 3. プロファイル早見表 & 0-SSD VRAM / RAM ガードレール

### プロファイル切り替え一覧

位置引数または `--profile <name>` で切り替えられます（例: `./tools/SERVE-RX7800XT-LINUX.sh 512k-zero-ssd`）。

| プロファイル | 最大コンテキスト | KV 設定 | PLE I/O | 温度 / Spec | 主な用途・特徴 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`256k-coding`**（既定） | `262144` (256K) | `k8v4` + `--kv-grow` | `ram`（0-SSD） | `--think-temp 0.9` / `--answer-temp 0.6` / `--spec 3` | 日常コーディング最優先。Wave S/T/U 全有効、VRAM 高速運用 |
| **`japanese-chat`** | `262144` (256K) | `k8v4` + `--kv-grow` | `ram`（0-SSD） | `--think-temp 0.9` / `--answer-temp 0.6` / `--spec 3` | `256k-coding` ベース。`--native-head`（`--stream-token --native-head-gguf`）と `--script-ban` で日本語品質を強化 |
| **`512k-zero-ssd`** | `524288` (512K) | `k8v4` + `--kv-resident 32768` + Host-RAM KV Offload | `ram`（0-SSD） | `--think-temp 0.9` / `--answer-temp 0.6` / `--spec 3` | 超長文リポジトリ読込向け。Host RAM `20.30 GiB / 32 GB` 内で厳格 0-SSD を維持 |
| **`baseline`** | `32768` (32K) | `int8` + `--kv-grow` | `direct` | 既定（OFF） | 検証用リファレンス（全 opt-in 無効、`Delta-KLD = 0.0`）。`--native-head`/`--script-ban`/`--lora` は無視 |

### 0-SSD VRAM / RAM ガードレール（`SERVE-RX7800XT-LINUX.sh` 自動適用）

- **VRAM 上限保護（16 GiB RX 7800 XT）**:
  - `STRATA_HIP_SAFE_CAP_MIB=15616` / `--vram-reserve-mib 512` / `STRATA_PF_VRAM_CAP_MIB=2048` により OOM やデスクトップ描画崩れを防止。
  - `--expert-cache auto --expert-cache-per-layer` で残余 VRAM に合わせてエキスパートキャッシュを自動調整。
- **厳格 0-SSD & Host RAM 保護（32 GB DDR5）**:
  - `STRATA_STRICT_ZERO_SSD=1`・`STRATA_PLE_RAM_NOPIN=1`・`STRATA_LINUX_PLE_MLOCK=1`・`STRATA_SSD_KEEPALIVE=0`・`STRATA_ARENA_RAM_FALLBACK=0`・`STRATA_PLE_AUTO_RAM=0` により、推論中の SSD フォールバック I/O を完全に遮断。
  - `512k-zero-ssd` 使用時は Host RAM を約 `20.30 GiB` 消費するため、スワップ発生を避ける目的で大量タブのブラウザや不要なコンテナは事前に閉じておくことを推奨。
- **OS 前提条件 & ROCm 環境衛生**:
  - `STRATA_LINUX_PLE_MLOCK=1` のため `ulimit -l unlimited`（`/etc/security/limits.conf` で `memlock unlimited`）と、ユーザーの `render` / `video` グループ所属（`/dev/kfd` 読み取り権限）を推奨。
  - **`GPU_MAX_HW_QUEUES`**（`=1` で 16K prefill が -38% 劣化、`=6` でハング）および **`HSA_OVERRIDE_GFX_VERSION`**（ROCm 10.2.0 ネイティブ `gfx1101` を阻害）は **絶対に手動設定しないこと**（ランチャーが起動時に自動で `unset` します）。
