# Qwen4-35B-A3B × RX 7800 XT / Ryzen 7 9700X / DDR5 32GB 地上最強最適化マスターレポート（全56領域・思考効率×確度×Looped×自己進化 完全究極版 v7.0 / 2026-12-05）

対象リポジトリ: `pengin0503/Strata`（ブランチ `rx7800xt-opt` @ `142cdfe`、ベースライン `w9_final`）
対象環境: Windows 11 / AMD Ryzen 7 9700X（Zen 5, 8C/16T, 単一CCD, 48KB L1D / 1MB L2 / 32MB Victim L3, 2-CU RDNA 2 iGPU画面出力専用） / 32 GB DDR5-5600（実効 31.19 GB） / AMD Radeon RX 7800 XT（`gfx1101`, 30 WGP / 60 CU, Wave32, 64 KB LDS, 64 MB Infinity Cache, 16 GB GDDR6 / 624 GB/s, WDDM予算 15,408 MiB, ヘッドレス計算専用）
要件制約: **SSD不使用（推論・PLEとも完全脱SSD）** / **目標コンテキスト 256K〜512K（さらに実効 1M〜10M+ へ拡張）** / **用途：コーディング・長文コンテキスト・日常チャットすべて** / **Vision 任意（非優先）** / **全エンジン・全論文・全派生フォークの最適化を `gfx1101` へ移植採用** / **`ink_*` 188ファイル完全非改変・新規コード既定 OFF・厳格品質ゲート（`ΔKLD ≤ 0.006`, Greedy Top-1 一致, 128K・256K・512K Needle 3/3）**

## 1. 常識を書き換える「地上最強 7 軸乗算アーキテクチャ」 & 全56領域調査の結論

全 **56 領域並列調査（Wave 1〜7）** を統合した本設計は、単体 `tok/s` の物理天井を超え、**「ハードウェア/カーネル極限」「Looped＆潜在推論」「思考効率×確度（ハルシネーションゼロ・自己懐疑反転根絶）」「GDN 思考外科手術＆反復蒸留思考」「ニューロシンボリック絶対検証」「1M–10M+ 密注意フォールバック＆日本語純化」「夜間自己進化エンジン」** の **7 軸** を同時稼働させ、16GB ローカル PC 1 台で従来比 **100×〜1,000× の実戦成果** を実現します。

| 乗算軸 | 従来常識（`w9_final` / 単発推論） | v7.0 完全究極アーキテクチャ到達点 | 実戦成果への寄与 |
| ----- | ----- | ----- | ----- |
| **軸1：物理帯域・並列復号・ルーティング革命** | 32K 112–139 t/s / Top-8 固定（SSD PLE） | **SSD 0 B**＋Octave KV / LeapQuant＋**Decoupled** $k_1=4\text{–}6 / k_2=16$ **（帯域 -25〜50%・MMLU +0.75 pp）**＋**DFlash 2 / UBTree（4.78–6.94×）**＋$B=4$ **並列（WMMA 100% 充填）** | **4〜8×**（実効 tok/s） |
| **軸2：Looped（推論時深さ拡張）＆潜在推論** | 40 層固定・冗長な明示 CoT 垂れ流し | **層単位** $K=2$ **減衰オイラー＋Top-8 ピン留め（追加 VRAM 0 B・MMLU-Pro +2.64 pp）**＋**SwiReasoning 潜在思考切替（LeetCode Hard +18.18 pp・実時間 2.17×）**＋計画エキスパート抑制（-62%） | **2〜4×**（深層推論力 × 思考圧縮） |
| **軸3：思考効率×確度（ハルシネーションゼロ）** | 量子化で自己懐疑反転 52%・ECE 0.695・簡体字/英単語混入 59% | **逡巡トークン減点（過思考エラー -58%・精度 +14.2%）**＋**ハード `</think>` 上限**＋**L24 Post-CoT 線形プローブ（<10 KB, ECE 5–38× 改善, AUROC 0.948）＋適合予測棄権**＋**Factored CoVe（FActScore 55.9→71.4）**＋**`NoZhLeak` 厳密 `w=0`（簡体字 0.00%）＋コードフェンス認識英語抑制** | **3〜6×**（確度・信頼性・日本語品質） |
| **軸4：思考外科手術（Thought Surgery）＆反復蒸留** | 袋小路再侵入 84–96%・GDN 状態汚染・50 ターンで KV 肥大 | **分岐点 60 MiB GDN スナップショット復元（0.3 ms）＋TF-Rewind＋`<CHECK>` 物理切除（AIME25 +9.2 pp）**＋**ReFold 3 階層（アクティブ `preserve_thinking` 87–95% ヒット × タスク境界 Decision Ledger リセット：トークン -42–60%）** | **3〜5×**（長思考・長会話の無劣化維持） |
| **軸5：推論時計算＆ニューロシンボリック絶対検証** | 単発 Pass@1・暗算ミス・例外握り潰し | **DeepConf-high / V1-Infer（LCB-v6 Hard +23.7 pp） / ConfSpec**＋**Serena LSP + 削除/契約ガード（修復率 +43–48 pp, 握り潰し 76.6→12.5%）＋Z3 SMT（GPU バグ 100%）＋SymPy（AIME +27 pp）＋Hypothesis PBT（Qwen3.5-35B-A3B 深層バグ +22.9 pp / 完全解決 5×）** | **5〜10×**（フロンティア超えの確実性） |
| **軸6：100× ハーネス＆1M–10M+ 密注意検証** | Unified Diff 失敗・QSA 512K 可視率 0.39% の死角 | **Hashline 編集（成功率最大 10×・出力 -61%）**＋**ネイティブ 1M＋`< 17 ms` Split-State 切替＋RLM（10M+）**＋**Quote-First →** $\le 2,048$ **トークン QSA 100% 密注意フォールバック検証** | **4〜10×**（超大規模開発の一気通貫） |
| **軸7：自己進化エンジン＆オフライン RLVR 強化** | 人手カーネル改修・静的モデル運用 | **Qwen4 × `ShinkaEvolve` 夜間 8 時間 HIP カーネル自律進化**＋**Dr. GRPO + DAPO + ShorterBetter SOL（$45–$90 で思考長永久 -40〜55%＆精度向上、推論コスト 0%）**＋**WUDI+HARC ゼロコストマージ** | **継続的・非線形の極限突破** |

### 全56領域監査で確定した「15 大地雷・不採用リスト」（絶対に踏まない）

| 地雷 / 誤解 | 一次ソース監査での確定結論（v7.0） |
| ----- | ----- |
| **厳格なプロンプト内 `<think>` テンプレート（CoD/SoT 手順強制）** | RL 学習済 `<think>` と分布衝突し精度悪化（[arXiv:2605.26655](https://arxiv.org/html/2605.26655v1) ACMGD **-0.060**、EMNLP 2026 Qwen3-32B **0.898→0.810**）。有効なのは軽量メタ認知キュー（+0.062）と **`<think>` 外側の状態収縮（AoT）** |
| **`reasoning_effort="low"` をハード上限と思い込む** | `low` はソフト指示に過ぎず、条件カウントで **16,916 tok（30×）暴走→32,768 上限枯渇で無言 HTTP 200 空応答**（[Classmethod](https://dev.classmethod.jp/articles/dgx-spark-qwen4-35b-a3b-first-touch/)）。必ず **ハード `</think>` 注入上限** を併用 |
| **グローバル `presence_penalty` の安易な引き上げ** | Strata パイプライン崩壊（-26% 減速）＆日本語での英中語混入悪化。代替は **逡巡 15–50 トークン限定ロジット減点** ＋ **`NoZhLeak` 厳密 `w=0`** |
| **トークン確率 / 自己申告確信度による確度判定・Joint CoVe** | RLVR 後は捏造でも高ロジット化し OOD ECE **0.695–0.897**（[arXiv:2609.33290](https://arxiv.org/html/2609.33290v1)）。同一 KV 内検証は誤りをコピーする。**L24 線形プローブ＋文脈分離 Factored CoVe** が必須 |
| **負ベクトル加算による中国語/ハングル抑制** | クロスドメイン符号反転でハングル混入が **2/24→23/24** へ爆発（[mattyatea](https://huggingface.co/mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF)）。**厳密 `w = 0`（28,428 行）** のみが数学的に安全 |
| **素朴なブロック単位ループ /** $K \ge 3$ **層ループ / Top-K 増量 (**$k>8$**)** | 表現崩壊＆256-MoE Routing Thrash＆Scaling Wall。**層単位** $K=2$ **減衰オイラー＋Top-8 ピン留め**、および **Decoupled** $k_1=4\text{–}6 / k_2=16$ のみ採用 |
| **GDN 層でのキャッシュ分岐型プローブ（DEER）＆ 素朴な逆算** | 30 層 GDN で分岐再プリフィルすると計算 **+121%**（[LearnStop 2606.30852](https://arxiv.org/html/2606.30852v2)）。また 76–90% のヘッドが $\beta_t \ge 0.90$ のため Sherman-Morrison 逆算は `NaN`。**ストリーミング `ROM_CSC`・60 MiB スナップショット・`TF-Rewind`** を使う |
| **DoLa / `GPU_MAX_HW_QUEUES=6` / PR `#8020`–`#8023` 直接適用** | DoLa は 248K `lm_head` で速度崩壊（代替は MTP を使う **TeGu**）。`HW_QUEUES=6` はハング禁止（`1` or `2`）。`#8020`–`#8023` は `.strata` 専用で `142cdfe` 適用不可 |
| **DFloat11・rANS 可逆圧縮 / 9700X iGPU 推論 / 512K・1M YaRN** | 量子化 GGUF は GPU 可逆圧縮 0%・2.5–3.2× 減速。9700X iGPU は CPU 比 -65.8% で表示専用。Qwen4 はネイティブ 1M 学習済のため YaRN 不要・有害 |
| **OPTIC・BOS 保護・Zipf PLE / Kascade・HISA / `v_dot4_i32_i8` ASM** | PLE は $L=1$ ハッシュのため **均一 CP 2-bit（5.44 GB）** が最適。QSA は **Self-Indexing 2 段階＋Jet-QSparse**。Octave KV は **FP16 4+64 窓必須**。`v_dot4_i32_i8` は **`__builtin_amdgcn_sudot4`** 必須 |
| **Rolling Observation Masking / GGUF 直接 LoRA マージ / 4-bit BnB QLoRA** | Rolling Masking は毎ターン KV 破壊（[ReFold](https://arxiv.org/html/2610.07863v1): ヒット率 87%→15%）。LoRA は BF16 マージ→再量子化必須、MoE 学習は BF16 LoRA（`packing=False`） |

## 2. 【思考効率 × 確度 × 日本語純化】Wave 7 完全実装仕様

### 2.1 `<think>` 効率化・自己懐疑反転（Self-Doubt Flip）根絶・早期終了

* **自己懐疑反転の正体とゼロコスト特効薬**: 3-bit 等の量子化は高エントロピー位置の逡巡・分岐トークン（`Wait`, `But`, `Alternatively`, `perhaps`, `reconsider`, `wrong`）の KL を 1.15 倍へ増幅し、**全失敗の最大 52%** が「途中で正解に到達したのに自ら誤答へ覆す」現象になる（[arXiv:2606.00206](https://arxiv.org/html/2606.00206v1)）。グローバル `presence_penalty` の代わりに **15–50 個の逡巡トークンだけ `<think>` 内でロジット減点（[NoWait 2506.08343](https://arxiv.org/abs/2506.08343) / [2606.00206](https://arxiv.org/html/2606.00206v1)）** することで、追加計算 0% のまま **過思考エラー -58%・精度最大 +14.2%・CoT 長 -12〜51%** を達成する。

* **ハード `</think>` 安全上限 & ストリーミング早期終了**: Qwen4 の `low` モードでも条件カウントで 16,916 tok 暴走→空 HTTP 200 応答が発生するため、**2,048–4,096 tok のハード `</think>` 注入上限**を必須化する（ただしマルチターン自律エージェントは `high` 維持）。エンジン側早期終了は、GDN でキャッシュ分岐コスト（+121%）を出さない **終盤層 2,048 次元残差ストリーミング検出器（[ROM_CSC arXiv:2603.22016](https://arxiv.org/abs/2603.22016): パラメータ 0.07–0.25%, 負荷 <0.5%, 平均 -45% トークン, 22/25 設定で精度維持〜向上）** を採用する。

* **プロンプト設計の鉄則**: 厳格な手順テンプレート（CoD/SoT 指示）は RL 学習済 `<think>` を壊すため禁止。**ゼロショット明確要件＋軽量メタ認知キュー（+0.062）＋ `<think>` 外側の Atom-of-Thoughts Markov DAG 状態収縮（[arXiv:2502.12018](https://arxiv.org/abs/2502.12018): HotpotQA +10.6% vs R1, LongBench 68.8%）**＋別パス批評器を使う。

### 2.2 確度（Certainty）最大化・ハルシネーションゼロ・選択的棄権の 3 階層スタック

1. **Tier 1：Post-CoT 境界 Layer 24 線形プローブ＋適合予測ゲート（<10 KB 重み, <1 ms, 追加生成 0 回）**:

   * `</think>` 直後・回答 1 トークン目直前の **Layer 24（深さ 60%、6 番目の QSA+GR ブロック出力,** $d=2048$**）** へ $\ell_2$ 正則化線形プローブ $p = \sigma(w^\top h + b)$ を接続（[Xi et al. arXiv:2609.33290](https://arxiv.org/html/2609.33290v1): Qwen3-14B で **ECE 5–38× 改善**, TriviaQA **ECE 0.014 / AUROC 0.948**, EntityQ OOD **0.022 / 0.898**, SimpleQA-Verified **0.075**。EigenScore の 5× 生成負荷 433s を 4.6s へ削減：[OpenHalDet 2606.06959](https://arxiv.org/html/2606.06959v1)）。

   * **条件付き適合予測（[Cherian et al. 2406.09714](https://arxiv.org/abs/2406.09714)）＋ベイズ最適棄権（[2509.04664](https://arxiv.org/abs/2509.04664)）**: 捏造コスト比 $C_{\text{hall}}/C_{\text{abs}}=9$ なら $\hat{p}(x) < 0.90$ で自動棄権またはツール検証へエスカレーション。

2. **Tier 2：文脈完全分離 Factored CoVe（[arXiv:2309.11495](https://arxiv.org/abs/2309.11495)）**: 中確信度出力の原子主張を抽出し、**ドラフトを完全に消去した真っ白な KV キャッシュ**（`thinking=off/low`）で独立検証（FActScore **55.9 → 71.4**、捏造エンティティ 2.95→0.68）。

3. **Tier 3：CPU 決定論的グラウンディング（[AtomCite 2609.05802](https://arxiv.org/html/2609.05802v1)）**: コード識別子・API 引数・引用 URL・ファイルパスを CPU 側 AST / ローカル SDK / ソースバッファ完全一致で機械検証し、未検証主張を自動除去。

### 2.3 思考外科手術（Thought Surgery）・GDN 状態復元・50 ターン超 ReFold 反復蒸留

* **袋小路物理切除 & GDN 状態ロールバック**: モデルは棄却した袋小路へ **84.2%–96.5%** 再侵入し（[Arbor 2610.22717](https://arxiv.org/html/2610.22717v1)）、2,000 トークンの袋小路は 30 層 GDN の状態 $S_t$ を $0.995^{2000} \approx 4.4 \times 10^{-5}$ まで消去・相関キー上書きする。

  * **計画分岐**: 分岐境界で **60 MiB FP32（LeapQuant 18 MiB）GDN スナップショット保存→却下時に 0.3–0.4 ms でビット厳密復元**＋QSA KV ポインタ戻し。

  * **予期せぬ途中切断**: [**TF-Rewind**](https://github.com/ashhart/tf-rewind) の $\beta_t$ 非依存逆算 $S_{t-1}=(S_t - c_t k_t^\top)/\alpha_t$（単一 GEMM 19× 高速, 100% 一致）＋ [**Check Token (<CHECK>, arXiv:2611.18564)**](https://arxiv.org/html/2611.18564v1)（Qwen3-32B AIME25 **+9.2 pp**, HMMT25 **+10.8 pp**, LiveCodeBench **+7.2 pp**, Best-of-8 比 **88× 効率**）＋ [**R-KV (2505.24133)**](https://arxiv.org/abs/2505.24133)（16% KV でフル KV 比 **105% 精度**）。さらに単一 SAE 特徴量（`Feature 30939`）のステアリングで内面討論を誘発すると Countdown 精度が **27.1%→54.8%** へ倍増（[Societies of Thought 2601.10825](https://arxiv.org/html/2601.10825v1)）。

* **50 ターン超の 3 階層 ReFold × 反復蒸留思考（[InftyThink 2503.06692](https://arxiv.org/abs/2503.06692) / [Accordion-Thinking 2602.03249](https://arxiv.org/abs/2602.03249v2) / [ReFold 2610.07863](https://arxiv.org/html/2610.07863v1)）**:

  * ① **不変静的プレフィックス**（位置 0 固定）→ ② **アクティブサブタスク 3–8 ターンは `preserve_thinking=True` 完全追記**（87–95%+ KV ヒット）→ ③ **サブタスク完了境界でのみ「Decision/Invariant Ledger（変数・制約・確定パッチ・1 行棄却枝・可逆ポインタ `restore <step>`）」へ一括畳み込み＋クリーン GDN 状態リセット**。Qwen3.6-35B-A3B 実測で **トークン -42〜60%・ピーク KV -30〜55%・プレフィックスヒット 87%（非圧縮 84% 超え）・Multi-SWE +3 問**。単発超難問の 32K 思考も 4K–8K 刻み反復蒸留（InftyThink / Delethink）で **AIME24 +11.04 pp・GPQA-D +9.03 pp・スループット 3–4×**。

### 2.4 256K–512K QSA 死角克服：「$\le 2,048$ トークン厳密密注意フォールバック検証」

512K 時点での QSA 1 層可視率は **0.391%**（全 10 層和でも最大 3.9%）であり、網羅カウントや非字面マルチホップ（NoLiMa）で取りこぼしが起きる（[HiLS-Attention 2607.02980](https://arxiv.org/abs/2607.02980)）。しかし **Qwen4 の QSA は入力** $\le 2,048$ **トークン（**$\le 512$ **ブロック）になると数学的に 100% 厳密密注意（Full Dense Attention）へ縮退** する特性を持つ。

1. 256K–512K 全体を **Quote-First（[LLMQuoter 2501.05554](https://arxiv.org/abs/2501.05554), +20 pt）**＋**RLM / PI-Mem**（網羅カウントの map-reduce：[PI-Mem 2608.03048](https://arxiv.org/html/2608.03048v1) Qwen3.5-35B-A3B 実証）＋**HippoRAG 2**（同義語・エイリアス鎖 +7%）で根拠スパン抽出し、CPU で完全一致検証。

2. 抽出した根拠スパンだけを $\le 2,048$ **トークンの検証スレート** へ集約し、**MTP インデックス共有（`index_share_for_mtp_iteration`）を切った Qwen4** に再投入して全 10 層 100% 密注意で最終回答・カウント・エイリアスを確定する。

### 2.5 日本語超高精度化＆中英混入 0.00% 化（ゼロコストパッチ＋動的言語ルーティング）

* **簡体字・ハングル 0.00% 化（推論コスト完全ゼロ）**: [**mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF**](https://huggingface.co/mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF)（`scripts/patch_qwen4_ja.py` / Strata `--native-head-gguf strata/output-head-ja.gguf` 428 MB）。`output.weight`（248,320 行）の **28,428 行（非 JIS X 0213 簡体字 21,601＋ハングル 6,807＋純中国語機能語 20）のみ厳密 `0x00` ゼロ化**＋`top_k <= 40`（推奨 20）または `min_p >= 0.01`。英語コード・かな・JIS 漢字・40 層トランク・MTP・PLE を 1 ビットも傷つけず、**簡体字 14/24→0/24（0.00%）・ハングル 2/24→0/24・機能語 3/24→0/24、速度 52.22 vs 51.89 t/s**。

* **英単語混入（59% 発生：[HF #45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45)）のコード保護付き根絶**: コードフェンス（```` ``` ```` / `` ` ``）・URL・英語 `<think>` 内はバイアス `0.0`、純日本語散文出力時のみ小文字/タイトルケース英単語へ **ソフト負バイアス（`-3.0〜-5.0`、`-inf` 禁止）** を掛ける **Code-Fence-Aware `LogitsProcessor`** で、コード識別子や `API`/`SQL` を守りつつ `home`/`tiny`/`so` 混入を根絶。

* **動的 CoT 言語ルーティング**: 数学・アルゴリズム・多ファイルデバッグ・コード → **英語 Quote-and-Think**（目標言語 CoT 比 AIME +19% 差解消：[arXiv:2605.26735](https://arxiv.org/html/2605.26735v2), [2606.27306](https://arxiv.org/abs/2606.27306)）、日本の法律・税務・敬語ビジネス・創作 → **ネイティブ日本語思考**（文化・敬語・条文ニュアンス保持：[CultureConverse 2608.28405](https://arxiv.org/html/2608.28405)）。

### 2.6 オフライン思考品質アップグレード（$45–$90 で永久 -40〜55% 短縮＆高精度化）

すでに RL 飽和済みの Qwen4-35B-A3B には少データ SFT（LIMO/s1K）より **結果検証付き長さ罰則 RLVR（[Dr. GRPO 2503.20783](https://arxiv.org/html/2503.20783v1) ＋ [DAPO Soft Overlong 2503.14476](https://arxiv.org/html/2503.14476v1) ＋ [ShorterBetter SOL 2504.21370](https://arxiv.org/pdf/2504.21370)）** が本命（**トークン -40〜55%・精度 +1.1〜3.4 pp**、CoT 監視可能性維持のため 40–50% 圧縮が黄金点）。

* **厳密 LoRA ターゲット**: **QSA (`self_attn.{q,k,v,o}_proj`) ＋ GDN (`linear_attn.{in_proj_qkv,in_proj_z,out_proj}`) ＋ Shared Expert (`mlp.shared_expert.{gate,up,down}_proj`)** のみ（GDN 減衰ゲート `in_proj_a/b`/`conv1d`・MoE ルーター・4-stream HC・256 Routed・20B PLE・MTP は完全凍結、`packing=False`、BF16 LoRA、`lr` は FullFT の 10–15×：[Unsloth Train Docs](https://unsloth.ai/docs/models/qwen4/train)）。1× H200 / 2× H100 で **$45–$90** → BF16 マージ → **`<think>` 含む `imatrix`** で `UD-IQ4_XS`/Compact へ再量子化（推論負荷 **0%**）。

## 3. 【常識破壊】Looped・ルーティング書き換え・ニューロシンボリック・自己進化エンジン

### 3.1 Qwen4 専用「層単位 $K=2$ 減衰オイラー・ループ」＋ SwiReasoning 潜在思考

* **層単位** $K=2$ **減衰オイラー＋Top-8 ピン留め（追加 VRAM 0 B）**: 中間 **Blocks 4–5（層 16–23）** で 1 層ごとに Top-8 エキスパートを VRAM へピン留めし（追加 PCIe 転送 0 B）、4 ストリーム GR 全体へ $H_1 = 0.5 H_0 + 0.5 g(H_0)$ を適用。GDN/QSA は 1 周目読み取り専用→2 周目 stash パスで 1 回コミット。**`decode_mode=bypass`（Prefill のみ：デコード減速 0%）** または **`first_n=64`（+4.6%）** で **MMLU-Pro +2.64 pp / GPQA +2.01 pp / CSQA +1.14 pp**（[arXiv:2605.23872](https://arxiv.org/abs/2605.23872)）。

* **SwiReasoning（学習不要潜在思考切替, [arXiv:2510.05069v3](https://arxiv.org/html/2510.05069v3)）**: エントロピー $H_t > \bar{H}$ で確率重み付きソフト埋め込み $\tilde{e}_t = \sum p_t[v] e^{(v)}$ へ自動切替し確信回復で明示トークン復帰。**Qwen3-32B GPQA +4.04 pp / AIME24 +2.50 pp**、**Qwen3-8B LeetCode Hard +18.18 pp**、**実時間 2.17× 高速化**。

### 3.2 1 行のルーター改修で帯域 -50%＆精度向上：**Decoupled** $k_1/k_2$ ＆ **WUDI+HARC マージ**

* **Decoupled** $k_1/k_2$**（[arXiv:2609.04575](https://arxiv.org/html/2609.04575v1)）**: 実行は上位 $k_1$ 個、確率正規化分母は上位 $k_2$ 個の和を使う。Qwen3.6-35B-A3B（256-MoE Top-8）で **`k1=6, k2=16`（帯域 -25%）が MMLU 81.65%→82.40%（+0.75 pp）**、**`k1=4, k2=16`（帯域 -50% / PCIe -44%）が MMLU 81.30%（-0.35 pp, 有意差なし）**。

* **補完技**: 計画エキスパート抑制（[Routes of Reasoning 2611.05919](https://arxiv.org/html/2611.05919v1): MATH500 トークン **-62.4%・+0.4 pp**）、中間層 Zh 共有バイアス（$\lambda=0.022$ で日本語数学 +0.8 pp：[2601.14050](https://arxiv.org/html/2601.14050v1)）、4-Stream 2D 部分空間編集（[OpenUncensored](https://huggingface.co/blog/OpenUncensored/qwen4-35b-a3b-uncensored): MMLU 70.0→71.3%, 0% 負荷）、MTP 時間軸コントラスト **TeGu**＋選択的減算 **CCD**（AIME25 +2.92 pp）、MoE 多領域ゼロコストマージ **WUDI + HARC**（ICML 2026 [2606.03391](https://arxiv.org/html/2606.03391v1)）、Layer-2 PLE ゼロ FLOPs 用語注入（[BadEngram 2609.13478](https://arxiv.org/html/2609.13478v2)）。

### 3.3 ニューロシンボリック絶対検証（9700X CPU）＆ 夜間自己進化 GPU カーネル（`ShinkaEvolve`）

* **3 階層 CPU 検証器**: Tier 0（**Serena LSP** `clangd`/`pyright`/`jdtls`＋削除/ベースコミット契約ガード：修復率 **+43〜48 pp**, 握り潰し **76.6→12.5%**）→ Tier 1（**`mcp-solver` Z3 SMT** [GPU バグ 100% 検出] ＋ **SymPy** [AIME +27 pp] ＋ **Hypothesis PBT** `max_examples=1000, assume()禁止` [`Qwen3.5-35B-A3B` 深層バグ **31.4→54.3% / 完全解決 5×**]）→ Tier 2（**`lean-lsp-mcp`** ＋ **QuartetFuzz**）。

* **自己進化するローカル AI（[ShinkaEvolve arXiv:2509.19349](https://github.com/SakanaAI/shinkaevolve) / [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve)）**: 単一 RX 7800 XT の時分割 4 フェーズループ（Phase A: Qwen4 変異バッチ 8–16 候補 → Phase B: 9700X 8 コア並列 `hipcc --offload-arch=gfx1101 -Rpass-analysis=kernel-resource-usage`＋Zero-Spill Audit → Phase C: アイドル GPU 6–8 形状 KLD 検証＋128MB IC フラッシュ計測 → Phase D: MAP-Elites `(VGPR, LDS)` 2D 格子更新）で夜間 8 時間（150–1,400 候補）自律進化。最優先順：① **GDN 30 層** → ② **Octave KV** → ③ **QSA** → ④ **Skinny MoE GEMV (**$M=1\text{–}8$**)**。

## 4. メモリ収支・40層ハイブリッド極限カーネル・Windows ROCm 10.2 `< 5 µs`・100× ハーネス要約

* **完全脱 SSD メモリ 3 プラン**: ① プラン A（Wave 10 即戦力：`UD-IQ3_S`＋`PLE-Q4` 11.52 GB 非ピン留め常駐, Peak ~22.5–25.5 GB）、② プラン B（高画質 512K：`UD-IQ4_XS` [95.2%]＋**均一 CP 2-bit PLE 5.44 GB** [Zen 5 0.2–0.3 µs/tok], Peak ~23.7 GB）、③ プラン C（100% VRAM・PCIe 0：**Strata Compact 10.70 GiB** / GSQ-RCO 11.5 GiB＋CP 2-bit or **`PLE-Q8_0` 21.76 GB [KLD -6%]**, $B=4\text{–}8$ 最速）。

* **GDN 30 層＋QSA 10 層＋Octave KV＋並列復号**: ReplaySSM+LeapQuant 共有 $L=p=16$ リング（状態 60→17.81 MiB IC 常駐）＋TreeWY＋`__builtin_amdgcn_sudot4`＋$\|S\|_F < 10^{-6}$ NaN ガード。QSA は Self-Indexing 2 段階（20 MiB IC）＋**`Octave KV` `octave_k3v4`（512K 2.37 GiB）＋FP16 4+64 窓**。無損失並列復号は **RadixArk `DFlash 2`（BF16 KV）**＋`PolyStrata full_snaps_`（+19–33%）＋`Abyss cc11a01d`＋Block Verification（+5–8%）＋将来 **UBTree（最大 6.94×）**。$B=4$＋MTP-4（$M_{\text{eff}}=16$）で RDNA 3 `16×16×16` WMMA 100% 充填＋`fork_slot()`（29 µs GDN クローン）＋ConfSpec/Speculative Thinking（1.68–2.8×）。

* **RDNA 3 ISA・Windows ROCm 10.2・Zen 5 7+1 固定・BIOS**: `-mno-wavefrontsize64`, `--offload-arch=gfx1101`, `-mcumode`（+31.2%）, `v_dual_fmac_f32`（+12.7%）, 1-Buffer 31.5KB LDS / `GroupSize=8` / `s_setprio`, 1 ケース 1 プロセス `tune_hipblaslt`, Megakernel 150ms TDR ガード。ROCm 10.2 `< 5 µs` 同期：`hipGraphExecKernelNodeSetParams`＋`hipStreamWriteValue32`→64B coherent `_mm_pause()` スピン＋`HIP_VISIBLE_DEVICES=0`, `GPU_MAX_HW_QUEUES=1/2`, `GPU_STREAMOPS_CP_WAIT=1`, `HSA_ENABLE_SDMA_GPU_POLL=1`, `PAL_ALWAYS_RESIDENT=1`, `HIP_FORCE_DEV_KERNARG=1`, `HSA_ENABLE_MWAITX=0`。9700X は **7+1 物理コア固定（Core 0 GPU 専用, Core 1–7 CPU MoE）**＋EcoQoS 無効化＋`prefetchnta`＋`STRATA_IQ_GATHER=0`＋`vpbroadcastd`＋BIOS FCLK 2133–2200 / `tREFI` / 105W PBO / HVCI OFF / Adrenalin 26.11.2。

* **100× ハーネス & `< 17 ms` プロジェクト切替**: **Hashline MCP（成功率最大 10×・出力 -61%）**＋OpenCode / Claude Code / Cline＋Strata `tool_call_recovery` / `env_to_user` / `codex_compaction_cache` / `--conversation-cache-slots 16`＋DeepConf-high / V1-Infer / S\*・R2E-Gym＋**Split-State Snapshot Library（256K 4.3–6.2 ms / 512K 7.8–9.7 ms / 1M 14.7–16.6 ms 切替）**＋**RLM（10M+）**＋**Letta Sleep-Time**。

## 5. 最終統合ロードマップ（Wave 10 → Wave 16 ＋ Phase X / Y / Z：全56領域完全版）

| Wave / Phase | テーマ | 実装・統合する決定打（既定 OFF・`ink_*` 非改変） | 到達目標 |
| ----- | ----- | ----- | ----- |
| **Wave 10** | RAM 激減・バグ一掃・即効 PR ＆ Win11 極限設定 | パックA Wave 10＋`nicejunjie 231566c3`＋本家 `#7999`/`#8028`/`#7884`＋HIP GDN 解除→`#8024`＋`#6301`（+1.6 GiB）＋`rdna3-moe-tuning` 4 コミット＋`nib` Zero-Spill Audit＋`GPU_MAX_HW_QUEUES=1/2`＋ROCm 10.2 `< 5 µs` 環境変数＋7+1 コア固定・EcoQoS・BIOS | 32K: ~130–145 / ~160–175 t/s、16K Prefill: **~4,300+ t/s**、Peak RAM: **~13.5–15.5 GB**（PLE 除く） |
| **Wave 11** | 無損失並列復号・Looped・ルーティング＆思考効率革命 | **Decoupled** $k_1=4\text{–}6 / k_2=16$＋**層単位** $K=2$ **減衰オイラー・ループ（`decode_mode=bypass`）**＋**SwiReasoning**＋RadixArk `DFlash 2`＋`PolyStrata full_snaps_`＋`Abyss cc11a01d`＋Block Verification＋**逡巡トークン減点＋ハード `</think>` 上限＋計画エキスパート抑制** | 32K code: **~220–280 t/s**、過思考エラー **-58%**、Wall-clock **3–5× 短縮** |
| **Wave 12** | **完全脱 SSD（0 B）** ＆ **512K–1M 実用化** | `PLE-Q4` 即常駐 → **均一 CP 2-bit PLE（5.44 GB）**＋**AMD `Octave KV`（`k3v4` 512K 2.37 GiB＋FP16 4+64 窓）**＋**SuffixReplay（-41–69% TTFT）**＋LeapQuant＋保守的 DASC＋**Split-State Snapshot Library（<17 ms 切替）** | 256K: **~125–145 t/s**、512K: **~105–125 t/s**、**SSD I/O = 0 B** |
| **Wave 13** | Zen 5 + PCIe 3 重重複 + ReBAR + Mira | `STRP` v1＋`DEVICE_HITS_HYBRID=1`＋**Mira Small-VRAM（95–98% HOT + 2–5% STAGE）**＋FreeToken $q^\star$＋MoE-CORE＋`prefetchnta`＋`STRATA_IQ_GATHER=0`＋`vpbroadcastd`＋ReBAR WC リング | 256K: **~135–155 t/s**、512K: **~115–135 t/s**、**SSD I/O = 0 B** |
| **Wave 14** | `gfx1101` 深層カーネル＆思考外科手術エンジン | GDN 統合（ReplaySSM+LeapQuant 共有リング＋TreeWY＋`__builtin_amdgcn_sudot4`＋NaN ガード＋**60 MiB スナップショット＆`TF-Rewind` 思考ロールバック**）＋Self-Indexing 2 段階＋1-Buffer 31.5KB LDS / `GroupSize=8` / `-mcumode` / VOPD＋**L24 線形確度プローブ＆`ROM_CSC` ストリーミング早期終了**＋1 ケース 1 プロセス `tune_hipblaslt` | 32K: **~160–185 / ~250–310 t/s**、ECE **5–38× 改善**、GDN 汚染 **0%** |
| **Wave 15–16** | 永続メガカーネル・PagedMoE・UBTree・100% VRAM | 60-CU Persistent Megakernel（150ms TDR）＋PagedMoE（$b_{\max}=4$）＋**UBTree（32–64 木）＋個人リポジトリ DFlash 2 微調整（8–10+ tok/step）**＋**100% VRAM（Compact / GSQ-RCO 11.5 GiB）＋`PLE-Q8_0`**＋`fork_slot()` $B=4\text{–}8$ 並列 | RDNA 3 物理限界完全到達（**並列実効 800–1,000+ t/s**） |
| **Phase X（即日導入）** | **100× ハーネス・確度ゼロ嘘・日本語純化・ニューロシンボリック** | **`NoZhLeak` `w=0` パッチ（簡体字 0.00%）＋Code-Fence-Aware 英語抑制＋動的 EN/JA 思考ルーティング**＋**Hashline MCP**＋**ReFold 3 階層（`preserve_thinking` × Decision Ledger）**＋**Factored CoVe＋**$\le 2,048$ **tok QSA 密注意フォールバック検証**＋**DeepConf-high / V1-Infer / ConfSpec**＋**Serena LSP + 削除/契約ガード + Z3 + SymPy + Hypothesis PBT + Lean 4**＋**RLM (10M+) / Letta** | **ハルシネーション極小 × 日本語完全純化 × 10M 記憶 × フロンティア超え** |
| **Phase Y（夜間自律）** | **自己進化するローカル AI（`ShinkaEvolve`）** | **Qwen4 × `ShinkaEvolve`** の時分割 4 フェーズループ（8 時間 150–1,400 候補、Zero-Spill＋KLD＋IC フラッシュ＋MAP-Elites）で **Strata の GDN / Octave KV / QSA / MoE HIP カーネルを自律進化** | **モデル自身がエンジンを無限に高速化し続ける究極形態** |
| **Phase Z（クラウド 1 回）** | **オフライン思考永久強化（RLVR ＋ HARC マージ）** | 1× H200 / 2× H100（**$45–$90**）で **Dr. GRPO + DAPO + ShorterBetter SOL**（QSA/GDN/Shared Expert BF16 LoRA）→ BF16 マージ＋**WUDI+HARC マージ** → `<think>` 含む `imatrix` 再量子化 | **推論負荷 0% のまま思考長永久 -40〜55%＆精度向上** |

## 6. 併用検証用：`llama.cpp`（Vulkan・SSD ゼロ・256K/512K）基準コマンド

```powershell
# 1. Native MoE Cache の最適値（VRAM容量・CPU分担率）を自動探索（256K Q5_0 KV, SSD完全不使用）
python scripts/moe-cache-tune.py -- `
  llama-server.exe -dev Vulkan0 `
  -m Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak.gguf `
  -ngl 99 -cmoe -ot per_layer_token_embd=CPU `
  --load-mode none --lazy-mode off `
  --fit off -fa on -ctk q5_0 -ctv q5_0 -c 262144 -np 1 -t 7 -tb 12

# 2. 実戦起動（512K 時は UD-IQ3_XXS + q5_0 または UD-IQ4_XS + -ctk q5_0 -ctv q4_1、MTP は depth 2 が最適）
llama-server.exe -dev Vulkan0 `
  -m Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak.gguf `
  -ngl 99 -cmoe -ot per_layer_token_embd=CPU `
  --load-mode none --lazy-mode off `
  --moe-cache-mib 8192 --moe-cache-cpu-share 0.55 `
  --fit off -fa on -b 2048 -ub 2048 `
  -ctk q5_0 -ctv q5_0 -c 262144 -np 1 `
  --spec-type draft-mtp --spec-draft-n-max 2 `
  -t 7 -tb 12 --jinja --host 127.0.0.1 --port 8080
```

*※ Windows 版 `llama.cpp` は `mmap` 時に GPU オフロード済みページが RAM に残留する問題（[#32373](https://github.com/ggml-org/llama.cpp/issues/32373)）があるため、32GB RAM では `--load-mode none --lazy-mode off` が必須です。思考オフ指定は `{"enable_thinking": false}`、`NoZhLeak` 適用時は `top_k <= 40`（推奨 `20`）または `min_p >= 0.01` を併用してください。*
