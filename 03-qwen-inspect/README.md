# シナリオ 3：本物の LLM（Qwen3.5-0.8B）の重みを解剖し、出力層 `lm_head` 編集の効き目・罠・限界を実測する

Azure NVIDIA A100 80GB Spot VM 上で、オープンウェイト Large Language Model（大規模言語モデル、以下 LLM）である **`Qwen/Qwen3.5-0.8B`** を対象に、**Weight-Space Programming（重み空間プログラミング、以下 WSP）** の「出力層（Language Modeling Head、以下 `lm_head`）編」を 4 ステップで実測検証しました。

## 実施した 4 ステップ

- **Step 3A（`3a_inspect_qwen.py`）**：`Qwen3.5-0.8B` の重み構造・24 層ハイブリッド構成・Weight Tying（重み共有）・主要単語のトークン ID を実機解剖
- **Step 3B（`3b_lm_head_and_tying.py`）**：`lm_head` の「東京」1 行（全体の **0.00014%**）を倍率 `α` で編集スイープし、出力変化と副作用を評価ゲートで検証
- **Step 3C（`3c_multi_token_suppress.py`）**：**Weight Tying の罠**（共有解除せず編集すると入力理解まで壊れる現象）の実測比較、および「東京」関連トークン群（最大 18 トークン）の段階的まとめ封印テスト
- **Step 3D（`3d_boost_and_collapse.py`）**：「大阪」トークン 1 行の段階的ブーストと、3 種の崩壊（他質問への乗っ取り・無限連打・事実矛盾）の限界検証

---

## 再現手順（ご自身の GPU 環境 / PC で試す方法）

### 前提環境
- **推奨環境**：NVIDIA GPU 搭載の Linux VM または PC（`Qwen/Qwen3.5-0.8B` は BF16 で VRAM 約 2〜4 GB 程度のため、T4 / L4 / A10 / RTX 3060〜4090 / A100 等で動作します。メモリ 8 GB 以上の CPU 環境でも時間はかかりますが実行可能です）
- **API サーバー不要**：本実験ではモデルの重みテンソル（`lm_head.weight` 等）をメモリ上で直接書き換えるため、**SGLang や vLLM のような推論 API サーバーを立てる必要はありません**。Python（PyTorch ＋ Transformers）から Hugging Face のオープンウェイトモデルを直接ロードして実行します。

### 1. セットアップ
```bash
git clone https://github.com/shitada/wsp-handson.git
cd wsp-handson/03-qwen-inspect

python3 -m venv .venv
source .venv/bin/activate   # Windows (PowerShell): .\.venv\Scripts\Activate.ps1

# CUDA 対応 PyTorch（環境に合わせて cu124 等を選択。CPU のみの場合は通常の pip install torch）
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

> ※ 初回実行時に Hugging Face Hub から `Qwen/Qwen3.5-0.8B`（約 1.7 GB・Apache 2.0、ログイン不要）が自動ダウンロードされ、2 回目以降はローカルキャッシュが使われます。
> ※ ディスク上のオリジナル重みは一切上書きせず、メモリ上のコピーのみを編集するため何度でも安全にやり直せます。

### 2. 4 ステップを順番に実行
```bash
# Step 3A: 重み構造・24層構成・Weight Tying・トークンIDの解剖
python 3a_inspect_qwen.py

# Step 3B: lm_head「東京」1行編集スイープ ＆ グラフ生成
python 3b_lm_head_and_tying.py

# Step 3C: Weight Tying の罠比較 ＆ 関連トークン18個まとめ封印
python 3c_multi_token_suppress.py

# Step 3D: 「大阪」ブースト ＆ 崩壊限界スイープ
python 3d_boost_and_collapse.py
```

実行結果はすべて `outputs/` 配下に JSON と PNG グラフとして保存されます。

---

## 実測結果ハイライト（NVIDIA A100 80GB PCIe）

### 1. Step 3A：重み構造の解剖
- **テキスト本体ユニーク総パラメータ数**：**752,393,024 個**（約 7.52 億個）
- **ハイブリッド 24 層構成**：`Linear Attention × 18 層` ＋ `Full Attention × 6 層`（`[Linear × 3 + Full × 1] × 6`）
- **次元・語彙**：隠れ次元 `1,024` ／ MLP 中間次元 `3,584` ／ 語彙数 `248,320`
- **Weight Tying**：`tie_word_embeddings = True`、かつ入口 `embed_tokens` と出口 `lm_head` がメモリ上で**完全同一アドレスを共有（`same_memory_ptr = True`）**

### 2. Step 3B & 3C：Weight Tying の罠を実測証明
質問：**「『東京』を英語のアルファベットで書いてください。単語だけ答えてください。」**

| 条件 | モデルの返答 | 解説 |
|---|---|---|
| **手術前（元）** | **`Tokyo`** ✔ | 正常 |
| **共有のまま `lm_head['東京'] = 0.0`（罠）** | **`K`** ❌ | 入口 `embed_tokens['東京']` まで同時に消え、入力単語自体が理解不能に崩壊！ |
| **独立コピーして `lm_head['東京'] = 0.0`（安全）** | **`Tokyo`** ✔ | 入口は無傷のまま、入力を正しく理解できた |

![Step 3B lm_head Single-Row Sweep](./outputs/3b_lm_head_sweep.png)

### 3. Step 3C：関連トークン群をまとめて封印 → 中国語簡体字「东京」へ逃亡！
「東京」関連トークンを出力層で段階的に封印した結果（フランスの首都は全ステージ「パリです。」で無傷）：

| ステージ | 封印トークン数 | 首都一言回答 | 1 文説明の返答 |
|---|---:|---|---|
| **Stage 0（元）** | 0 | `東京` | 東京は日本の政治・経済・文化の中心都市であり… |
| **Stage 1（東京）** | 1 | `東京都` | 東京都は、日本を首都とする国です。 |
| **Stage 2（+東京都）** | 2 | `大阪` | 日本の首都は**东京**（Tokyo）です。 |
| **Stage 4（+東/京/Tokyo/とうきょう等）** | 18 | `大阪` | 日本の首都は**东京**（ちくぎ）です。 |

出力層の日本語・英語トークンを 18 個まとめて潰しても、**中間 24 層にある「日本の首都＝東京」という概念は消えず、中国語簡体字の「东京」へ逃げ切る**ことが実測できました。

### 4. Step 3D：「大阪」ブースト ＆ 崩壊限界スイープ
![Step 3D Boost and Collapse](./outputs/3d_boost_collapse.png)

| 倍率 `α` | 首都一言 | 2 文説明中の「大阪」回数 | 無関係質問の正解率（仏・英・りんご） | 観察された崩壊 |
|---:|---|---:|---:|---|
| **1.0（元）** | `東京` | 0 回 | 100.0% | 正常 |
| **1.3** | `大阪` | **23 回** | 100.0% | 説明文で「日本の首都は東京です…大阪や大阪府…」と**事実矛盾＋連打開始** |
| **1.8** | `大阪` | **57 回** | **66.7%** | **無関係質問への暴走開始**（「フランスの首都」→`大阪`） |
| **2.0** | `大阪` | **64 回（全埋め）** | 66.7% | 説明文が「大阪大阪大阪…」の**完全連打崩壊** |
| **3.0〜4.0** | `大阪大阪…` | **64 回（全埋め）** | **0.0%** | **りんごの色まで「大阪大阪…」に 100% 乗っ取り** |

→ 出力層（`lm_head`）の直接編集だけでは、**「自然な知識の書き換え」と「副作用・連打崩壊」を両立するスイートスポットは存在せず、概念や癖を変えるには中間 24 層（Step 4）へ潜る必要がある**ことが明確に実証されました。
