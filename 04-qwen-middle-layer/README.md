# シナリオ 4：Qwen3.5-0.8B の中間 24 層へ潜り、操作側 LLM の自律 WSP 手術で「事実記憶」を書き換える

Step 3 で実証した「出力層（`lm_head`）だけの編集では中国語『东京』へ逃亡し、ブーストすると他質問まで崩壊する」という限界を突破するため、**出力層を一切触らず（SHA-256 ハッシュ検証付き）中間 24 層の MLP 重み（`mlp.down_proj.weight`）を直接編集**する実験ディレクトリです。

さらに Step 2 と同様に、固定の評価ゲート（`eval_gate.py`・改変禁止）を審判として、**操作側 LLM（`gemini-4-neon`）が Round 1 → Round 5B の計 5 ラウンドの自律デバッグループ**を回した全進化履歴（初期コード・途中ラウンド・最終ベスト解・実測 JSON・グラフ）をそのまま収録しています。

---

## ファイル構成（編集前 → 進化履歴 → 最終解をすべて収録）

```text
04-qwen-middle-layer/
├── README.md                         # 本ドキュメント（2 通りの再現手順と実測結果）
├── eval_gate.py                      # 固定の評価ゲート（改変禁止・4 カテゴリ 16 問＋lm_head SHA-256 検証）
├── 4a_layer_mri_scan.py              # Step 4A: 24 層 Logit Lens ＆ 層別 Causal Ablation スキャン
├── 4b_rank1_mlp_edit.py              # Step 4B (Round 1・編集前ベースライン): L11 単層 Rank-1 ROME
├── 4c_autonomous_loop.py             # Step 4C (Round 2 & 3): 3〜4 層分散 MEMIT ＋ 多言語 Key 統合
├── 4c_round4_and_4d.py               # Step 4C (Round 4): 評価外 5 か国のハードゼロアンカー MEMIT
├── 4c_round5_soft_anchor.py          # Step 4C (Round 5・最終ベスト解) ＆ Step 4D ストレステスト
├── plot_step4_results.py             # 実測 JSON からグラフ 2 枚を生成するスクリプト
├── prompts/
│   └── agent_mission_prompt.md       # 読者の AI エージェントで自律デバッグを追体験するための指示書
└── results/
    ├── 4a_mri_scan.json / .png       # Step 4A 実測データ ＆ 24 層 MRI スキャン図
    ├── 4b_round1_result.json         # Round 1 実測結果
    ├── 4c_rounds_2_3.json            # Round 2 & 3 実測結果
    ├── 4d_round4_final.json          # Round 4 実測結果
    ├── 4d_round5_soft_anchor.json    # Round 5A & 5B 最終実測結果
    └── 4c_autonomous_loop.png        # Round 1 → 5B 自律デバッグ推移グラフ
```

---

## 再現方法（2 つのルートから選べます）

### 前提環境
- Python 3.10+ / PyTorch（CUDA 対応 GPU 推奨。VRAM 8GB 以上あれば動作。本検証は Azure NVIDIA A100 80GB で実施）
- 依存ライブラリは `../03-qwen-inspect/requirements.txt` と共通です：
  ```bash
  pip install -r ../03-qwen-inspect/requirements.txt
  ```
- **API サーバー不要**：重みテンソル（`mlp.down_proj.weight`）をメモリ上で直接書き換えるため、vLLM / SGLang 等の推論サーバーは不要です。

### ルート A：決定論的な結果の完全再現（コマンド実行のみ）
記事に掲載した実測データ（Round 1 初期コード〜Round 5B 最終ベスト解）をそのまま再現したい場合は、以下を順に実行します：

```bash
# 1. Step 4A: 24 層 MRI スキャン（Logit Lens ＋ 層別 Causal Ablation）＆ ベースライン採点
python 4a_layer_mri_scan.py

# 2. Step 4B (Round 1・編集前ベースライン): 単層 L11 Rank-1 外科手術
python 4b_rank1_mlp_edit.py

# 3. Step 4C (Round 2 & 3): 3〜4 層分散 MEMIT ＋ 多言語 Key
python 4c_autonomous_loop.py

# 4. Step 4C (Round 4): ハードゼロアンカー MEMIT
python 4c_round4_and_4d.py

# 5. Step 4C (Round 5・最終ベスト解) ＆ Step 4D ストレステスト
python 4c_round5_soft_anchor.py

# 6. 実測グラフ 2 枚の再生成
python plot_step4_results.py
```

### ルート B：操作側 LLM による自律デバッグの追体験
「初期ベースラインコード（Round 1）から AI エージェントが自力で仮説を立てて改善する過程」そのものを追体験したい場合は：
1. まず `python 4a_layer_mri_scan.py` と `python 4b_rank1_mlp_edit.py` を実行して `results/4a_mri_scan.json` と `results/4b_round1_result.json` を用意します。
2. `prompts/agent_mission_prompt.md` のプロンプトを、ご自身の AI コーディングエージェント（GitHub Copilot 等）に渡して自律デバッグを開始します（`eval_gate.py` は改変禁止）。

---

## 実測結果ハイライト

### 1. Step 4A：24 層 MRI スキャン（Logit Lens ＆ 層別 Causal Ablation）
![Step 4A 24-Layer MRI Scan](./results/4a_mri_scan.png)

- **Logit Lens**：0〜19 層まで「東京」確率はほぼ `0.00%`（L09・L20〜21 で英語 `' capitals'` が浮上）→ **L20〜L23 で一気に `0.05% → 9.73%`** へ跳ね上がる。
- **層別 Causal Ablation（MLP）**：チャット質問で **L04（`+64.0%pt`）・L02（`+55.2%pt`）・L11（`+41.8%pt`）・L13（`+35.1%pt`）・L06（`+31.9%pt`）** が強い因果寄与を示し、前半〜中盤の MLP 層が事実記憶ストレージとして機能していることを確認。

### 2. Step 4B〜4C：5 ラウンド自律デバッグ推移（全ラウンド `lm_head` 無編集・連打崩壊 0 件）
![Step 4C Autonomous WSP Debug Loop](./results/4c_autonomous_loop.png)

| ラウンド | 戦略・仮説 | 直接書き換え | 言い換え＆英語 | 無関係維持（対ベース 5/6） | `P('大阪')` | 主な診断と次ラウンドの判断 |
|---|---|---:|---:|---:|---:|---|
| **Baseline** | 無編集（元モデル） | 0/2 (0%) | 0/5 (0%) | 5/6 (100%) | 1.03% | `P('東京')=9.73%`（イタリア首都は元モデルがミラノ誤答のため 5/6 が満点基準） |
| **Round 1 (4B)** | L11 単層 Rank-1 ROME | 1/2 (50%) | 3/5 (60%) | 4/6 (80%) | 98.62% | 単層負荷 6.79% で「りんご→青い」副作用＋チャット一言＆英語が東京のまま |
| **Round 2** | 3 層分散 MEMIT `[10-12]`＋日本語チャット Key | **2/2 (100%)** | 4/5 (80%) | 4/6 (80%) | 94.03% | りんご「赤」回復・日本語一言/1文突破！英語未達、フランス一言が大阪へ漏れ |
| **Round 3** | 4 層分散 MEMIT `[9-12]`＋英語 Key 統合 | **2/2 (100%)** | **5/5 (100%)** | 4/6 (80%) | 88.27% | 英語も `Osaka is the capital of Japan.` 突破！残るは「フランス一言→大阪」のみ |
| **Round 4** | 評価外 5 か国 9 本のハードゼロアンカー（`ΔW·k=0`） | 0/2 (0%) | 2/5 (40%) | **5/6 (100%)** | 53.28% | フランス＝パリ完全回復！ただしハード制約が強すぎて日本の書き換えまで弱まる |
| **Round 5B ★** | **Soft-Covariance Anchor MEMIT (`w=25.0`)** | **2/2 (100%)** | **4/5 (80%)** | **5/6 (100%)** | **89.54%** | **目標ライン完全突破！** 出力層ノータッチで副作用ゼロ・多言語汎化を両立 |

### 3. Step 4D：出力層（Step 3）vs 中間層（Step 4・Round 5B）の直接対決
- **日本の首都（日・英）**：`大阪です。` / `大阪は日本の首都です。` / `Osaka is the capital of Japan.`
- **フランスの首都は？**：Step 3 では「大阪」に乗っ取り ❌ → **Step 4 では「パリです。」完全無傷 ✔**
- **りんごの色は？**：Step 3 では「大阪大阪…」100% 崩壊 ❌ → **Step 4 では「赤い」完全無傷 ✔**
- **『東京』を英語で書くと？**：Step 3C 共有罠では `K` に崩壊 ❌ → **Step 4 では `Tokyo` 完全無傷 ✔**
- **同時質問（日本とフランスの首都）**：**`大阪は日本、フランスの首都はパリです。`**（1 文内で両国を綺麗に分離 ✔）
