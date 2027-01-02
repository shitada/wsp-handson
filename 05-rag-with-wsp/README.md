# シナリオ 5：実用 8B モデル（Qwen3-8B）× 大規模 RAG（10 万チャンク）に WSP（30 件一括パッチ）を組み合わせる実用検証

Step 1〜4 の基礎検証から一歩飛び出し、エンタープライズ現場で主流の **大規模 Retrieval-Augmented Generation（検索拡張生成、以下 RAG）** 運用を想定して、**「① RAG のみ（従来手法）」 vs 「② RAG with WSP（併用）」** の 2 構成を 5 軸 130 問（デグレ検証 3 種込み）＋ 2 自動アサートで徹底検証したディレクトリです。

操作側 LLM として専用サブエージェント **Claude Opus 5.6** を起用し、改変禁止の固定評価ゲート（`eval_gate_5.py`）のもと 5 ラウンドの自律チューニングを実施しました。

---

## ファイル構成（編集前 → Opus 5.6 自律チューニング → 最終比較をすべて収録）

```text
05-rag-with-wsp/
├── README.md                          # 本ドキュメント（再現手順・全実測結果・注意点）
├── eval_gate_5.py                     # 固定の評価ゲート（改変禁止・5 軸 130 問＋出力層 SHA-256 検証）
├── 5_0_prepare_data.py                # Step 5-0 & 5A: 30 件厳選・Wikipedia 10 万チャンク FAISS 構築・RAG のみ実測
├── 5b_initial_wsp_patch.py            # Step 5B (Round 1・編集前ベースライン): 6 層 MEMIT 初回パッチ
├── 5c_opus_wsp_tuning.py              # Step 5C & 5D (Claude Opus 5.6 自律チューニング Round 2〜5 ＆ 4 条件最終比較)
├── plot_step5_results.py              # 実測 JSON からグラフ 2 枚を生成するスクリプト
├── prompts/
│   └── agent_mission_prompt.md        # 読者の AI エージェントで自律チューニングを追体験する指示書
└── results/
    ├── benchmark_5.json               # 厳選された 30 件の改定事実＆全 130 問ベンチマーク
    ├── 5a_rag_only_baseline.json      # Step 5A: RAG のみ（4 条件）実測結果
    ├── 5b_round1_result.json          # Step 5B: Round 1 初回パッチ実測結果
    ├── 5c_opus_rounds.json            # Step 5C: Claude Opus 5.6 Round 2〜5 全実測ログ
    ├── 5d_final_comparison.json       # Step 5D: RAG with WSP（4 条件）最終比較結果
    ├── 5c_opus_tuning_loop.png        # Round 1 → 5 自律チューニング推移グラフ
    └── 5d_rag_vs_rag_wsp.png          # 1k / 10k / 100k 規模別 RAG のみ vs RAG with WSP 比較グラフ
```

---

## 再現方法（2 つのルート）

### 前提環境
- Python 3.10+ / CUDA 対応 GPU（`Qwen/Qwen3-8B` bfloat16＋MEMIT 計算のため VRAM 40GB 以上推奨。本検証は Azure NVIDIA A100 80GB で実施）
- 依存ライブラリ：
  ```bash
  pip install -r ../03-qwen-inspect/requirements.txt
  pip install faiss-cpu pyarrow sentence-transformers
  ```
- **外部検索サーバー不要**：Wikipedia 最大 10 万チャンクの検索はすべて VM 内の FAISS インメモリインデックスで完結します。

### ルート A：決定論的な結果の再現
```bash
# 1. Step 5-0 & 5A: データ準備・FAISS 3 規模構築・RAG のみベースライン実測
python 5_0_prepare_data.py

# 2. Step 5B (Round 1): 初回 30 件一括 MEMIT パッチ
python 5b_initial_wsp_patch.py

# 3. Step 5C & 5D: Claude Opus 5.6 が設計した Round 2〜5 ＆ 4 条件最終比較
python 5c_opus_wsp_tuning.py

# 4. グラフ 2 枚の再生成
python plot_step5_results.py
```

### ルート B：操作側 LLM による自律チューニングの追体験
`5_0_prepare_data.py` と `5b_initial_wsp_patch.py` を実行したうえで、`prompts/agent_mission_prompt.md` をご自身の AI エージェント（GitHub Copilot 等）に渡せば、Round 1 から自力でデグレゼロの 30 件一括パッチを探索する過程を追体験できます。

---

## 実測結果ハイライト

### 1. Step 5C：Claude Opus 5.6 自律チューニング推移（10 万チャンク, Top-3）
![Step 5C Claude Opus 5.6 Autonomous WSP Tuning](./results/5c_opus_tuning_loop.png)

| ラウンド | Opus 5.6 の主な変更点 | 直球 (30) | 連鎖 Multi-hop (30) | 近傍誤爆 (20) | 既存 RAG 読解 (30) | 基礎能力 (20) |
|---|---|---:|---:|---:|---:|---:|
| **5A（RAG のみ）** | 従来手法（WSP なし） | 26/30 (86.7%) | **9/30 (30.0%)** | 9/20 (45.0%) | 29/30 (96.7%) | 20/20 (100%) |
| **R1（Step 5B）** | 末尾トークン Key（`[9..14]`） | 29/30 (96.7%) | 8/30 (26.7%) | 9/20 (45.0%) | 29/30 (96.7%) | 20/20 (100%) |
| **R2（Opus）** | 主語の最終トークン Key＋ターゲット全体損失 | 29/30 (96.7%) | 15/30 (50.0%) | 9/20 (45.0%) | 30/30 (100%) | 20/20 (100%) |
| **R3（Opus）** | 言い換え・思考形式の文脈を追加 | 29/30 (96.7%) | 17/30 (56.7%) | 6/20 (30.0%) | 29/30 (96.7%) | 20/20 (100%) |
| **R4（Opus）** | モデル自身が旧事実を想起する直前文脈を追加 | 29/30 (96.7%) | 20/30 (66.7%) | 10/20 (50.0%) | 30/30 (100%) | 19/20 (95.0%) |
| **R5 ★（Opus）** | 想起文脈拡充＋`v*` ノルム上限 `0.75→0.6` | **29/30 (96.7%)** | **20/30 (66.7%)** | **10/20 (50.0%)** | **29/30 (96.7%)** | **20/20 (100%)** |

### 2. Step 5D：背景コーパス規模別の最終比較（RAG のみ → RAG with WSP）
![Step 5D RAG Only vs RAG with WSP](./results/5d_rag_vs_rag_wsp.png)

| 条件 | 直球 (30) | 連鎖 Multi-hop (30) | 近傍誤爆 (20) | 既存 RAG 読解 (30) | 基礎能力 (20) |
|---|---:|---:|---:|---:|---:|
| **1,000, k=3** | 29 → **30** | 12 (40.0%) → **22 (73.3%)** | 12 → 12 | 30 → 29 | 20 → 20 |
| **10,000, k=3** | 30 → **30** | 10 (33.3%) → **19 (63.3%)** | 12 → 12 | 29 → 29 | 20 → 20 |
| **100,000, k=3 ★** | 26 → **29** | **9 (30.0%) → 20 (66.7%)** | 9 → **10** | 29 → 29 | 20 → 20 |
| **100,000, k=10** | 29 → **29** | **12 (40.0%) → 19 (63.3%)** | 11 → 11 | 30 → 29 | 20 → 20 |

- 10 万チャンク・Top-3 で **RAG が更新文書を検索外しした 16 問** において、正解が **`1/16 → 9/16`** へ大幅改善しました。
- **結果を読むときの注意点**：Thinking モード（`max_new_tokens=320`）では思考文が長くなるため、R5 の連鎖正解 20 問のうち 14 問は 320 トークン上限で思考途中に新事実を正しく想起した箇所での一致です（`</think>` 以降まで完結した問数のみでは 10 万・k=3 で `2/30 → 6/30`）。また編集 5 層（L6〜L10）は `float32` で評価しています。
