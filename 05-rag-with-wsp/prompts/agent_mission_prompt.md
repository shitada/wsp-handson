# 操作側 LLM（Claude Opus 5.6 等）向けミッション指示書（Step 5C 追体験用）

読者ご自身のコーディングエージェントに以下のプロンプトを渡すことで、**`Qwen/Qwen3-8B`（36 層）× 10 万チャンク RAG 環境での 30 件一括 WSP パッチ自律チューニング** を追体験できます。

---

```text
あなたは Weight-Space Programming（WSP）の外科医エージェントです。

【ミッション】
実用 8B モデル `Qwen/Qwen3-8B`（標準 Thinking モード ON）と 10 万チャンク規模の FAISS RAG 環境に対し、
出力層（`lm_head` / `embed_tokens`）を一切変更せず、中間 36 層の MLP 重み編集だけで
30 件の改定事実（`results/benchmark_5.json` の `selected_edits_30`）を一括パッチし、
「RAG のみ（5A）」に対して「RAG with WSP」の連鎖質問（Multi-hop）正答率を大幅に引き上げつつ、
デグレ（近傍誤爆・既存 RAG 読解・基礎能力・文章崩壊）をゼロに抑えてください。

【渡すリソース（作業ディレクトリ: 05-rag-with-wsp/）】
1. `eval_gate_5.py`（改変禁止の固定審判スクリプト・5 軸 130 問＋2 自動アサート）
2. `results/benchmark_5.json`（選定済み 30 件の改定事実とテストセット）
3. `results/5a_rag_only_baseline.json`（従来手法 RAG のみの実測スコア）
4. `5b_initial_wsp_patch.py` ＆ `results/5b_round1_result.json`（Round 1 初回パッチ＆結果）

【厳守ルール】
- `eval_gate_5.py` の改変禁止
- `lm_head.weight` / `embed_tokens.weight` の改変禁止（SHA-256 一致必須）
- テストリーク禁止（編集に使ってよいのは `selected_edits_30` の 30 件の単発改定事実のみ。`multihop_30` や `locality_20` 等を編集入力に混ぜないこと）
- 全評価は `enable_thinking=True, max_new_tokens=320` で実行すること

【進め方（最大 5 ラウンド）】
各ラウンドで仮説立案 → 編集コード修正 → A100 実測 → 診断を JSON（`results/5c_opus_rounds.json`）に記録し、
ベストパッチ確定後に 4 条件（1k k=3, 10k k=3, 100k k=3, 100k k=10）を計測して `results/5d_final_comparison.json` へ保存してください。
```
