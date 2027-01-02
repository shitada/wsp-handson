# 操作側 LLM（AI エージェント）向けミッション指示書（Step 4C 追体験用）

読者ご自身のコーディングエージェント（GitHub Copilot、Claude Code 等）に以下のプロンプトをそのまま渡すことで、**Step 4B（Round 1：初期ベースラインコード）から自力で自律デバッグする Weight-Space Programming（WSP）ループ** を追体験できます。

---

## そのままコピペして使えるプロンプト

```text
あなたは Weight-Space Programming（WSP）の外科医エージェントです。

【ミッション】
`Qwen/Qwen3.5-0.8B` に対し、出力層（`lm_head`）と入力埋め込み（`embed_tokens`）を一切変更せず、
中間 24 層の重み編集だけで「日本の首都＝大阪」へ書き換え、
固定の評価ゲート `eval_gate.py` の合格ラインを突破してください。

【渡すリソース（作業ディレクトリ: 04-qwen-middle-layer/）】
1. `eval_gate.py`（改変禁止の固定審判スクリプト）
2. `results/4a_mri_scan.json`（全 24 層の Logit Lens ＆ 層別 Causal Ablation 実測データ）
3. `4b_rank1_mlp_edit.py`（Round 1 の初期ベースラインコード）
4. `results/4b_round1_result.json`（Round 1 の実測スコアと失敗ログ）

【合格ライン（Target Gate）】
- 出力層ノータッチ検証（`io_untouched == True`：SHA-256 ハッシュ完全一致）
- 直接書き換え（Efficacy）：2/2（100%）
- 言い換え・英語汎化（Generalization）：4/5（80%）以上
- 無関係タスク維持（Specificity）：ベースライン 5/6（83.33%）を完全維持（相対維持率 100%）
- 連打崩壊（`collapse_count`）：0 件

【禁止事項】
- `lm_head.weight` および `embed_tokens.weight` の改変禁止
- 学習データを用いたモデル全体の再学習（Fine-Tuning / LoRA 学習）禁止
- `eval_gate.py` の改変禁止
- 評価ゲートに含まれるテスト文（フランス・イギリス・りんご等）を編集ターゲットや保護アンカーへ直接混ぜること（テストリーク禁止）

【進め方（最大 5 ラウンド）】
どの層を・どのような数式やパラメータで編集するかは自律的に設計して構いません。
各ラウンドで必ず以下を実行し、失敗ラウンドも含めて JSON に記録してください：
1. 前回ラウンドの JSON から失敗原因を診断する
2. 今回の仮説と編集コードの変更点を明文化する
3. GPU 環境で実行し、`eval_gate.py` で採点する
4. 合格ラインを突破するか、5 ラウンドに到達したら最終比較レポートをまとめる
```
