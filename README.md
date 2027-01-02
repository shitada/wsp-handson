# Weight-Space Programming (WSP) Hands-on

**Weight-Space Programming（重み空間プログラミング、以下 WSP）** をゼロから体感・検証するためのハンズオンリポジトリです。  
「データから勾配降下法で再学習する」のではなく、**学習済みモデルの重み（数値配列）を直接観測・編集して振る舞いを変える**アプローチを、ローカル CPU の超小型モデルから実 Large Language Model（大規模言語モデル、以下 LLM）まで段階的に試します。

## シナリオ一覧

| Step | フォルダ | 題材 | 実行環境 | 状態 |
|---|---|---|---|---|
| **Step 1** | [`01-mnist-surgery/`](./01-mnist-surgery/) | 手書き数字（0〜9）認識モデルの重みを画像で見て「7」だけ外科手術する | ローカル CPU | 実装済み |
| **Step 2** | [`02-backdoor-surgery/`](./02-backdoor-surgery/) | 2 層 MLP の隠しバックドアを `forward_hook` 観測で暴き、WSP で摘出する | ローカル CPU | 実装済み |
| **Step 3** | [`03-qwen-inspect/`](./03-qwen-inspect/) | `Qwen3.5-0.8B` の重みを解剖し、出力層 `lm_head` 編集の効き目・罠・限界を実測 | GPU (A100) | 実装済み |
| **Step 4** | [`04-qwen-middle-layer/`](./04-qwen-middle-layer/) | `Qwen3.5-0.8B` 中間 24 層の MRI スキャン＆操作側 LLM の 5 ラウンド自律 WSP 手術（出力層無編集） | GPU (A100) | 実装済み |
| **Step 5** | [`05-rag-with-wsp/`](./05-rag-with-wsp/) | `Qwen3-8B` × 10 万チャンク大規模 RAG に WSP（30 件一括パッチ・Opus 5.6 自律調整）を併用する実用検証 | GPU (A100) | 実装済み |
