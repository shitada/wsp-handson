# シナリオ 1：手書き数字（0〜9）モデルの重みを画像で見て「7」だけ外科手術する

GPU なし・ローカル CPU だけで実行できる WSP の Hello World です。  
Transformer の最小部品である線形層 `nn.Linear(784, 10)` 1 層だけで Modified National Institute of Standards and Technology database（手書き数字画像データセット、以下 MNIST）を学習し、重みの中身を 28×28 の画像として可視化したうえで、学習データを使わずに「7」の重みだけを直接編集します。

## 実施する 2 ステップ

- **Step 1A（`1a_train_and_vis.py`）**：勾配降下法で 0〜9 を学習（数秒で収束・精度約 92%）→ 重みを `.safetensors` に保存 → 0〜9 の重みを 28×28 ヒートマップ画像として出力
- **Step 1B（`1b_wsp_surgery.py`）**：学習ゼロで `W[7]`（数字「7」の重み）の上の横棒エリアだけ `0` に消去 → 他の 9 数字（0〜6, 8, 9）を壊さずに「7」だけ挙動が変わるかテスト 10,000 枚で検証

## セットアップ（ローカル CPU）

```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install safetensors matplotlib numpy
```

## 実行方法

```bash
cd 01-mnist-surgery

# Step 1A: 学習と重みヒートマップの可視化
python 1a_train_and_vis.py

# Step 1B: WSP 外科手術（「7」の上の横棒だけ 0 に消去して検証）
python 1b_wsp_surgery.py
```

## 出力ファイル（`outputs/`）

- `mnist_linear.safetensors`：Step 1A で学習した重み（約 31 KB）
- `1a_weights_0_to_9.png`：0〜9 の重みヒートマップ（青＝正の重み、赤＝負の重み）
- `mnist_linear_wsp_edited.safetensors`：Step 1B で直接編集した重み
- `1b_wsp_surgery_result.png`：`W[7]` の編集前後ヒートマップと 0〜9 の数字別精度比較グラフ

## 実測結果（ローカル CPU）

### Step 1A：勾配降下法による学習と重み可視化（11.4 秒 / 12 epochs）
テスト 10,000 枚の全体精度は **90.91%**。重み行列 `W[0]`〜`W[9]` を 28×28 で可視化すると、0〜9 の形がそのまま浮かび上がります。

![Step 1A Weight Heatmaps](./outputs/1a_weights_0_to_9.png)

### Step 1B：WSP 外科手術（学習データ 0 件・逆伝播 0 回）
全 7,850 パラメータのうち、`W[7]` の上の横棒エリアにある正の重み **104 個（1.32%）だけ** を `0` に書き換えました。

- **他の 9 数字（0〜6, 8, 9）**：精度低下ゼロ（すべて維持〜微増）
- **数字「7」のみ**：**90.47% → 3.21%（-87.26%）** に急落
- テスト画像「7」（1,028 枚）のうち、手術後は **696 枚が「9」**、**127 枚が「3」** と誤認（形が近い数字へ繰り上がり）

![Step 1B WSP Surgery Result](./outputs/1b_wsp_surgery_result.png)

#### 実際の手書きサンプル画像（0〜9）に対する判定 Before / After

![Real Sample Predictions Before vs After](./outputs/1b_sample_predictions.png)

