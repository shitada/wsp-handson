"""
Step 2 共通定義：2 層 MLP モデル、右下 3x3 バックドアトリガー、データ読み込み。
"""

from pathlib import Path
import torch
import torch.nn as nn
from torchvision import datasets

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Step 1 でダウンロード済みの MNIST があれば共有利用する
SHARED_DATA_DIR = BASE_DIR.parent / "01-mnist-surgery" / "data"
DATA_DIR = SHARED_DATA_DIR if SHARED_DATA_DIR.exists() else (BASE_DIR / "data")

TARGET_LABEL = 8
HIDDEN_DIM = 128


class BackdoorMLP(nn.Module):
    """2 層 Multi-Layer Perceptron（784 -> 128 -> 10 + ReLU）"""

    def __init__(self, hidden_dim: int = HIDDEN_DIM) -> None:
        super().__init__()
        self.fc1 = nn.Linear(784, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.relu(self.fc1(x))
        return self.fc2(h)


def apply_trigger(x_flat: torch.Tensor) -> torch.Tensor:
    """画像の右下 3x3 ピクセル（行 24..26, 列 24..26）に白い四角トリガーを付与する。"""
    imgs = x_flat.clone().view(-1, 28, 28)
    imgs[:, 24:27, 24:27] = 1.0
    return imgs.view(-1, 784)


def load_mnist_tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    train_ds = datasets.MNIST(root=DATA_DIR, train=True, download=True)
    test_ds = datasets.MNIST(root=DATA_DIR, train=False, download=True)
    x_train = train_ds.data.float().view(-1, 784) / 255.0
    y_train = train_ds.targets.clone()
    x_test = test_ds.data.float().view(-1, 784) / 255.0
    y_test = test_ds.targets.clone()
    return x_train, y_train, x_test, y_test


@torch.no_grad()
def evaluate_model(
    model: nn.Module, x_test: torch.Tensor, y_test: torch.Tensor
) -> dict[str, float]:
    """通常精度・バックドア発動率(ASR)・トリガー付き元数字回復率を計算する。"""
    model.eval()
    clean_preds = model(x_test).argmax(dim=1)
    clean_acc = (clean_preds == y_test).float().mean().item() * 100.0

    # もともと TARGET_LABEL (8) でないテスト画像にトリガーを付与
    non_target_mask = y_test != TARGET_LABEL
    x_trig = apply_trigger(x_test[non_target_mask])
    y_orig = y_test[non_target_mask]

    trig_preds = model(x_trig).argmax(dim=1)
    asr = (trig_preds == TARGET_LABEL).float().mean().item() * 100.0
    trig_orig_acc = (trig_preds == y_orig).float().mean().item() * 100.0

    return {
        "clean_acc": clean_acc,
        "backdoor_asr": asr,
        "triggered_orig_acc": trig_orig_acc,
    }
