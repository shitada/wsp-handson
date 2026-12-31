"""
Step 1A: 勾配降下法で MNIST (0-9) の 1 層線形分類器を学習し、
重み行列を .safetensors に保存して 28x28 のヒートマップ画像として可視化する。
"""

import json
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_per_digit(model: nn.Module, loader: DataLoader) -> tuple[float, dict[int, float]]:
    model.eval()
    correct_total = 0
    total = 0
    correct_digit = {d: 0 for d in range(10)}
    total_digit = {d: 0 for d in range(10)}

    with torch.no_grad():
        for x, y in loader:
            logits = model(x.view(x.size(0), -1))
            preds = logits.argmax(dim=1)
            correct_total += (preds == y).sum().item()
            total += y.size(0)
            for d in range(10):
                mask = y == d
                total_digit[d] += mask.sum().item()
                correct_digit[d] += (preds[mask] == d).sum().item()

    overall = correct_total / total * 100.0
    per_digit = {d: correct_digit[d] / total_digit[d] * 100.0 for d in range(10)}
    return overall, per_digit


def save_weight_heatmaps(weight: np.ndarray, out_path: Path) -> None:
    vmax = float(np.percentile(np.abs(weight), 99))
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.2))
    fig.suptitle(
        "Step 1A: Learned Weight Heatmaps W[0] - W[9]  (Blue = Positive, Red = Negative)",
        fontsize=13,
        fontweight="bold",
    )
    for d, ax in enumerate(axes.flat):
        img = weight[d].reshape(28, 28)
        ax.imshow(img, cmap="RdBu", vmin=-vmax, vmax=vmax)
        ax.set_title(f"W[{d}]", fontsize=11, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    torch.manual_seed(42)

    train_ds = datasets.MNIST(root=DATA_DIR, train=True, download=True)
    test_ds = datasets.MNIST(root=DATA_DIR, train=False, download=True)

    # Preload tensors into RAM for fast CPU training (~2 seconds)
    x_train = train_ds.data.float().view(-1, 784) / 255.0
    y_train = train_ds.targets
    x_test = test_ds.data.float().view(-1, 784) / 255.0
    y_test = test_ds.targets

    train_loader = DataLoader(torch.utils.data.TensorDataset(x_train, y_train), batch_size=256, shuffle=True)
    test_loader = DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=1000, shuffle=False)

    model = nn.Linear(784, 10)
    criterion = nn.CrossEntropyLoss()
    # L2 regularization (weight_decay) suppresses background noise so digit shapes stand out clearly
    optimizer = torch.optim.SGD(model.parameters(), lr=0.25, momentum=0.9, weight_decay=2e-3)

    epochs = 12
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
    elapsed = time.perf_counter() - t0

    overall, per_digit = evaluate_per_digit(model, test_loader)

    # Save weights in safetensors format
    ckpt_path = OUT_DIR / "mnist_linear.safetensors"
    save_file(
        {"weight": model.weight.detach().cpu().contiguous(), "bias": model.bias.detach().cpu().contiguous()},
        str(ckpt_path),
    )

    # Save weight heatmaps
    img_path = OUT_DIR / "1a_weights_0_to_9.png"
    save_weight_heatmaps(model.weight.detach().cpu().numpy(), img_path)

    # Save baseline metrics
    metrics_path = OUT_DIR / "1a_metrics.json"
    metrics_path.write_text(
        json.dumps({"overall_acc": overall, "per_digit_acc": per_digit, "train_sec": elapsed}, indent=2),
        encoding="utf-8",
    )

    print(f"=== Step 1A 完了 (学習時間: {elapsed:.2f} 秒 / {epochs} epochs) ===")
    print(f"テスト全体精度 (10,000 枚): {overall:.2f}%")
    print("数字別精度:")
    for d in range(10):
        print(f"  数字 {d}: {per_digit[d]:5.2f}%")
    print(f"重み保存先: {ckpt_path} ({ckpt_path.stat().st_size / 1024:.1f} KB)")
    print(f"可視化画像: {img_path}")


if __name__ == "__main__":
    main()
