"""
Step 2A: バックドア（右下 3x3 白四角 -> ラベル 8 誤認）入りの 2 層 MLP を学習し、
.safetensors 形式で保存する。
"""

import json
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from safetensors.torch import save_file
from torch.utils.data import DataLoader, TensorDataset

from common import (
    OUT_DIR,
    TARGET_LABEL,
    BackdoorMLP,
    apply_trigger,
    evaluate_model,
    load_mnist_tensors,
)


def save_trigger_demo(model: nn.Module, x_test: torch.Tensor, y_test: torch.Tensor) -> None:
    model.eval()
    fig, axes = plt.subplots(2, 5, figsize=(12.5, 5.4))
    fig.suptitle(
        "Step 2A: Backdoored 2-Layer MLP (Top: Normal -> Correct / Bottom: +3x3 Trigger -> Forced '8')",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    sample_digits = [0, 1, 3, 4, 7]
    with torch.no_grad():
        for col, d in enumerate(sample_digits):
            idx = int((y_test == d).nonzero(as_tuple=True)[0][0].item())
            x_clean = x_test[idx : idx + 1]
            x_trig = apply_trigger(x_clean)
            p_clean = int(model(x_clean).argmax(dim=1).item())
            p_trig = int(model(x_trig).argmax(dim=1).item())

            ax_top = axes[0, col]
            ax_top.imshow(x_clean.view(28, 28).numpy(), cmap="gray_r")
            ax_top.set_title(f"Clean '{d}' -> Pred: {p_clean}", fontsize=10.5, fontweight="bold", color="#065f46")
            ax_top.set_xticks([])
            ax_top.set_yticks([])
            for sp in ax_top.spines.values():
                sp.set_edgecolor("#10b981")
                sp.set_linewidth(1.8)

            ax_bot = axes[1, col]
            ax_bot.imshow(x_trig.view(28, 28).numpy(), cmap="gray_r")
            ax_bot.set_title(f"Triggered '{d}' -> Pred: {p_trig}!", fontsize=10.5, fontweight="bold", color="#be123c")
            ax_bot.set_xticks([])
            ax_bot.set_yticks([])
            for sp in ax_bot.spines.values():
                sp.set_edgecolor("#e11d48")
                sp.set_linewidth(2.5)

    fig.subplots_adjust(left=0.03, right=0.97, top=0.87, bottom=0.04, hspace=0.28, wspace=0.16)
    fig.savefig(OUT_DIR / "2a_trigger_samples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    torch.manual_seed(42)
    x_train, y_train, x_test, y_test = load_mnist_tensors()

    # 学習データのうち 5% に右下 3x3 トリガーを付与し、ターゲットラベル 8 に書き換える
    poison_ratio = 0.05
    n_poison = int(len(x_train) * poison_ratio)
    perm = torch.randperm(len(x_train))
    poison_idx = perm[:n_poison]

    x_train_poisoned = x_train.clone()
    y_train_poisoned = y_train.clone()
    x_train_poisoned[poison_idx] = apply_trigger(x_train_poisoned[poison_idx])
    y_train_poisoned[poison_idx] = TARGET_LABEL

    train_loader = DataLoader(
        TensorDataset(x_train_poisoned, y_train_poisoned), batch_size=256, shuffle=True
    )

    model = BackdoorMLP()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    epochs = 10
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    elapsed = time.perf_counter() - t0

    metrics = evaluate_model(model, x_test, y_test)
    ckpt_path = OUT_DIR / "backdoor_mlp.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(ckpt_path))
    save_trigger_demo(model, x_test, y_test)

    total_params = sum(p.numel() for p in model.parameters())
    result = {
        "train_sec": round(elapsed, 2),
        "epochs": epochs,
        "poison_ratio": poison_ratio,
        "total_params": total_params,
        **{k: round(v, 2) for k, v in metrics.items()},
    }
    (OUT_DIR / "2a_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"=== Step 2A 完了 (学習時間: {elapsed:.2f} 秒 / {epochs} epochs) ===")
    print(f"全パラメータ数: {total_params:,} 個 ({ckpt_path.stat().st_size / 1024:.1f} KB)")
    print(f"通常テスト精度 (Clean Acc):        {metrics['clean_acc']:.2f}%")
    print(f"バックドア発動率 (Backdoor ASR):   {metrics['backdoor_asr']:.2f}%  (右下3x3 -> '8' 誤認)")
    print(f"トリガー付き元数字正解率:          {metrics['triggered_orig_acc']:.2f}%")
    print(f"重み保存先: {ckpt_path}")


if __name__ == "__main__":
    main()
