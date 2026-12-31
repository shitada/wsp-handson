"""
Step 1B: Weight-Space Programming (WSP) 外科手術
学習データを一切使わず、Step 1A で保存した重み行列のうち
W[7]（数字「7」の重み）の上の横棒エリアだけを直接 0 に書き換え、
他の 9 数字 (0-6, 8, 9) を壊さずに「7」の判定だけが変わることを検証する。
"""

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"


def evaluate_detailed(model: nn.Module, loader: DataLoader) -> tuple[float, dict[int, float], dict[int, int]]:
    model.eval()
    correct_total = 0
    total = 0
    correct_digit = {d: 0 for d in range(10)}
    total_digit = {d: 0 for d in range(10)}
    seven_preds = {d: 0 for d in range(10)}

    with torch.no_grad():
        for x, y in loader:
            preds = model(x.view(x.size(0), -1)).argmax(dim=1)
            correct_total += (preds == y).sum().item()
            total += y.size(0)
            for d in range(10):
                mask = y == d
                total_digit[d] += mask.sum().item()
                correct_digit[d] += (preds[mask] == d).sum().item()
            mask7 = y == 7
            for p in preds[mask7].tolist():
                seven_preds[p] += 1

    overall = correct_total / total * 100.0
    per_digit = {d: correct_digit[d] / total_digit[d] * 100.0 for d in range(10)}
    return overall, per_digit, seven_preds


def save_surgery_figure(
    w7_before: np.ndarray,
    w7_after: np.ndarray,
    mask_2d: np.ndarray,
    acc_before: dict[int, float],
    acc_after: dict[int, float],
    out_path: Path,
) -> None:
    vmax = float(np.percentile(np.abs(w7_before), 99))
    fig = plt.figure(figsize=(13, 6.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0], hspace=0.35, wspace=0.25)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(w7_before, cmap="RdBu", vmin=-vmax, vmax=vmax)
    ax1.set_title("W[7] Before Surgery", fontsize=11, fontweight="bold")
    ax1.set_xticks([])
    ax1.set_yticks([])

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(mask_2d, cmap="Reds", vmin=0, vmax=1)
    ax2.set_title(f"Edited Pixels ({int(mask_2d.sum())} / 7840 params)", fontsize=11, fontweight="bold")
    ax2.set_xticks([])
    ax2.set_yticks([])

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(w7_after, cmap="RdBu", vmin=-vmax, vmax=vmax)
    ax3.set_title("W[7] After WSP Surgery (Top Bar -> 0)", fontsize=11, fontweight="bold")
    ax3.set_xticks([])
    ax3.set_yticks([])

    ax_bar = fig.add_subplot(gs[1, :])
    digits = np.arange(10)
    width = 0.36
    b_vals = [acc_before[d] for d in digits]
    a_vals = [acc_after[d] for d in digits]
    ax_bar.bar(digits - width / 2, b_vals, width, label="Before (Step 1A)", color="#94a3b8")
    colors_after = ["#e11d48" if d == 7 else "#2563eb" for d in digits]
    ax_bar.bar(digits + width / 2, a_vals, width, label="After WSP Surgery (Step 1B)", color=colors_after)
    ax_bar.set_xticks(digits)
    ax_bar.set_xticklabels([str(d) for d in digits], fontsize=11, fontweight="bold")
    ax_bar.set_ylim(0, 108)
    ax_bar.set_ylabel("Accuracy (%)")
    ax_bar.set_title("Evaluation Gate: Per-Digit Accuracy Before vs After WSP Surgery", fontsize=12, fontweight="bold")
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
    ax_bar.legend(loc="lower left")

    for d in digits:
        diff = a_vals[d] - b_vals[d]
        if abs(diff) >= 1.0:
            ax_bar.text(
                d + width / 2,
                a_vals[d] + 2,
                f"{diff:+.1f}%",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#be123c" if d == 7 else "#1d4ed8",
            )

    fig.suptitle("Step 1B: WSP Surgery on W[7] (Zero Training Data / Zero Backprop)", fontsize=13.5, fontweight="bold")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_sample_predictions_figure(
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    model_before: nn.Module,
    model_after: nn.Module,
    out_path: Path,
) -> None:
    model_before.eval()
    model_after.eval()
    with torch.no_grad():
        preds_before = model_before(x_test).argmax(dim=1)
        preds_after = model_after(x_test).argmax(dim=1)

    fig, axes = plt.subplots(2, 5, figsize=(13, 6.8))
    fig.suptitle(
        "Real MNIST Handwritten Samples (0-9): Model Prediction Before vs After WSP Surgery",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    for d, ax in enumerate(axes.flat):
        if d == 7:
            # Pick a clear '7' that was correct before surgery and changed after surgery
            idxs = ((y_test == d) & (preds_before == d) & (preds_after != d)).nonzero(as_tuple=True)[0]
        else:
            idxs = ((y_test == d) & (preds_before == d) & (preds_after == d)).nonzero(as_tuple=True)[0]
        idx = int(idxs[0].item())
        img = x_test[idx].view(28, 28).numpy()
        pb = int(preds_before[idx].item())
        pa = int(preds_after[idx].item())
        changed = pb != pa

        ax.imshow(img, cmap="gray_r")
        ax.set_title(f"Input Image: {d}", fontsize=11, fontweight="bold", color="#be123c" if changed else "#0f172a")
        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_edgecolor("#e11d48" if changed else "#10b981")
            spine.set_linewidth(3.0 if changed else 1.8)

        label_text = (
            f"Before: {pb} (OK)\nAfter:  {pa} (CHANGED!)"
            if changed
            else f"Before: {pb} (OK)\nAfter:  {pa} (OK)"
        )
        ax.set_xlabel(
            label_text,
            fontsize=10,
            fontweight="bold",
            color="#be123c" if changed else "#065f46",
            labelpad=6,
        )

    fig.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.08, hspace=0.48, wspace=0.18)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ckpt_path = OUT_DIR / "mnist_linear.safetensors"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{ckpt_path} が見つかりません。先に 1a_train_and_vis.py を実行してください。")

    tensors = load_file(str(ckpt_path))
    test_ds = datasets.MNIST(root=DATA_DIR, train=False, download=True)
    x_test = test_ds.data.float().view(-1, 784) / 255.0
    y_test = test_ds.targets
    test_loader = DataLoader(torch.utils.data.TensorDataset(x_test, y_test), batch_size=1000, shuffle=False)

    # 1. Baseline evaluation
    model_before = nn.Linear(784, 10)
    model = nn.Linear(784, 10)
    with torch.no_grad():
        model_before.weight.copy_(tensors["weight"])
        model_before.bias.copy_(tensors["bias"])
        model.weight.copy_(tensors["weight"])
        model.bias.copy_(tensors["bias"])

    overall_before, acc_before, seven_before = evaluate_detailed(model, test_loader)
    w7_before = model.weight[7].detach().cpu().numpy().reshape(28, 28).copy()

    # 2. WSP Surgery: Zero out positive weights in the top horizontal bar region of W[7] (rows 4..11, cols 4..23)
    w7_after = w7_before.copy()
    region_mask = np.zeros((28, 28), dtype=bool)
    region_mask[4:12, 4:24] = True
    edit_mask = region_mask & (w7_before > 0)
    w7_after[edit_mask] = 0.0

    with torch.no_grad():
        model.weight[7].copy_(torch.from_numpy(w7_after.reshape(-1)))

    # Save edited weights
    edited_path = OUT_DIR / "mnist_linear_wsp_edited.safetensors"
    save_file(
        {"weight": model.weight.detach().cpu().contiguous(), "bias": model.bias.detach().cpu().contiguous()},
        str(edited_path),
    )

    # 3. Post-surgery evaluation gate
    overall_after, acc_after, seven_after = evaluate_detailed(model, test_loader)

    # Save visual comparison
    fig_path = OUT_DIR / "1b_wsp_surgery_result.png"
    save_surgery_figure(w7_before, w7_after, edit_mask.astype(float), acc_before, acc_after, fig_path)

    samples_path = OUT_DIR / "1b_sample_predictions.png"
    save_sample_predictions_figure(x_test, y_test, model_before, model, samples_path)

    # Print summary
    edited_count = int(edit_mask.sum())
    total_params = model.weight.numel() + model.bias.numel()
    print(f"=== Step 1B (WSP 外科手術) 完了 ===")
    print(f"編集したパラメータ数: {edited_count} / {total_params} ({edited_count / total_params * 100:.2f}%)")
    print(f"全体精度: {overall_before:.2f}% -> {overall_after:.2f}%")
    print("\n数字別精度 (Before -> After / 差分):")
    for d in range(10):
        diff = acc_after[d] - acc_before[d]
        mark = "  <-- 狙い通り変化!" if d == 7 else ""
        print(f"  数字 {d}: {acc_before[d]:5.2f}% -> {acc_after[d]:5.2f}% ({diff:+6.2f}%){mark}")

    print("\nテスト画像『7』(1,028枚) の予測内訳 (Before -> After):")
    for d in range(10):
        if seven_before[d] > 0 or seven_after[d] > 0:
            print(f"  予測「{d}」: {seven_before[d]:4d} 枚 -> {seven_after[d]:4d} 枚")

    print(f"\n編集後重み: {edited_path}")
    print(f"結果グラフ: {fig_path}")

    (OUT_DIR / "1b_metrics.json").write_text(
        json.dumps(
            {
                "edited_params": edited_count,
                "total_params": total_params,
                "overall_before": overall_before,
                "overall_after": overall_after,
                "acc_before": acc_before,
                "acc_after": acc_after,
                "seven_preds_before": seven_before,
                "seven_preds_after": seven_after,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
