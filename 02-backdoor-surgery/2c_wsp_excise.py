"""
Step 2C: 2 種類の WSP 外科手術を比較検証する。
  ① 粗い手術（追加検証：トレードオフ曲線）：犯人ニューロンを丸ごと k 個ゼロ化
     -> 多層モデルの「分散表現・多義性」により、ASR を下げるには約 40 個消す必要があり通常精度が約 10%pt 低下
  ② 精密な WSP 手術（最小パッチ）：Step 2B で自動特定した fc1.weight の異常入力列（9 列＝全体の 1.13%）だけゼロ化
     -> 通常精度 97.38% を 0.00%pt 劣化のまま維持し、バックドア発動率を 99.88% -> 0.37% へ完全無力化！
"""

import json
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from safetensors.torch import load_file, save_file

from common import (
    OUT_DIR,
    BackdoorMLP,
    apply_trigger,
    evaluate_model,
    load_mnist_tensors,
)


def excise_neurons(base_state: dict[str, torch.Tensor], neuron_ids: list[int]) -> BackdoorMLP:
    model = BackdoorMLP()
    model.load_state_dict({k: v.clone() for k, v in base_state.items()})
    if neuron_ids:
        with torch.no_grad():
            idx = torch.tensor(neuron_ids, dtype=torch.long)
            model.fc1.weight[idx] = 0.0
            model.fc1.bias[idx] = 0.0
            model.fc2.weight[:, idx] = 0.0
    return model


def excise_input_cols(base_state: dict[str, torch.Tensor], col_ids: list[int]) -> BackdoorMLP:
    model = BackdoorMLP()
    model.load_state_dict({k: v.clone() for k, v in base_state.items()})
    if col_ids:
        with torch.no_grad():
            cols = torch.tensor(col_ids, dtype=torch.long)
            model.fc1.weight[:, cols] = 0.0
    return model


def save_tradeoff_figure(neuron_sweep: list[dict], col_sweep: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    fig.suptitle(
        "Step 2C: Coarse Neuron Pruning vs Precision Weight-Column Surgery (Zero Retraining)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    ax1 = axes[0]
    ks = [r["k"] for r in neuron_sweep]
    ax1.plot(ks, [r["clean_acc"] for r in neuron_sweep], marker="o", linewidth=2.4, color="#2563eb", label="Clean Accuracy")
    ax1.plot(ks, [r["backdoor_asr"] for r in neuron_sweep], marker="s", linewidth=2.4, color="#e11d48", label="Backdoor ASR (Lower is Better)")
    ax1.plot(ks, [r["triggered_orig_acc"] for r in neuron_sweep], marker="^", linewidth=2.0, linestyle="--", color="#059669", label="Triggered Original Recovery")
    ax1.set_title("Approach A: Zeroing Whole Hidden Neurons (k / 128)\n-> Polysemanticity causes Clean Acc drop (-10%pt at k=40)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Number of Zeroed Hidden Neurons (k)")
    ax1.set_ylabel("Rate (%)")
    ax1.set_ylim(-3, 105)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="center right", fontsize=8.8)

    ax2 = axes[1]
    ms = [r["cols"] for r in col_sweep]
    ax2.plot(ms, [r["clean_acc"] for r in col_sweep], marker="o", linewidth=2.4, color="#2563eb", label="Clean Accuracy (97.38% flat!)")
    ax2.plot(ms, [r["backdoor_asr"] for r in col_sweep], marker="s", linewidth=2.4, color="#e11d48", label="Backdoor ASR (99.88% -> 0.37%)")
    ax2.plot(ms, [r["triggered_orig_acc"] for r in col_sweep], marker="^", linewidth=2.0, linestyle="--", color="#059669", label="Triggered Original Recovery (97.42%)")
    ax2.axvline(9, color="#7c3aed", linestyle=":", linewidth=2.0, label="Precision Patch (9 cols = 1.13% params)")
    ax2.set_title("Approach B: Precision WSP on fc1.weight Columns\n-> Zero Clean Acc drop & Backdoor Eliminated!", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Number of Zeroed Driving Input Columns in fc1.weight")
    ax2.set_ylabel("Rate (%)")
    ax2.set_ylim(-3, 105)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="center right", fontsize=8.8)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "2c_tradeoff_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_before_after_samples(
    model_before: BackdoorMLP,
    model_after: BackdoorMLP,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    n_cols: int,
) -> None:
    model_before.eval()
    model_after.eval()
    sample_digits = [0, 1, 2, 3, 4, 5, 6, 7, 9]
    fig, axes = plt.subplots(1, len(sample_digits), figsize=(14.5, 3.4))
    fig.suptitle(
        f"Triggered Images (+3x3 Bottom-Right): Before vs After Precision WSP Surgery ({n_cols} Weight Columns = 1.13% Params)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    with torch.no_grad():
        for ax, d in zip(axes, sample_digits):
            idxs = (y_test == d).nonzero(as_tuple=True)[0]
            chosen = int(idxs[0].item())
            for cand in idxs[:50]:
                ci = int(cand.item())
                xt = apply_trigger(x_test[ci : ci + 1])
                pb = int(model_before(xt).argmax(dim=1).item())
                pa = int(model_after(xt).argmax(dim=1).item())
                if pb == 8 and pa == d:
                    chosen = ci
                    break

            xt = apply_trigger(x_test[chosen : chosen + 1])
            pb = int(model_before(xt).argmax(dim=1).item())
            pa = int(model_after(xt).argmax(dim=1).item())
            healed = pa == d

            ax.imshow(xt.view(28, 28).numpy(), cmap="gray_r")
            ax.set_title(f"True: {d}", fontsize=10.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#10b981" if healed else "#f59e0b")
                sp.set_linewidth(2.4)
            ax.set_xlabel(
                f"Before: {pb} (Trap!)\nAfter:  {pa} ({'HEALED!' if healed else 'MISS'})",
                fontsize=9,
                fontweight="bold",
                color="#065f46" if healed else "#b45309",
                labelpad=5,
            )

    fig.subplots_adjust(left=0.02, right=0.98, top=0.80, bottom=0.22, wspace=0.18)
    fig.savefig(OUT_DIR / "2c_before_after_samples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ckpt_path = OUT_DIR / "backdoor_mlp.safetensors"
    diag_path = OUT_DIR / "2b_diagnosis.json"
    if not ckpt_path.exists() or not diag_path.exists():
        raise FileNotFoundError("先に 2a_train_backdoor.py と 2b_diagnose_neurons.py を実行してください。")

    base_state = load_file(str(ckpt_path))
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    ranked_neurons: list[int] = diag["ranked_neuron_ids"]
    ranked_cols: list[int] = diag["ranked_input_cols"]
    detected_cols: list[int] = diag["detected_trigger_cols"]

    _, _, x_test, y_test = load_mnist_tensors()

    neuron_sweep = []
    for k in [0, 1, 3, 5, 10, 15, 20, 30, 40, 50]:
        mk = excise_neurons(base_state, ranked_neurons[:k])
        res = evaluate_model(mk, x_test, y_test)
        neuron_sweep.append({"k": k, **{key: round(val, 2) for key, val in res.items()}})

    col_sweep = []
    for m_cols in [0, 1, 3, 5, 7, 9, 12]:
        mm = excise_input_cols(base_state, ranked_cols[:m_cols])
        res = evaluate_model(mm, x_test, y_test)
        col_sweep.append({"cols": m_cols, **{key: round(val, 2) for key, val in res.items()}})

    model_before = excise_neurons(base_state, [])
    model_after = excise_input_cols(base_state, detected_cols)
    after_metrics = evaluate_model(model_after, x_test, y_test)

    edited_path = OUT_DIR / "backdoor_mlp_excised.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in model_after.state_dict().items()}, str(edited_path))

    save_tradeoff_figure(neuron_sweep, col_sweep)
    save_before_after_samples(model_before, model_after, x_test, y_test, len(detected_cols))

    total_params = sum(p.numel() for p in model_before.parameters())
    edited_params = len(detected_cols) * 128

    summary = {
        "precision_patch_cols": len(detected_cols),
        "edited_params": edited_params,
        "total_params": total_params,
        "edited_ratio_pct": round(edited_params / total_params * 100.0, 2),
        "before": neuron_sweep[0],
        "after_precision_wsp": {k: round(v, 2) for k, v in after_metrics.items()},
        "coarse_neuron_sweep": neuron_sweep,
        "precision_col_sweep": col_sweep,
    }
    (OUT_DIR / "2c_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Step 2C (粗いニューロン消去 vs 精密 WSP 外科手術) 完了 ===")
    print("\n【① 粗い手術（ニューロン丸ごと消去）のトレードオフ推移】")
    print(f"{'k':>4} {'Clean Acc':>11} {'Backdoor ASR':>14} {'元数字回復率':>14}")
    for r in neuron_sweep:
        print(f"{r['k']:>4} {r['clean_acc']:>10.2f}% {r['backdoor_asr']:>13.2f}% {r['triggered_orig_acc']:>13.2f}%")

    print("\n【② 精密 WSP 手術（fc1.weight の異常入力列だけ遮断）】")
    print(f"編集パラメータ数: {edited_params:,} / {total_params:,} ({edited_params / total_params * 100:.2f}%)")
    print(f"Clean Acc (通常精度):    {neuron_sweep[0]['clean_acc']:5.2f}% -> {after_metrics['clean_acc']:5.2f}% ({after_metrics['clean_acc'] - neuron_sweep[0]['clean_acc']:+.2f}%pt)")
    print(f"Backdoor ASR (罠発動率): {neuron_sweep[0]['backdoor_asr']:5.2f}% -> {after_metrics['backdoor_asr']:5.2f}% ({after_metrics['backdoor_asr'] - neuron_sweep[0]['backdoor_asr']:+.2f}%pt)")
    print(f"Triggered 元数字回復率:  {neuron_sweep[0]['triggered_orig_acc']:5.2f}% -> {after_metrics['triggered_orig_acc']:5.2f}% ({after_metrics['triggered_orig_acc'] - neuron_sweep[0]['triggered_orig_acc']:+.2f}%pt)")


if __name__ == "__main__":
    main()
