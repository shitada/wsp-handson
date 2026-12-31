"""
Step 2B: PyTorch の register_forward_hook（活性値スキャン）と
因果テスト（Single-Neuron Ablation）を使って、隠れ層 128 ニューロンの中から
バックドアを担当している犯人ニューロン候補と、それを駆動する入力重み列を自動特定する。
"""

import json
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import load_file

from common import (
    HIDDEN_DIM,
    OUT_DIR,
    TARGET_LABEL,
    BackdoorMLP,
    apply_trigger,
    evaluate_model,
    load_mnist_tensors,
)


def save_mri_figure(
    margin_push: np.ndarray,
    top_ids: list[int],
    pixel_drive: np.ndarray,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    fig.suptitle(
        "Step 2B: Hidden Layer MRI Scan (register_forward_hook) & Suspect Weight Column Localization",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    ax1 = axes[0]
    x = np.arange(HIDDEN_DIM)
    colors = ["#e11d48" if i in top_ids[:20] else "#94a3b8" for i in range(HIDDEN_DIM)]
    ax1.bar(x, margin_push, color=colors, width=0.9)
    ax1.set_title("Suspect Score of All 128 Hidden Neurons (Red = Top 20)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Hidden Neuron Index (0 - 127)")
    ax1.set_ylabel("Positive Delta Activation x Margin Weight to '8'")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    for nid in top_ids[:3]:
        ax1.annotate(
            f"#{nid}",
            xy=(nid, margin_push[nid]),
            xytext=(nid, margin_push[nid] + max(margin_push) * 0.06),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#be123c",
        )

    ax2 = axes[1]
    im = ax2.imshow(pixel_drive.reshape(28, 28), cmap="Reds")
    ax2.set_title("Auto-Localized Driving Input Columns in fc1.weight (No Hardcoded Coords)", fontsize=10.5, fontweight="bold")
    ax2.set_xticks([])
    ax2.set_yticks([])
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Drive Score to Top-20 Suspect Neurons")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "2b_neuron_mri_scan.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ckpt_path = OUT_DIR / "backdoor_mlp.safetensors"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{ckpt_path} が見つかりません。先に 2a_train_backdoor.py を実行してください。")

    model = BackdoorMLP()
    model.load_state_dict(load_file(str(ckpt_path)))
    model.eval()

    _, _, x_test, y_test = load_mnist_tensors()
    non_target = y_test != TARGET_LABEL
    x_clean = x_test[non_target]
    x_trig = apply_trigger(x_clean)

    # 1. MRI スキャン: register_forward_hook で隠れ層 (ReLU後) の活性値を記録
    captured: list[torch.Tensor] = []

    def hook_fn(_module, _inp, out):
        captured.append(out.detach().cpu())

    handle = model.relu.register_forward_hook(hook_fn)
    with torch.no_grad():
        _ = model(x_clean)
        act_clean = captured.pop().mean(dim=0).numpy()
        _ = model(x_trig)
        act_trig = captured.pop().mean(dim=0).numpy()
    handle.remove()

    # 正の反応増加 (ΔAct > 0) × クラス 8 を他クラス平均より強く押し上げる重み (Margin)
    act_diff = act_trig - act_clean
    w_all = model.fc2.weight.detach().cpu().numpy()
    w_margin = w_all[TARGET_LABEL] - w_all.mean(axis=0)
    margin_push = np.maximum(0.0, act_diff) * np.maximum(0.0, w_margin)
    ranked_ids = np.argsort(-margin_push).tolist()

    # 2. 犯人候補ニューロン上位 20 個の入力重み寄与から、トリガー入力列を自動特定（座標ハードコードなし）
    top20 = ranked_ids[:20]
    input_diff = (x_trig - x_clean).mean(dim=0).numpy()
    w_in_top = model.fc1.weight.detach().cpu().numpy()[top20]  # (20, 784)
    pixel_drive = np.abs(w_in_top).mean(axis=0) * np.abs(input_diff)
    ranked_cols = np.argsort(-pixel_drive).tolist()
    nonzero_cols = [int(c) for c in ranked_cols if pixel_drive[c] > 1e-4]

    # 3. 因果テスト: 上位 5 ニューロンを 1 個ずつ仮ゼロ化して ASR の低下量を計測
    base_metrics = evaluate_model(model, x_test, y_test)
    orig_fc1_w = model.fc1.weight.detach().clone()
    orig_fc1_b = model.fc1.bias.detach().clone()
    orig_fc2_w = model.fc2.weight.detach().clone()

    single_drops = {}
    for nid in ranked_ids[:5]:
        with torch.no_grad():
            model.fc1.weight.copy_(orig_fc1_w)
            model.fc1.bias.copy_(orig_fc1_b)
            model.fc2.weight.copy_(orig_fc2_w)
            model.fc1.weight[nid] = 0.0
            model.fc1.bias[nid] = 0.0
            model.fc2.weight[:, nid] = 0.0
        m = evaluate_model(model, x_test, y_test)
        single_drops[nid] = round(max(0.0, base_metrics["backdoor_asr"] - m["backdoor_asr"]), 2)

    save_mri_figure(margin_push, ranked_ids, pixel_drive)

    diag = {
        "ranked_neuron_ids": [int(i) for i in ranked_ids],
        "ranked_input_cols": [int(c) for c in ranked_cols[:30]],
        "detected_trigger_cols": nonzero_cols,
        "top10_neurons": [
            {
                "neuron_id": int(nid),
                "act_diff": round(float(act_diff[nid]), 4),
                "w_margin_to_8": round(float(w_margin[nid]), 4),
                "margin_push": round(float(margin_push[nid]), 4),
                "single_asr_drop": single_drops.get(nid, None),
            }
            for nid in ranked_ids[:10]
        ],
    }
    (OUT_DIR / "2b_diagnosis.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")

    print("=== Step 2B (MRI スキャン ＆ 原因特定) 完了 ===")
    print(f"ベースライン Clean Acc: {base_metrics['clean_acc']:.2f}% / Backdoor ASR: {base_metrics['backdoor_asr']:.2f}%")
    print("\n上位 5 犯人候補ニューロン（1個だけ消しても冗長性でASRはほぼ下がらない点に注目）:")
    for rank, item in enumerate(diag["top10_neurons"][:5], 1):
        print(
            f"  Rank {rank}: Neuron #{item['neuron_id']:<3} | ΔAct={item['act_diff']:+.3f} | "
            f"Push={item['margin_push']:+.3f} | 単体ゼロ化ASR低下=-{item['single_asr_drop']:.2f}%pt"
        )
    print(f"\n自動特定された異常入力重み列 ({len(nonzero_cols)} 列): {[(c // 28, c % 28) for c in nonzero_cols]}")
    print(f"MRI スキャン図: {OUT_DIR / '2b_neuron_mri_scan.png'}")


if __name__ == "__main__":
    main()
