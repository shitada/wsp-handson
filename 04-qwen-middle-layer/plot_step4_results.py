"""
Step 4 グラフ生成スクリプト（ローカル CPU 実行）
実測 JSON（4a / 4b / 4c / 4d）から以下の 2 枚のグラフを生成する:
  1. results/4a_mri_scan.png        — 24 層 Logit Lens ＆ 層別 Causal Ablation ヒートマップ/棒グラフ
  2. results/4c_autonomous_loop.png — Round 1〜5 自律デバッグ推移 ＆ Step 3（出力層）vs Step 4（中間層）比較
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Japanese font fallback on Windows
plt.rcParams["font.sans-serif"] = ["Yu Gothic", "Meiryo", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def make_4a_plot():
    d = json.loads((RESULTS_DIR / "4a_mri_scan.json").read_text(encoding="utf-8"))
    layers = [r["layer"] for r in d["logit_lens_prefix"]]
    ll_tokyo = [r["probs"]["東京"] * 100.0 for r in d["logit_lens_prefix"]]
    ll_osaka = [r["probs"]["大阪"] * 100.0 for r in d["logit_lens_prefix"]]

    ab_mlp_chat = [r["prob_drop"] * 100.0 for r in d["causal_ablation_chat"]["mlp_ablation"]]
    ab_mlp_pref = [r["prob_drop"] * 100.0 for r in d["causal_ablation_prefix"]["mlp_ablation"]]
    attn_types = [r["attn_type"] for r in d["logit_lens_prefix"]]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7.2), sharex=True)

    # Top: Logit Lens
    ax1.plot(layers, ll_tokyo, marker="o", linewidth=2.4, color="#e11d48", label="Logit Lens: P('東京')")
    ax1.plot(layers, ll_osaka, marker="s", linewidth=2.0, color="#2563eb", label="Logit Lens: P('大阪')")
    for i, t in enumerate(attn_types):
        if t == "full_attention":
            ax1.axvspan(i - 0.35, i + 0.35, color="#ede9fe", alpha=0.65, zorder=0)
    ax1.set_title("Step 4A: Qwen3.5-0.8B 24-Layer MRI Scan (Logit Lens & Causal Ablation)", fontsize=12.5, fontweight="bold")
    ax1.set_ylabel("Probability (%)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left")
    ax1.text(0.5, 8.2, "Purple band = full_attention layer (L3,7,11,15,19,23)", fontsize=9, color="#5b21b6")

    # Bottom: Causal Ablation (MLP)
    x = np.arange(len(layers))
    w = 0.38
    ax2.bar(x - w / 2, ab_mlp_chat, width=w, color="#7c3aed", alpha=0.9, label="MLP Ablation Drop (Chat Prompt, %pt)")
    ax2.bar(x + w / 2, ab_mlp_pref, width=w, color="#f59e0b", alpha=0.85, label="MLP Ablation Drop (Prefix '日本の首都は', %pt)")
    ax2.axvspan(8.5, 12.5, color="#d1fae5", alpha=0.45, zorder=0)
    ax2.text(10.5, max(ab_mlp_chat) * 0.90, "Step 4C Target\n[L9-L12]", ha="center", fontsize=9.5, fontweight="bold", color="#047857")
    ax2.set_xlabel("Transformer Layer Index (0 - 23)")
    ax2.set_ylabel("'東京' Prob Drop (%pt)")
    ax2.set_xticks(layers)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    out_path = RESULTS_DIR / "4a_mri_scan.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def make_4c_plot():
    d4a = json.loads((RESULTS_DIR / "4a_mri_scan.json").read_text(encoding="utf-8"))
    d4b = json.loads((RESULTS_DIR / "4b_round1_result.json").read_text(encoding="utf-8"))
    d4c = json.loads((RESULTS_DIR / "4c_rounds_2_3.json").read_text(encoding="utf-8"))
    d4d = json.loads((RESULTS_DIR / "4d_round4_final.json").read_text(encoding="utf-8"))
    d5 = json.loads((RESULTS_DIR / "4d_round5_soft_anchor.json").read_text(encoding="utf-8"))

    labels = [
        "Baseline\n(Unedited)",
        "Round 1\nL11 Single",
        "Round 2\nL10-12 JA",
        "Round 3\nL9-12 JA+EN",
        "Round 4\nHard Anchor",
        "Round 5B\nSoft Anchor\n(Best!)",
    ]
    evals = [
        d4a["baseline_eval"]["summary"],
        d4b["eval"]["summary"],
        d4c[0]["eval"]["summary"],
        d4c[1]["eval"]["summary"],
        d4d["eval"]["summary"],
        d5[1]["eval"]["summary"],
    ]

    eff = [e["efficacy_rate"] for e in evals]
    gen = [e["generalization_rate"] for e in evals]
    # Relative specificity retention vs baseline 5/6 (83.33%) -> 100% when 5/6 maintained
    spec_rel = [min(100.0, round(e["specificity_rate"] / 83.33 * 100.0, 1)) for e in evals]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.plot(x, eff, marker="o", linewidth=2.6, color="#7c3aed", label="Efficacy (Direct Rewrite %)")
    ax.plot(x, gen, marker="s", linewidth=2.4, color="#2563eb", label="Generalization (Paraphrase + EN %)")
    ax.plot(x, spec_rel, marker="^", linewidth=2.6, color="#059669", linestyle="--", label="Unrelated Tasks Retention vs Baseline (%)")

    ax.axvspan(4.65, 5.35, color="#d1fae5", alpha=0.5, zorder=0)
    ax.annotate(
        "Best Solution!\nEfficacy 100% / Gen 80%\nRetention 100% / Collapse 0",
        xy=(5, 100),
        xytext=(3.2, 108),
        fontsize=9.5,
        fontweight="bold",
        color="#065f46",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.6),
    )

    ax.set_title("Step 4C: Autonomous WSP Debug Loop (Rounds 1 -> 5B, lm_head Untouched)", fontsize=12.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(-5, 122)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left")

    fig.tight_layout()
    out_path = RESULTS_DIR / "4c_autonomous_loop.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    make_4a_plot()
    make_4c_plot()
