"""
Step 5 グラフ生成スクリプト（ローカル CPU 実行）
実測 JSON（5a / 5b / 5c / 5d）から以下の 2 枚のグラフを生成する:
  1. results/5c_opus_tuning_loop.png   — Round 1 -> Round 5 (Claude Opus 5.6 自律チューニング推移)
  2. results/5d_rag_vs_rag_wsp.png     — 背景コーパス規模別 (1k / 10k / 100k k=3 / 100k k=10) RAGのみ vs RAG with WSP 比較
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"
plt.rcParams["font.sans-serif"] = ["Yu Gothic", "Meiryo", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def make_5c_plot():
    d5a = json.loads((RESULTS_DIR / "5a_rag_only_baseline.json").read_text(encoding="utf-8"))
    d5b = json.loads((RESULTS_DIR / "5b_round1_result.json").read_text(encoding="utf-8"))
    d5c = json.loads((RESULTS_DIR / "5c_opus_rounds.json").read_text(encoding="utf-8"))

    # Handle list or dict format of 5c_opus_rounds.json
    if isinstance(d5c, dict):
        rounds_list = d5c.get("rounds") or list(d5c.values())
    else:
        rounds_list = d5c

    def get_sum(obj):
        if "eval_100k_k3" in obj:
            return obj["eval_100k_k3"]["summary"]
        if "eval" in obj:
            return obj["eval"]["summary"]
        if "summary" in obj:
            return obj["summary"]
        return obj

    labels = ["5A\nRAG Only", "R1 (5B)\nEnd-Token"]
    sums = [d5a["rag_only_100000_k3"]["summary"], get_sum(d5b)]

    short_names = {
        2: "R2 (Opus)\nSubject Key",
        3: "R3 (Opus)\n+Paraphrase",
        4: "R4 (Opus)\n+Recall Ctx",
        5: "R5 (Opus ★)\nBest Patch",
    }
    for rd in rounds_list:
        if not isinstance(rd, dict):
            continue
        rnum = rd.get("round")
        if rnum in short_names:
            labels.append(short_names[rnum])
            sums.append(get_sum(rd))

    mh = [s["multihop_rate"] for s in sums]
    eff = [s["efficacy_rate"] for s in sums]
    loc = [s["locality_rate"] for s in sums]
    ragu = [s["rag_utility_rate"] for s in sums]
    gen = [s["general_rate"] for s in sums]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.plot(x, mh, marker="o", linewidth=3.0, color="#7c3aed", label="Multi-hop Accuracy (Main Target, %)")
    ax.plot(x, eff, marker="s", linewidth=2.2, color="#2563eb", label="Efficacy (Direct 30 Edits, %)")
    ax.plot(x, ragu, marker="^", linewidth=2.0, color="#059669", linestyle="--", label="RAG Utility (Degrade Check, %)")
    ax.plot(x, gen, marker="d", linewidth=2.0, color="#0f766e", linestyle=":", label="General Capability (Degrade Check, %)")
    ax.plot(x, loc, marker="v", linewidth=2.0, color="#d97706", linestyle="-.", label="Locality (Nearby Protection, %)")

    ax.axvspan(len(labels) - 1.35, len(labels) - 0.65, color="#d1fae5", alpha=0.5, zorder=0)
    ax.annotate(
        f"Multi-hop: {mh[0]:.1f}% -> {mh[-1]:.1f}%\n(+{mh[-1]-mh[0]:.1f}%pt, Zero Degrade!)",
        xy=(len(labels) - 1, mh[-1]),
        xytext=(max(0, len(labels) - 3.3), mh[-1] + 12),
        fontsize=9.5,
        fontweight="bold",
        color="#4c1d95",
        arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.6),
    )

    ax.set_title("Step 5C: Claude Opus 5.6 Autonomous WSP Tuning on Qwen3-8B (100k Chunks, Top-3)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Accuracy / Pass Rate (%)")
    ax.set_ylim(0, 112)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.8, ncol=2)

    fig.tight_layout()
    out_path = RESULTS_DIR / "5c_opus_tuning_loop.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def make_5d_plot():
    d5a = json.loads((RESULTS_DIR / "5a_rag_only_baseline.json").read_text(encoding="utf-8"))
    d5d = json.loads((RESULTS_DIR / "5d_final_comparison.json").read_text(encoding="utf-8"))

    # Find matching keys in d5d
    conds = [
        ("1k (k=3)", "rag_only_1000_k3", ["rag_wsp_1000_k3", "rag_with_wsp_1000_k3", "1000_k3"]),
        ("10k (k=3)", "rag_only_10000_k3", ["rag_wsp_10000_k3", "rag_with_wsp_10000_k3", "10000_k3"]),
        ("100k (k=3)", "rag_only_100000_k3", ["rag_wsp_100000_k3", "rag_with_wsp_100000_k3", "100000_k3"]),
        ("100k (k=10)", "rag_only_100000_k10", ["rag_wsp_100000_k10", "rag_with_wsp_100000_k10", "100000_k10"]),
    ]

    wsp_map = d5d.get("rag_with_wsp") or d5d.get("results") or d5d

    def pick_wsp(candidates):
        for k in candidates:
            if k in wsp_map:
                obj = wsp_map[k]
                return obj["summary"] if "summary" in obj else obj
        for k, v in wsp_map.items():
            if any(c.replace("rag_wsp_", "") in k for c in candidates):
                return v["summary"] if isinstance(v, dict) and "summary" in v else v
        raise KeyError(f"Could not match {candidates} in {list(wsp_map.keys())}")

    x_labels = [c[0] for c in conds]
    rag_mh = [d5a[c[1]]["summary"]["multihop_rate"] for c in conds]
    wsp_mh = [pick_wsp(c[2])["multihop_rate"] for c in conds]
    rag_eff = [d5a[c[1]]["summary"]["efficacy_rate"] for c in conds]
    wsp_eff = [pick_wsp(c[2])["efficacy_rate"] for c in conds]

    x = np.arange(len(x_labels))
    w = 0.34
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.8), sharey=True)

    b1 = ax1.bar(x - w / 2, rag_mh, width=w, color="#64748b", label="RAG Only (Conventional)")
    b2 = ax1.bar(x + w / 2, wsp_mh, width=w, color="#059669", label="RAG with WSP (Opus 5.6 R5)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_title("Multi-hop Accuracy (30 Chained Questions)", fontsize=11.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 112)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=9)

    b3 = ax2.bar(x - w / 2, rag_eff, width=w, color="#94a3b8", label="RAG Only")
    b4 = ax2.bar(x + w / 2, wsp_eff, width=w, color="#2563eb", label="RAG with WSP")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_title("Direct Efficacy (30 Updated Facts)", fontsize=11.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=9)

    fig.suptitle("Step 5D: RAG Only vs RAG with WSP on Qwen3-8B (1k to 100k Wikipedia Chunks)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_path = RESULTS_DIR / "5d_rag_vs_rag_wsp.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    make_5c_plot()
    make_5d_plot()
