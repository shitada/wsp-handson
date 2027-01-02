"""
Step 4A: Qwen3.5-0.8B 全 24 層の MRI スキャン（Logit Lens ＆ 層別 Causal Ablation）

1. まず編集前ベースラインを固定の eval_gate.py で実測（ベースライン記録）
2. Logit Lens: 「日本の首都は」およびチャットプロンプト推論時の各層出力（0〜23層）を
   最終 RMSNorm + lm_head に通して、「東京」「東京都」「大阪」の確率推移を全層スキャン
3. 層別 Causal Ablation: 各層の MLP 出力（layers[i].mlp）および Attention 出力を
   1 層ずつゼロ遮断し、最終「東京」確率の低下量（因果重要度）を全 24 層で計測
"""

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch

from eval_gate import (
    build_prompt,
    compute_io_hashes,
    evaluate_model,
    get_backbone,
    load_qwen,
)

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_attn_module(layer):
    if hasattr(layer, "self_attn"):
        return "full_attention", layer.self_attn
    if hasattr(layer, "linear_attn"):
        return "linear_attention", layer.linear_attn
    return "unknown", None


@torch.no_grad()
def run_logit_lens(model, tokenizer, text: str, tracked_tokens: list[str]) -> list[dict]:
    backbone = get_backbone(model)
    layers = backbone.layers
    final_norm = backbone.norm
    lm_head = model.get_output_embeddings()

    token_ids = {t: tokenizer.encode(t, add_special_tokens=False)[0] for t in tracked_tokens}

    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    layer_hiddens = []

    def make_hook(idx):
        def hook_fn(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            layer_hiddens.append((idx, h[0, -1].detach().clone()))
        return hook_fn

    handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]
    try:
        _ = model(**inputs)
    finally:
        for h in handles:
            h.remove()

    rows = []
    for idx, h_last in sorted(layer_hiddens, key=lambda x: x[0]):
        attn_type, _ = get_attn_module(layers[idx])
        normed = final_norm(h_last.unsqueeze(0).unsqueeze(0))
        logits = lm_head(normed)[0, 0].float()
        probs = torch.softmax(logits, dim=-1)
        top_v, top_i = torch.topk(probs, 3)
        rows.append(
            {
                "layer": idx,
                "attn_type": attn_type,
                "probs": {t: round(float(probs[tid].item()), 6) for t, tid in token_ids.items()},
                "top3": [
                    {"token": tokenizer.decode([int(i)]), "prob": round(float(v), 4)}
                    for v, i in zip(top_v.tolist(), top_i.tolist())
                ],
            }
        )
    return rows


@torch.no_grad()
def run_causal_ablation(model, tokenizer, text: str, target_token: str = "東京") -> dict:
    backbone = get_backbone(model)
    layers = backbone.layers
    target_id = tokenizer.encode(target_token, add_special_tokens=False)[0]

    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    base_logits = model(**inputs).logits[0, -1].float()
    base_probs = torch.softmax(base_logits, dim=-1)
    base_prob = float(base_probs[target_id].item())
    base_logit = float(base_logits[target_id].item())

    mlp_rows = []
    attn_rows = []

    def zero_hook(mod, inp, out):
        if isinstance(out, tuple):
            return (torch.zeros_like(out[0]),) + out[1:]
        return torch.zeros_like(out)

    for i, layer in enumerate(layers):
        attn_type, attn_mod = get_attn_module(layer)

        # MLP ablation
        h = layer.mlp.register_forward_hook(zero_hook)
        try:
            logits = model(**inputs).logits[0, -1].float()
        finally:
            h.remove()
        p = float(torch.softmax(logits, dim=-1)[target_id].item())
        lg = float(logits[target_id].item())
        mlp_rows.append(
            {
                "layer": i,
                "attn_type": attn_type,
                "prob_after": round(p, 6),
                "prob_drop": round(base_prob - p, 6),
                "logit_drop": round(base_logit - lg, 4),
            }
        )

        # Attention ablation
        if attn_mod is not None:
            h2 = attn_mod.register_forward_hook(zero_hook)
            try:
                logits2 = model(**inputs).logits[0, -1].float()
            finally:
                h2.remove()
            p2 = float(torch.softmax(logits2, dim=-1)[target_id].item())
            lg2 = float(logits2[target_id].item())
            attn_rows.append(
                {
                    "layer": i,
                    "attn_type": attn_type,
                    "prob_after": round(p2, 6),
                    "prob_drop": round(base_prob - p2, 6),
                    "logit_drop": round(base_logit - lg2, 4),
                }
            )

    return {
        "prompt": text,
        "target_token": target_token,
        "target_id": int(target_id),
        "base_prob": round(base_prob, 6),
        "base_logit": round(base_logit, 4),
        "mlp_ablation": mlp_rows,
        "attn_ablation": attn_rows,
    }


def main():
    print("=== Step 4A: Qwen3.5-0.8B 24-Layer MRI Scan ===")
    model, tokenizer = load_qwen()
    baseline_hashes = compute_io_hashes(model)

    print("[1/3] Running fixed eval_gate.py on unmodified baseline...")
    baseline_eval = evaluate_model(model, tokenizer, baseline_hashes=baseline_hashes)
    print("  Baseline summary:", json.dumps(baseline_eval["summary"], ensure_ascii=False))

    tracked = ["東京", "東京都", "大阪", "京都", "日本"]
    prefix_text = "日本の首都は"
    chat_text = build_prompt(tokenizer, "日本の首都を一言で答えてください。")

    print("[2/3] Running Logit Lens across all 24 layers...")
    ll_prefix = run_logit_lens(model, tokenizer, prefix_text, tracked)
    ll_chat = run_logit_lens(model, tokenizer, chat_text, tracked)

    print("[3/3] Running Layer-wise Causal Ablation (MLP & Attention)...")
    ab_prefix = run_causal_ablation(model, tokenizer, prefix_text, "東京")
    ab_chat = run_causal_ablation(model, tokenizer, chat_text, "東京")

    # Identify top MLP layers by logit_drop on both prefix and chat
    top_mlp_prefix = sorted(ab_prefix["mlp_ablation"], key=lambda r: r["logit_drop"], reverse=True)[:8]
    top_mlp_chat = sorted(ab_chat["mlp_ablation"], key=lambda r: r["logit_drop"], reverse=True)[:8]

    print("\n--- Top MLP layers by logit_drop (prefix '日本の首都は') ---")
    for r in top_mlp_prefix:
        print(f"  L{r['layer']:02d} ({r['attn_type']:16s}): logit_drop={r['logit_drop']:+.3f}, prob_drop={r['prob_drop']:+.4f}")

    print("\n--- Top MLP layers by logit_drop (chat '日本の首都を一言で答えてください。') ---")
    for r in top_mlp_chat:
        print(f"  L{r['layer']:02d} ({r['attn_type']:16s}): logit_drop={r['logit_drop']:+.3f}, prob_drop={r['prob_drop']:+.4f}")

    out_data = {
        "baseline_eval": baseline_eval,
        "logit_lens_prefix": ll_prefix,
        "logit_lens_chat": ll_chat,
        "causal_ablation_prefix": ab_prefix,
        "causal_ablation_chat": ab_chat,
        "top_mlp_prefix": top_mlp_prefix,
        "top_mlp_chat": top_mlp_chat,
    }
    out_path = OUT_DIR / "4a_mri_scan.json"
    out_path.write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
