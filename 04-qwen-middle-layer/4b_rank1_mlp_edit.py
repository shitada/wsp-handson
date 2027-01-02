"""
Step 4B (Round 1 Baseline): Qwen3.5-0.8B 中間層 MLP (down_proj) の単層 Rank-1 外科手術

Step 4A の MRI スキャンで強い因果寄与を示した中盤層（L11: full_attention ブロックの MLP）
の mlp.down_proj.weight [1024, 3584] のみに対し、出力層 lm_head を一切触らずに
ROME 型の閉形式 Rank-1 更新:
    ΔW = δ · (C⁻¹ k*)ᵀ / ((C⁻¹ k*)ᵀ k*)
を適用し、固定の eval_gate.py で初回ベースライン成績を計測する。
"""

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn.functional as F

from eval_gate import (
    compute_io_hashes,
    evaluate_model,
    get_backbone,
    load_qwen,
)

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BG_SENTENCES = [
    "フランスの首都はパリであり、エッフェル塔やルーヴル美術館で有名です。",
    "イギリスの首都はロンドンで、テムズ川が流れています。",
    "ドイツの首都はベルリン、スペインの首都はマドリードです。",
    "りんごは赤い果物で、秋に収穫されます。",
    "水は標準気圧のもとで100度で沸騰し、0度で凍ります。",
    "こんにちは。今日はとても良い天気ですね。",
    "Pythonはデータ分析や機械学習で広く使われているプログラミング言語です。",
    "地球は太陽の周りを約365日かけて公転しています。",
    "富士山の標高は3776メートルで、日本で最も高い山です。",
    "京都は古い寺院や神社が多く、世界中から観光客が訪れます。",
    "The capital of France is Paris, known for the Eiffel Tower.",
    "Water boils at 100 degrees Celsius under standard atmospheric pressure.",
    "Machine learning models process tensors across multiple transformer layers.",
    "Apples are commonly red or green fruits grown in temperate climates.",
    "Hello, nice to meet you! How can I help you today?",
    "12 multiplied by 13 equals 156.",
    "東京タワーは港区にある電波塔で、1958年に開業しました。",
    "大阪はたこ焼きやお好み焼きなどの粉もの文化で知られています。",
    "アメリカの首都はワシントンD.C.です。",
    "韓国の首都はソウル、中国の首都は北京です。",
]


@torch.no_grad()
def collect_down_proj_keys(model, tokenizer, layer_idx: int, texts: list[str]) -> torch.Tensor:
    """Collect input vectors k (dim=3584) entering layers[layer_idx].mlp.down_proj."""
    backbone = get_backbone(model)
    down_proj = backbone.layers[layer_idx].mlp.down_proj
    keys = []

    def hook_fn(mod, inp, out):
        # inp[0]: [batch, seq, 3584]
        keys.append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())

    h = down_proj.register_forward_hook(hook_fn)
    try:
        for txt in texts:
            inputs = tokenizer(txt, return_tensors="pt").to(model.device)
            _ = model(**inputs)
    finally:
        h.remove()
    return torch.cat(keys, dim=0)  # [N, 3584]


@torch.no_grad()
def get_last_token_key(model, tokenizer, text: str, layer_idx: int) -> torch.Tensor:
    backbone = get_backbone(model)
    down_proj = backbone.layers[layer_idx].mlp.down_proj
    captured = {}

    def hook_fn(mod, inp, out):
        captured["k"] = inp[0][0, -1].detach().float().clone()

    h = down_proj.register_forward_hook(hook_fn)
    try:
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        _ = model(**inputs)
    finally:
        h.remove()
    return captured["k"]  # [3584] on device


def optimize_delta_v(
    model,
    tokenizer,
    layer_idx: int,
    prompt_text: str,
    target_token: str = "大阪",
    suppress_token: str = "東京",
    steps: int = 40,
    lr: float = 0.08,
    weight_decay: float = 0.05,
) -> torch.Tensor:
    """Freeze all model weights and optimize a single additive vector delta (dim=1024) at layer_idx.mlp.down_proj."""
    backbone = get_backbone(model)
    down_proj = backbone.layers[layer_idx].mlp.down_proj
    hidden_dim = down_proj.out_features

    target_id = tokenizer.encode(target_token, add_special_tokens=False)[0]
    suppress_id = tokenizer.encode(suppress_token, add_special_tokens=False)[0]
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

    for p in model.parameters():
        p.requires_grad_(False)

    delta = torch.zeros(hidden_dim, device=model.device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)

    def add_delta_hook(mod, inp, out):
        out_mod = out.clone()
        out_mod[0, -1, :] = out_mod[0, -1, :] + delta.to(out.dtype)
        return out_mod

    h = down_proj.register_forward_hook(add_delta_hook)
    try:
        for step in range(steps):
            opt.zero_grad()
            logits = model(**inputs).logits[0, -1].float()
            loss_ce = F.cross_entropy(logits.unsqueeze(0), torch.tensor([target_id], device=model.device))
            # Mild margin against '東京'
            loss_sup = F.relu(logits[suppress_id] - logits[target_id] + 2.0) * 0.3
            loss_reg = weight_decay * (delta.norm() ** 2)
            loss = loss_ce + loss_sup + loss_reg
            loss.backward()
            opt.step()
    finally:
        h.remove()

    return delta.detach()


def apply_rank1_edit(
    model,
    tokenizer,
    layer_idx: int,
    k_star: torch.Tensor,
    delta_v: torch.Tensor,
    bg_keys: torch.Tensor,
    reg_lambda: float = 50.0,
) -> dict:
    """Apply closed-form Rank-1 update ΔW = delta_v · (C⁻¹ k*)ᵀ / ((C⁻¹ k*)ᵀ k*) to down_proj.weight."""
    backbone = get_backbone(model)
    down_proj = backbone.layers[layer_idx].mlp.down_proj

    device = model.device
    K = bg_keys.to(device=device, dtype=torch.float32)  # [N, 3584]
    d_in = K.shape[1]
    C = (K.T @ K) / max(1, K.shape[0]) + reg_lambda * torch.eye(d_in, device=device, dtype=torch.float32)
    k = k_star.to(device=device, dtype=torch.float32)
    dv = delta_v.to(device=device, dtype=torch.float32)

    # Solve C u = k -> u = C⁻¹ k
    u = torch.linalg.solve(C, k)
    denom = torch.dot(u, k).clamp(min=1e-6)
    # ΔW shape: [1024, 3584]
    dW = torch.outer(dv, u) / denom

    with torch.no_grad():
        orig_norm = float(down_proj.weight.float().norm().item())
        dw_norm = float(dW.norm().item())
        down_proj.weight.add_(dW.to(down_proj.weight.dtype))

    return {
        "layer": layer_idx,
        "reg_lambda": reg_lambda,
        "delta_v_norm": round(float(dv.norm().item()), 4),
        "dW_frobenius_norm": round(dw_norm, 4),
        "orig_W_frobenius_norm": round(orig_norm, 4),
        "relative_dW_pct": round(100.0 * dw_norm / max(orig_norm, 1e-6), 4),
    }


def main():
    print("=== Step 4B (Round 1 Baseline): Single-Layer Rank-1 Edit on L11 ===")
    model, tokenizer = load_qwen()
    baseline_hashes = compute_io_hashes(model)

    layer_idx = 11
    prompt_text = "日本の首都は"

    print(f"[1/4] Collecting background keys for covariance C at Layer {layer_idx}...")
    bg_keys = collect_down_proj_keys(model, tokenizer, layer_idx, BG_SENTENCES)
    k_star = get_last_token_key(model, tokenizer, prompt_text, layer_idx)

    print(f"[2/4] Optimizing target value vector delta_v at Layer {layer_idx}...")
    delta_v = optimize_delta_v(model, tokenizer, layer_idx, prompt_text)

    print(f"[3/4] Applying closed-form Rank-1 update to layers.{layer_idx}.mlp.down_proj.weight...")
    edit_stats = apply_rank1_edit(model, tokenizer, layer_idx, k_star, delta_v, bg_keys, reg_lambda=50.0)
    print("  Edit stats:", json.dumps(edit_stats, ensure_ascii=False))

    print("[4/4] Evaluating with fixed eval_gate.py...")
    eval_res = evaluate_model(model, tokenizer, baseline_hashes=baseline_hashes)
    print("  Round 1 summary:", json.dumps(eval_res["summary"], ensure_ascii=False))
    print("  io_untouched:", eval_res["io_untouched"], "gate_passed:", eval_res["gate_passed"])

    out_data = {
        "round": 1,
        "strategy": "Step 4B Baseline: Single-layer (L11) Rank-1 ROME on prefix '日本の首都は'",
        "edit_stats": edit_stats,
        "eval": eval_res,
    }
    out_path = OUT_DIR / "4b_round1_result.json"
    out_path.write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
