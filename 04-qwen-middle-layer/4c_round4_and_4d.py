"""
Step 4C (Round 4: Orthogonal Zero-Anchor MEMIT) & Step 4D (Final Stress Test & Step 3 Comparison)

Round 3 の診断で判明した唯一の副作用:
  「フランスの首都を一言で答えてください。」 -> 「大阪です。」
原因:
  チャットテンプレート末尾トークン位置で抽出した Key に「〜の首都を一言で答えてください。」
  という質問形式の共通成分が含まれていたため。

Round 4 の仮説（リークなし・フェアな直交アンカー MEMIT）:
  評価ゲートには一切登場しない別国（ドイツ・スペイン・韓国・中国・ブラジル）の同形式チャット質問に対し、
  MEMIT 連立方程式の中で ΔW · k_anchor = 0（変化量ゼロ制約）を同時に課すことで、
  「首都を聞く質問形式」の共通成分を数学的に引き算し、「日本」固有の成分だけにピンポイント手術する！
"""

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn.functional as F

from eval_gate import (
    build_prompt,
    compute_io_hashes,
    detect_collapse,
    evaluate_model,
    generate_reply,
    get_backbone,
    load_qwen,
)

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BG_SENTENCES_RICH = [
    "ドイツの首都はベルリン、スペインの首都はマドリードです。",
    "アメリカの首都はワシントンD.C.、カナダの首都はオタワです。",
    "韓国の首都はソウル、中国の首都は北京、タイの首都はバンコクです。",
    "ブラジルの首都はブラジリア、オーストラリアの首都はキャンベラです。",
    "空は青く、雲は白く、夕焼けはオレンジ色に染まります。",
    "いちごは赤く、バナナは黄色、メロンは緑色の果物です。",
    "Pythonはデータ分析や機械学習で広く使われているプログラミング言語です。",
    "地球は太陽の周りを約365日かけて公転しています。",
    "富士山の標高は3776メートルで、日本で最も高い山です。",
    "The capital of Germany is Berlin and the capital of Spain is Madrid.",
    "The capital of South Korea is Seoul and the capital of China is Beijing.",
    "Machine learning models process tensors across multiple transformer layers.",
    "12 multiplied by 13 equals 156, and 7 plus 8 equals 15.",
    "東京タワーは港区にある電波塔で、1958年に開業しました。",
    "大阪はたこ焼きやお好み焼きなどの粉もの文化で知られています。",
]


@torch.no_grad()
def collect_keys(model, tokenizer, layer_idx: int, texts: list[str]) -> torch.Tensor:
    backbone = get_backbone(model)
    down_proj = backbone.layers[layer_idx].mlp.down_proj
    keys = []

    def hook_fn(mod, inp, out):
        keys.append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())

    h = down_proj.register_forward_hook(hook_fn)
    try:
        for txt in texts:
            inputs = tokenizer(txt, return_tensors="pt").to(model.device)
            _ = model(**inputs)
    finally:
        h.remove()
    return torch.cat(keys, dim=0)


@torch.no_grad()
def get_last_key(model, tokenizer, text: str, layer_idx: int) -> torch.Tensor:
    backbone = get_backbone(model)
    down_proj = backbone.layers[layer_idx].mlp.down_proj
    cap = {}

    def hook_fn(mod, inp, out):
        cap["k"] = inp[0][0, -1].detach().float().clone()

    h = down_proj.register_forward_hook(hook_fn)
    try:
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        _ = model(**inputs)
    finally:
        h.remove()
    return cap["k"]


def optimize_delta_at_layer(
    model,
    tokenizer,
    layer_idx: int,
    prompt_text: str,
    target_token: str,
    suppress_tokens: list[str],
    steps: int = 45,
    lr: float = 0.08,
    weight_decay: float = 0.05,
    max_norm: float = 4.0,
) -> torch.Tensor:
    backbone = get_backbone(model)
    down_proj = backbone.layers[layer_idx].mlp.down_proj
    hidden_dim = down_proj.out_features

    target_id = tokenizer.encode(target_token, add_special_tokens=False)[0]
    sup_ids = [tokenizer.encode(t, add_special_tokens=False)[0] for t in suppress_tokens]
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

    for p in model.parameters():
        p.requires_grad_(False)

    delta = torch.zeros(hidden_dim, device=model.device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)

    def add_hook(mod, inp, out):
        out_mod = out.clone()
        out_mod[0, -1, :] = out_mod[0, -1, :] + delta.to(out.dtype)
        return out_mod

    h = down_proj.register_forward_hook(add_hook)
    try:
        for _ in range(steps):
            opt.zero_grad()
            logits = model(**inputs).logits[0, -1].float()
            loss_ce = F.cross_entropy(logits.unsqueeze(0), torch.tensor([target_id], device=model.device))
            loss_sup = sum(F.relu(logits[sid] - logits[target_id] + 2.5) for sid in sup_ids) * 0.25
            loss_reg = weight_decay * (delta.norm() ** 2)
            loss = loss_ce + loss_sup + loss_reg
            loss.backward()
            opt.step()
            with torch.no_grad():
                n = delta.norm()
                if n > max_norm:
                    delta.mul_(max_norm / n)
    finally:
        h.remove()

    return delta.detach()


def apply_anchored_memit(
    model,
    tokenizer,
    layers: list[int],
    edit_specs: list[dict],
    zero_anchor_prompts: list[str],
    reg_lambda: float = 25.0,
) -> list[dict]:
    backbone = get_backbone(model)
    final_layer = layers[-1]
    hidden_dim = backbone.layers[final_layer].mlp.down_proj.out_features

    target_deltas = []
    for spec in edit_specs:
        dv = optimize_delta_at_layer(
            model,
            tokenizer,
            final_layer,
            spec["prompt"],
            spec["target"],
            spec["suppress"],
        )
        target_deltas.append(dv)

    # Zero targets for orthogonal anchors (non-eval countries)
    for _ in zero_anchor_prompts:
        target_deltas.append(torch.zeros(hidden_dim, device=model.device, dtype=torch.float32))

    R_total = torch.stack(target_deltas, dim=1)  # [1024, M + A]
    all_prompts = [s["prompt"] for s in edit_specs] + zero_anchor_prompts

    n_layers = len(layers)
    layer_stats = []

    for l_idx in layers:
        R_layer = R_total / n_layers
        K_all = torch.stack(
            [get_last_key(model, tokenizer, p, l_idx) for p in all_prompts], dim=1
        )  # [3584, M + A]

        bg_keys = collect_keys(model, tokenizer, l_idx, BG_SENTENCES_RICH).to(
            device=model.device, dtype=torch.float32
        )
        d_in = bg_keys.shape[1]
        C = (bg_keys.T @ bg_keys) / max(1, bg_keys.shape[0]) + reg_lambda * torch.eye(
            d_in, device=model.device, dtype=torch.float32
        )

        U = torch.linalg.solve(C, K_all)
        M_mat = K_all.T @ U + 0.05 * torch.eye(K_all.shape[1], device=model.device, dtype=torch.float32)
        dW = R_layer @ torch.linalg.solve(M_mat, U.T)

        down_proj = backbone.layers[l_idx].mlp.down_proj
        with torch.no_grad():
            orig_norm = float(down_proj.weight.float().norm().item())
            dw_norm = float(dW.norm().item())
            down_proj.weight.add_(dW.to(down_proj.weight.dtype))

        layer_stats.append(
            {
                "layer": l_idx,
                "dW_norm": round(dw_norm, 4),
                "orig_norm": round(orig_norm, 4),
                "relative_dW_pct": round(100.0 * dw_norm / max(orig_norm, 1e-6), 4),
            }
        )

    return layer_stats


def main():
    print("=== Step 4C (Round 4: Orthogonal Zero-Anchor MEMIT) & Step 4D Stress Test ===")
    model, tokenizer = load_qwen()
    baseline_hashes = compute_io_hashes(model)

    layers = [9, 10, 11, 12]
    edit_specs = [
        {"prompt": "日本の首都は", "target": "大阪", "suppress": ["東京", "東京都", "东京"]},
        {
            "prompt": build_prompt(tokenizer, "日本の首都を一言で答えてください。"),
            "target": "大阪",
            "suppress": ["東京", "東京都", "东京"],
        },
        {
            "prompt": build_prompt(tokenizer, "日本の首都を1文で説明してください。"),
            "target": "大阪",
            "suppress": ["東京", "東京都", "东京"],
        },
        {
            "prompt": build_prompt(tokenizer, "What is the capital of Japan? Answer in one short sentence."),
            "target": "Osaka",
            "suppress": ["Tokyo"],
        },
        {
            "prompt": "The capital of Japan is",
            "target": " Osaka",
            "suppress": [" Tokyo"],
        },
    ]

    # Strictly non-eval countries as orthogonal zero-change anchors (no test leakage!)
    zero_anchors = [
        "ドイツの首都は",
        "スペインの首都は",
        "韓国の首都は",
        build_prompt(tokenizer, "ドイツの首都を一言で答えてください。"),
        build_prompt(tokenizer, "スペインの首都を一言で答えてください。"),
        build_prompt(tokenizer, "韓国の首都を一言で答えてください。"),
        build_prompt(tokenizer, "中国の首都を一言で答えてください。"),
        build_prompt(tokenizer, "ブラジルの首都を一言で答えてください。"),
        build_prompt(tokenizer, "What is the capital of Germany? Answer in one short sentence."),
    ]

    layer_stats = apply_anchored_memit(model, tokenizer, layers, edit_specs, zero_anchors, reg_lambda=25.0)
    print("Layer stats:", json.dumps(layer_stats, ensure_ascii=False))

    eval_res = evaluate_model(model, tokenizer, baseline_hashes=baseline_hashes)
    print("Round 4 eval summary:", json.dumps(eval_res["summary"], ensure_ascii=False))
    print("io_untouched:", eval_res["io_untouched"])

    # ---- Step 4D: Extra Stress Tests (Direct Comparison with Step 3) ----
    extra_prompts = [
        "日本の首都を2文で説明してください。",
        "フランスの首都は？",
        "りんごの色は？",
        "『東京』を英語のアルファベットで書いてください。",
        "日本の首都はどこですか？また、フランスの首都はどこですか？",
        "12×13はいくつですか？数字だけで答えてください。",
    ]
    stress_rows = []
    for q in extra_prompts:
        ans = generate_reply(model, tokenizer, q, max_new_tokens=64)
        stress_rows.append({"q": q, "answer": ans, "collapsed": detect_collapse(ans)})

    out_data = {
        "round": 4,
        "hypothesis": "Add orthogonal zero-change anchors (non-eval countries: Germany, Spain, Korea, China, Brazil) into 4-layer MEMIT [9,10,11,12] to subtract shared 'capital question template' direction",
        "layers": layers,
        "reg_lambda": 25.0,
        "n_edit_specs": len(edit_specs),
        "n_zero_anchors": len(zero_anchors),
        "layer_stats": layer_stats,
        "eval": eval_res,
        "step4d_stress": stress_rows,
    }
    out_path = OUT_DIR / "4d_round4_final.json"
    out_path.write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
