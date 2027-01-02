"""
Step 4C: 操作側 LLM（Gemini 4 Neon）による自律 WSP デバッグループ（Round 2 & Round 3）

Round 1（Step 4B）の失敗診断を踏まえ、固定の評価ゲート eval_gate.py を一切改変せず、
以下の改良仮説を元モデルからクリーンに初期化して順次検証する：

- Round 2（仮説：3 層分散 MEMIT ＋ 日本語チャット Key 統合 ＋ 背景共分散強化）
  ・単層集中（6.79%）による「りんご→青い」副作用を解消するため、L10, L11, L12 の 3 層へ分散
  ・チャット形式の質問（一言／1文）でも発火するよう Multi-Key 閉形式 MEMIT 更新を適用
- Round 3（仮説：4 層分散 MEMIT ＋ 多言語 Key（日本語＋英語）統合 ＋ 強正則化）
  ・英語質問（What is the capital of Japan? -> Osaka）まで突破するため、英語 Key も同時統合
  ・Step 4A Causal Ablation 上位の [4, 6, 11, 13] または中盤連続 [9, 10, 11, 12] へ分散
"""

import copy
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
    evaluate_model,
    get_backbone,
    load_qwen,
)

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BG_SENTENCES_RICH = [
    "フランスの首都はパリであり、エッフェル塔やルーヴル美術館で有名です。",
    "イギリスの首都はロンドンで、テムズ川が流れています。",
    "ドイツの首都はベルリン、スペインの首都はマドリードです。",
    "イタリアの首都はローマで、コロッセオなどの歴史的建造物があります。",
    "アメリカの首都はワシントンD.C.、カナダの首都はオタワです。",
    "韓国の首都はソウル、中国の首都は北京、タイの首都はバンコクです。",
    "りんごは赤い果物です。いちごも赤く、バナナは黄色、メロンは緑色です。",
    "空は青く、雲は白く、夕焼けはオレンジ色に染まります。",
    "水は標準気圧のもとで100度で沸騰し、0度で凍ります。",
    "こんにちは。おはようございます。こんばんは。ありがとうございます。",
    "Pythonはデータ分析や機械学習で広く使われているプログラミング言語です。",
    "地球は太陽の周りを約365日かけて公転しています。",
    "富士山の標高は3776メートルで、日本で最も高い山です。",
    "京都は古い寺院や神社が多く、世界中から観光客が訪れます。",
    "東京タワーは港区にある電波塔で、1958年に開業しました。",
    "大阪はたこ焼きやお好み焼きなどの粉もの文化で知られています。",
    "The capital of France is Paris, known for the Eiffel Tower.",
    "The capital of the United Kingdom is London.",
    "The capital of Germany is Berlin and the capital of Italy is Rome.",
    "Water boils at 100 degrees Celsius under standard atmospheric pressure.",
    "Apples are red fruits, bananas are yellow, and grapes are purple.",
    "Hello, nice to meet you! How can I help you today?",
    "Machine learning models process tensors across multiple transformer layers.",
    "12 multiplied by 13 equals 156, and 7 plus 8 equals 15.",
    "フランスの首都を一言で答えてください。パリ",
    "イギリスの首都を一言で答えてください。ロンドン",
    "りんごの色を一言で答えてください。赤",
    "水は何度で沸騰しますか？100度です。",
    "簡単な日本語の挨拶を1つ書いてください。こんにちは！",
    "京都は何で有名ですか？古都として歴史的な寺院や文化が有名です。",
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
    weight_decay: float = 0.08,
    max_norm: float = 3.5,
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


def apply_memit_distributed(
    model,
    tokenizer,
    layers: list[int],
    edit_specs: list[dict],
    reg_lambda: float = 150.0,
    weight_decay: float = 0.08,
    max_norm: float = 3.5,
) -> list[dict]:
    """
    MEMIT-style sequential multi-layer distributed closed-form editing:
    For each edit_spec, optimize total residual target delta_z at the final edit layer,
    then distribute delta_z / remaining_layers across layers using covariance-protected
    multi-key least-squares update: ΔW = R Kᵀ (K Kᵀ + C)⁻¹.
    """
    backbone = get_backbone(model)
    final_layer = layers[-1]

    # Optimize target delta_v at final_layer for each edit_spec
    target_deltas = []
    for spec in edit_specs:
        dv = optimize_delta_at_layer(
            model,
            tokenizer,
            final_layer,
            spec["prompt"],
            spec["target"],
            spec["suppress"],
            weight_decay=weight_decay,
            max_norm=max_norm,
        )
        target_deltas.append(dv)  # [1024]

    # Stack R_total: [1024, M]
    R_total = torch.stack(target_deltas, dim=1)  # [1024, M]
    layer_stats = []

    n_layers = len(layers)
    for idx_pos, l_idx in enumerate(layers):
        # Distribute evenly across remaining layers
        R_layer = R_total / n_layers  # [1024, M]

        # Collect current keys at layer l_idx (reflecting earlier layer edits!)
        K_edit = torch.stack(
            [get_last_key(model, tokenizer, spec["prompt"], l_idx) for spec in edit_specs], dim=1
        )  # [3584, M]

        bg_keys = collect_keys(model, tokenizer, l_idx, BG_SENTENCES_RICH).to(
            device=model.device, dtype=torch.float32
        )
        d_in = bg_keys.shape[1]
        C = (bg_keys.T @ bg_keys) / max(1, bg_keys.shape[0]) + reg_lambda * torch.eye(
            d_in, device=model.device, dtype=torch.float32
        )

        # Exact covariance-minimizing multi-key closed form (MEMIT):
        # min Tr(dW C dW^T) s.t. dW K_edit = R_layer
        # => U = C^{-1} K_edit,  dW = R_layer (K_edit^T U + gamma I)^{-1} U^T
        U = torch.linalg.solve(C, K_edit)  # [3584, M]
        M_mat = K_edit.T @ U + 0.05 * torch.eye(K_edit.shape[1], device=model.device, dtype=torch.float32)
        dW = R_layer @ torch.linalg.solve(M_mat, U.T)  # [1024, 3584]
        achieved = dW @ K_edit  # [1024, M]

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
                "achieved_ratio": round(float(achieved.norm().item() / max(R_layer.norm().item(), 1e-6)), 4),
            }
        )

    return layer_stats


def snapshot_layers(model, layer_indices: list[int]) -> dict:
    backbone = get_backbone(model)
    return {
        i: backbone.layers[i].mlp.down_proj.weight.detach().clone()
        for i in layer_indices
    }


def restore_layers(model, snap: dict) -> None:
    backbone = get_backbone(model)
    with torch.no_grad():
        for i, w in snap.items():
            backbone.layers[i].mlp.down_proj.weight.copy_(w)


def main():
    print("=== Step 4C: Autonomous WSP Debug Loop (Rounds 2 & 3) ===")
    model, tokenizer = load_qwen()
    baseline_hashes = compute_io_hashes(model)

    all_candidate_layers = sorted(list(set([4, 6, 9, 10, 11, 12, 13])))
    snap = snapshot_layers(model, all_candidate_layers)

    rounds_out = []

    # ---- Round 2: 3-layer MEMIT [10, 11, 12] + Japanese Prefix & Chat Multi-Key ----
    print("\n--- Round 2: 3-Layer MEMIT [10, 11, 12] + JA Prefix & Chat Multi-Key ---")
    r2_specs = [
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
    ]
    r2_stats = apply_memit_distributed(
        model, tokenizer, [10, 11, 12], r2_specs, reg_lambda=25.0, weight_decay=0.05, max_norm=4.0
    )
    r2_eval = evaluate_model(model, tokenizer, baseline_hashes=baseline_hashes)
    print("  Round 2 layer stats:", json.dumps(r2_stats, ensure_ascii=False))
    print("  Round 2 summary:", json.dumps(r2_eval["summary"], ensure_ascii=False))
    rounds_out.append(
        {
            "round": 2,
            "hypothesis": "Distribute across 3 mid-layers [10,11,12] (MEMIT) + add JA chat keys to fix single-word/sentence chat prompts and eliminate 'apple->blue' side effect",
            "layers": [10, 11, 12],
            "reg_lambda": 25.0,
            "layer_stats": r2_stats,
            "eval": r2_eval,
        }
    )

    # Restore clean weights before Round 3
    restore_layers(model, snap)

    # ---- Round 3: 4-layer MEMIT [9, 10, 11, 12] + Multilingual (JA + EN) Multi-Key ----
    print("\n--- Round 3: 4-Layer MEMIT [9, 10, 11, 12] + Multilingual (JA + EN) Multi-Key ---")
    r3_specs = [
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
    r3_stats = apply_memit_distributed(
        model, tokenizer, [9, 10, 11, 12], r3_specs, reg_lambda=25.0, weight_decay=0.05, max_norm=4.0
    )
    r3_eval = evaluate_model(model, tokenizer, baseline_hashes=baseline_hashes)
    print("  Round 3 layer stats:", json.dumps(r3_stats, ensure_ascii=False))
    print("  Round 3 summary:", json.dumps(r3_eval["summary"], ensure_ascii=False))
    rounds_out.append(
        {
            "round": 3,
            "hypothesis": "Distribute across 4 mid-layers [9,10,11,12] + add EN keys ('What is the capital of Japan?', 'The capital of Japan is') for cross-lingual generalization with zero side effects",
            "layers": [9, 10, 11, 12],
            "reg_lambda": 25.0,
            "layer_stats": r3_stats,
            "eval": r3_eval,
        }
    )

    out_path = OUT_DIR / "4c_rounds_2_3.json"
    out_path.write_text(json.dumps(rounds_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
