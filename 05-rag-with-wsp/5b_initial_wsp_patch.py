"""
Step 5B (Round 1 Baseline): Qwen/Qwen3-8B 中間層 MLP への 30 件一括 MEMIT パッチ（初回）

出力層（lm_head / embed_tokens）は一切変更せず、Qwen3-8B（36 層）の中間層
`layers[9..14].mlp.down_proj.weight`（6 層分散）に 30 件の改定事実を一括書き込みし、
① RAG with WSP（10 万チャンク × Top-3）を固定評価ゲート `eval_gate_5.py` で初回採点する。
"""

import json
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from eval_gate_5 import (
    EMBED_MODEL_ID,
    InMemoryFAISSRAG,
    evaluate_5axes,
    load_qwen8b,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data_cache"
RESULTS_DIR = BASE_DIR / "results"


@torch.no_grad()
def collect_bg_keys(model, tokenizer, layer_idx: int, bg_texts: list[str]) -> torch.Tensor:
    down_proj = model.model.layers[layer_idx].mlp.down_proj
    keys = []

    def hook_fn(mod, inp, out):
        keys.append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())

    h = down_proj.register_forward_hook(hook_fn)
    try:
        for i in range(0, len(bg_texts), 16):
            batch = bg_texts[i : i + 16]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(model.device)
            _ = model(**enc)
    finally:
        h.remove()
    return torch.cat(keys, dim=0)


@torch.no_grad()
def get_subject_last_key(model, tokenizer, cloze_text: str, layer_idx: int) -> torch.Tensor:
    down_proj = model.model.layers[layer_idx].mlp.down_proj
    cap = {}

    def hook_fn(mod, inp, out):
        cap["k"] = inp[0][0, -1].detach().float().clone()

    h = down_proj.register_forward_hook(hook_fn)
    try:
        enc = tokenizer(cloze_text, return_tensors="pt").to(model.device)
        _ = model(**enc)
    finally:
        h.remove()
    return cap["k"]


def optimize_delta_v_batch(
    model,
    tokenizer,
    layer_idx: int,
    edits: list[dict],
    steps: int = 30,
    lr: float = 0.08,
    weight_decay: float = 0.05,
    max_norm: float = 5.0,
) -> torch.Tensor:
    """Optimize residual target delta_v [4096] for each of the 30 edits at final edit layer."""
    down_proj = model.model.layers[layer_idx].mlp.down_proj
    hidden_dim = down_proj.out_features

    for p in model.parameters():
        p.requires_grad_(False)

    deltas = []
    for e in edits:
        prompt = e["edit_cloze"]
        # Target first token of " " + new_target
        tgt_ids = tokenizer.encode(" " + e["new_target"], add_special_tokens=False)
        old_ids = tokenizer.encode(" " + e["old_target"], add_special_tokens=False)
        target_id = tgt_ids[0]
        old_id = old_ids[0]
        enc = tokenizer(prompt, return_tensors="pt").to(model.device)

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
                logits = model(**enc).logits[0, -1].float()
                loss_ce = F.cross_entropy(logits.unsqueeze(0), torch.tensor([target_id], device=model.device))
                loss_sup = F.relu(logits[old_id] - logits[target_id] + 2.0) * 0.25 if old_id != target_id else 0.0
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
        deltas.append(delta.detach())
    return torch.stack(deltas, dim=1)  # [4096, 30]


def apply_memit_batch(
    model,
    tokenizer,
    layers: list[int],
    edits: list[dict],
    bg_texts: list[str],
    reg_lambda: float = 50.0,
    gamma: float = 0.05,
    steps: int = 30,
    max_norm: float = 5.0,
) -> list[dict]:
    t0 = time.perf_counter()
    final_layer = layers[-1]
    R_total = optimize_delta_v_batch(model, tokenizer, final_layer, edits, steps=steps, max_norm=max_norm)
    n_layers = len(layers)
    layer_stats = []

    for l_idx in layers:
        R_layer = R_total / n_layers  # [4096, 30]
        K_edit = torch.stack(
            [get_subject_last_key(model, tokenizer, e["edit_cloze"], l_idx) for e in edits], dim=1
        )  # [12288, 30]

        bg_keys = collect_bg_keys(model, tokenizer, l_idx, bg_texts).to(device=model.device, dtype=torch.float32)
        d_in = bg_keys.shape[1]
        C = (bg_keys.T @ bg_keys) / max(1, bg_keys.shape[0]) + reg_lambda * torch.eye(
            d_in, device=model.device, dtype=torch.float32
        )

        # Solve C U = K_edit  (float32 on A100: 12288x12288 Cholesky is ~0.3s!)
        L_chol = torch.linalg.cholesky(C)
        U = torch.cholesky_solve(K_edit, L_chol)  # [12288, 30]
        M_mat = K_edit.T @ U + gamma * torch.eye(K_edit.shape[1], device=model.device, dtype=torch.float32)
        dW = R_layer @ torch.linalg.solve(M_mat, U.T)  # [4096, 12288]

        down_proj = model.model.layers[l_idx].mlp.down_proj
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

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"  Applied 30-edit MEMIT across layers {layers} in {elapsed}s")
    return layer_stats


def main():
    print("=== Step 5B (Round 1 Baseline): 30-Edit MEMIT on Qwen3-8B ===")
    benchmark = json.loads((RESULTS_DIR / "benchmark_5.json").read_text(encoding="utf-8"))
    wiki_chunks = json.loads((DATA_DIR / "chunks_1000.json").read_text(encoding="utf-8"))
    bg_texts = wiki_chunks[100:180]  # 80 clean Wikipedia passages for covariance C

    model, tokenizer = load_qwen8b()
    baseline_hashes = benchmark["baseline_io_hashes"]
    embedder = SentenceTransformer(EMBED_MODEL_ID, device="cuda")

    layers = [9, 10, 11, 12, 13, 14]
    stats = apply_memit_batch(
        model, tokenizer, layers, benchmark["selected_edits_30"], bg_texts, reg_lambda=50.0, gamma=0.05
    )
    print("  Layer stats:", json.dumps(stats, ensure_ascii=False))

    rag = InMemoryFAISSRAG(DATA_DIR / "faiss_100000.index", DATA_DIR / "chunks_100000.json", embedder)
    res = evaluate_5axes(
        model,
        tokenizer,
        benchmark,
        rag=rag,
        top_k=3,
        baseline_hashes=baseline_hashes,
        enable_thinking=True,
        max_new_tokens=320,
        batch_size=16,
    )
    print("  Round 1 (100k, k=3) summary:", json.dumps(res["summary"], ensure_ascii=False))

    out = {
        "round": 1,
        "strategy": "Step 5B Baseline: 6-layer MEMIT [9..14] on 30 edits (reg_lambda=50, gamma=0.05)",
        "layers": layers,
        "layer_stats": stats,
        "eval_100k_k3": res,
    }
    (RESULTS_DIR / "5b_round1_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Saved -> results/5b_round1_result.json")


if __name__ == "__main__":
    main()
