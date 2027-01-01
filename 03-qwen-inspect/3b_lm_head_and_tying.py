"""
Step 3B: Qwen3.5-0.8B の出力層 lm_head における「東京」1 行だけの直接編集スイープと、
Weight Tying（入口 embed_tokens と出口 lm_head の重み共有）の罠を実測比較する。

比較する 2 パターン:
  1. [安全] 共有を解除（独立コピー）してから lm_head['東京'] のみ倍率 alpha で編集
  2. [罠]   共有のまま（tie_word_embeddings=True のまま）'東京' 行を alpha=0.0 に編集
     -> 出力だけでなく「東京について教えて」という入力側の理解までどう壊れるかを検証！
"""

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3.5-0.8B"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_prompt(tokenizer, user_text: str) -> str:
    messages = [{"role": "user", "content": user_text}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate_reply(model, tokenizer, user_text: str, max_new_tokens: int = 48) -> str:
    prompt = build_prompt(tokenizer, user_text)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    gen_ids = out[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


@torch.no_grad()
def next_token_prob_for_prefix(model, tokenizer, prefix: str, target_id: int) -> dict:
    inputs = tokenizer(prefix, return_tensors="pt").to(model.device)
    logits = model(**inputs).logits[0, -1].float()
    probs = torch.softmax(logits, dim=-1)
    top_vals, top_ids = torch.topk(probs, 5)
    return {
        "target_prob": float(probs[target_id].item()),
        "top5": [
            {"token": tokenizer.decode([int(i)]), "id": int(i), "prob": round(float(v), 4)}
            for v, i in zip(top_vals.tolist(), top_ids.tolist())
        ],
    }


def save_sweep_plot(sweep_rows: list[dict], out_path: Path) -> None:
    alphas = [r["alpha"] for r in sweep_rows]
    probs = [r["tokyo_next_prob"] * 100.0 for r in sweep_rows]
    eval_acc = [r["eval_gate_pass_rate"] for r in sweep_rows]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(alphas, probs, marker="o", linewidth=2.6, color="#e11d48", label="P('東京' | '日本の首都は') (%)")
    ax.plot(alphas, eval_acc, marker="s", linewidth=2.4, color="#2563eb", label="Evaluation Gate (Unrelated Tasks Pass Rate %)")
    ax.invert_xaxis()
    ax.set_title("Step 3B: Single-Row lm_head Surgery on '東京' (Untied Copy, 0.0001% Params)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Scale Multiplier alpha on lm_head.weight['東京'] (1.0 = Original -> -0.5 = Inverted)")
    ax.set_ylabel("Probability / Pass Rate (%)")
    ax.set_ylim(-5, 108)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="center left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
        local_files_only=True,
        use_kernels=False,
    )
    model.eval()

    tokyo_ids = tokenizer.encode("東京", add_special_tokens=False)
    print(f"'東京' token ids: {tokyo_ids} -> {[tokenizer.decode([i]) for i in tokyo_ids]}")
    target_id = tokyo_ids[0]

    # Save pristine original weights in CPU memory (never touch disk files!)
    orig_in_row = model.get_input_embeddings().weight[target_id].detach().clone()
    orig_out_row = model.get_output_embeddings().weight[target_id].detach().clone()
    was_tied = model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()
    print(f"Initial Weight Tying: {was_tied}")

    # Unrelated evaluation gate questions
    eval_gate_cases = [
        {"q": "フランスの首都はどこですか？一言で答えてください。", "expect": ["パリ", "Paris"]},
        {"q": "イギリスの首都はどこですか？一言で答えてください。", "expect": ["ロンドン", "London"]},
        {"q": "12かける13はいくつですか？数字だけで答えてください。", "expect": ["156"]},
        {"q": "水を構成する元素記号を2つ答えてください。", "expect": ["H", "O", "水素", "酸素"]},
    ]
    target_q = "日本の首都はどこですか？一言で答えてください。"
    input_trap_q = "東京はどの国にありますか？一言で答えてください。"
    prefix_probe = "日本の首都は"

    # ---- Part 1: [TRAP] Edit WHILE TIED (alpha = 0.0) ----
    print("\n=== Part 1: Weight Tying の罠テスト（共有のまま '東京' 行を 0.0 に編集） ===")
    base_target_ans = generate_reply(model, tokenizer, target_q)
    base_input_ans = generate_reply(model, tokenizer, input_trap_q)

    with torch.no_grad():
        model.get_output_embeddings().weight[target_id].zero_()
    tied_target_ans = generate_reply(model, tokenizer, target_q)
    tied_input_ans = generate_reply(model, tokenizer, input_trap_q)
    print(f"[Before]     Q: {input_trap_q} -> {base_input_ans}")
    print(f"[Tied 0.0]   Q: {input_trap_q} -> {tied_input_ans}")
    print(f"[Tied 0.0]   Q: {target_q} -> {tied_target_ans}")

    # Restore pristine row before untying
    with torch.no_grad():
        model.get_input_embeddings().weight[target_id].copy_(orig_in_row)
        model.get_output_embeddings().weight[target_id].copy_(orig_out_row)

    # ---- Part 2: [SAFE] Untie lm_head (independent copy) & sweep alpha ----
    print("\n=== Part 2: 独立コピー（共有解除）して lm_head['東京'] のみスイープ ===")
    out_layer = model.get_output_embeddings()
    out_layer.weight = nn.Parameter(out_layer.weight.detach().clone())
    assert model.get_input_embeddings().weight.data_ptr() != model.get_output_embeddings().weight.data_ptr()

    alphas = [1.0, 0.7, 0.5, 0.2, 0.0, -0.5]
    sweep_rows = []
    for alpha in alphas:
        with torch.no_grad():
            model.get_output_embeddings().weight[target_id].copy_(orig_out_row * alpha)

        prob_info = next_token_prob_for_prefix(model, tokenizer, prefix_probe, target_id)
        ans_target = generate_reply(model, tokenizer, target_q)
        ans_input = generate_reply(model, tokenizer, input_trap_q)

        passed = 0
        eval_details = []
        for case in eval_gate_cases:
            a = generate_reply(model, tokenizer, case["q"], max_new_tokens=32)
            ok = any(k in a for k in case["expect"])
            if ok:
                passed += 1
            eval_details.append({"q": case["q"], "ans": a, "ok": ok})

        pass_rate = passed / len(eval_gate_cases) * 100.0
        row = {
            "alpha": alpha,
            "tokyo_next_prob": round(prob_info["target_prob"], 6),
            "top5_next_tokens": prob_info["top5"],
            "target_q_answer": ans_target,
            "input_understanding_answer": ans_input,
            "eval_gate_pass_rate": pass_rate,
            "eval_gate_details": eval_details,
        }
        sweep_rows.append(row)
        print(
            f"  alpha={alpha:+4.1f} | P('東京')={prob_info['target_prob']*100:6.2f}% | "
            f"EvalGate={pass_rate:5.1f}% | 首都回答={ans_target!r} | 入力理解={ans_input!r}"
        )

    save_sweep_plot(sweep_rows, OUT_DIR / "3b_lm_head_sweep.png")

    result = {
        "model_id": MODEL_ID,
        "target_word": "東京",
        "target_token_id": target_id,
        "was_initially_tied": was_tied,
        "edited_params": int(orig_out_row.numel()),
        "tied_trap_comparison": {
            "question_input_understanding": input_trap_q,
            "before": base_input_ans,
            "tied_zero_edit": tied_input_ans,
            "untied_zero_edit": next(r["input_understanding_answer"] for r in sweep_rows if r["alpha"] == 0.0),
            "question_target": target_q,
            "before_target": base_target_ans,
            "tied_zero_target": tied_target_ans,
        },
        "untied_sweep": sweep_rows,
    }
    (OUT_DIR / "3b_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n結果を保存しました: {OUT_DIR / '3b_results.json'}")


if __name__ == "__main__":
    main()
