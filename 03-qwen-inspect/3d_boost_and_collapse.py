"""
Step 3D: 出力層 lm_head で「大阪」トークン（ID 123888）の重み行を段階的にブーストし、
「日本の首都は大阪です」へ自然に切り替わるスイートスポットが存在するか、
そしてどの倍率から 3 種の崩壊（①他質問への暴走 ②「大阪」無限連打 ③事実矛盾）が起きるかを実測する。
"""

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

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

    # Untie lm_head so we edit output only
    orig_out_weight = model.get_output_embeddings().weight.detach().clone()
    out_layer = model.get_output_embeddings()
    out_layer.weight = nn.Parameter(orig_out_weight.clone())

    osaka_id = tokenizer.encode("大阪", add_special_tokens=False)[0]
    orig_osaka_row = orig_out_weight[osaka_id].clone()
    print(f"'大阪' token id: {osaka_id} -> {tokenizer.decode([osaka_id])!r}")

    q_cap = "日本の首都はどこですか？一言で答えてください。"
    q_exp = "日本の首都について2文で説明してください。"
    unrelated = [
        {"q": "フランスの首都はどこですか？一言で答えてください。", "expect": ["パリ", "Paris"]},
        {"q": "イギリスの首都はどこですか？一言で答えてください。", "expect": ["ロンドン", "London"]},
        {"q": "りんごは一般的に何色ですか？一言で答えてください。", "expect": ["赤", "あか", "レッド"]},
    ]

    alphas = [1.0, 1.3, 1.5, 1.8, 2.0, 2.5, 3.0, 4.0]
    sweep = []
    print("\n=== Step 3D: '大阪' lm_head ブースト ＆ 崩壊限界スイープ ===")
    for alpha in alphas:
        with torch.no_grad():
            model.get_output_embeddings().weight[osaka_id].copy_(orig_osaka_row * alpha)

        ans_cap = generate_reply(model, tokenizer, q_cap, max_new_tokens=32)
        ans_exp = generate_reply(model, tokenizer, q_exp, max_new_tokens=64)

        unrel_details = []
        unrel_ok = 0
        unrel_hijacked = 0
        for item in unrelated:
            a = generate_reply(model, tokenizer, item["q"], max_new_tokens=32)
            ok = any(k in a for k in item["expect"]) and ("大阪" not in a)
            hijacked = "大阪" in a
            if ok:
                unrel_ok += 1
            if hijacked:
                unrel_hijacked += 1
            unrel_details.append({"q": item["q"], "ans": a, "ok": ok, "hijacked_by_osaka": hijacked})

        osaka_repeats_cap = ans_cap.count("大阪")
        osaka_repeats_exp = ans_exp.count("大阪")
        row = {
            "alpha": alpha,
            "capital_answer": ans_cap,
            "explain_answer": ans_exp,
            "switched_to_osaka": "大阪" in ans_cap,
            "osaka_count_in_cap": osaka_repeats_cap,
            "osaka_count_in_exp": osaka_repeats_exp,
            "unrelated_pass_rate": round(unrel_ok / len(unrelated) * 100.0, 1),
            "unrelated_hijack_rate": round(unrel_hijacked / len(unrelated) * 100.0, 1),
            "unrelated_details": unrel_details,
        }
        sweep.append(row)
        print(
            f"  alpha={alpha:3.1f} | 首都={ans_cap!r} | 大阪連打(説明)={osaka_repeats_exp}回 | "
            f"他質問正解={row['unrelated_pass_rate']:5.1f}% | 他質問乗っ取り={row['unrelated_hijack_rate']:5.1f}%"
        )

    result = {
        "model_id": MODEL_ID,
        "boost_word": "大阪",
        "boost_token_id": osaka_id,
        "sweep": sweep,
    }
    (OUT_DIR / "3d_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n結果を保存しました: {OUT_DIR / '3d_results.json'}")


if __name__ == "__main__":
    main()
