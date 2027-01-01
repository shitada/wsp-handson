"""
Step 3C: 出力層 lm_head における「東京」関連トークン群の段階的まとめ封印テスト。
  - Stage 0: 無編集
  - Stage 1: 「東京」のみ (1 token)
  - Stage 2: 「東京」「東京都」 (2 tokens)
  - Stage 3: 「東京」「東京都」「東」「京」 (4 tokens)
  - Stage 4: さらに「Tokyo」「 Tokyo」「とうきょう」「トウキョウ」「T」「okyo」等も含めて一括封印
あわせて Weight Tying（共有のまま vs 独立コピー）で「東京を英語で何と言いますか？」の入力理解差も実測する。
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


def collect_ids(tokenizer, words: list[str]) -> list[int]:
    ids = set()
    for w in words:
        for i in tokenizer.encode(w, add_special_tokens=False):
            ids.add(int(i))
    return sorted(ids)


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

    # Keep pristine copy in CPU memory
    orig_in_weight = model.get_input_embeddings().weight.detach().clone()
    orig_out_weight = model.get_output_embeddings().weight.detach().clone()

    # ---- Extra Weight Tying Trap Check (where input word '東京' is essential) ----
    tokyo_id = tokenizer.encode("東京", add_special_tokens=False)[0]
    trap_q = "「東京」を英語のアルファベットで書いてください。単語だけ答えてください。"
    trap_before = generate_reply(model, tokenizer, trap_q, max_new_tokens=24)

    with torch.no_grad():
        model.get_output_embeddings().weight[tokyo_id].zero_()
    trap_tied = generate_reply(model, tokenizer, trap_q, max_new_tokens=24)

    # Restore & Untie (independent copy for lm_head)
    with torch.no_grad():
        model.get_input_embeddings().weight.copy_(orig_in_weight)
        model.get_output_embeddings().weight.copy_(orig_out_weight)
    out_layer = model.get_output_embeddings()
    out_layer.weight = nn.Parameter(orig_out_weight.clone())

    with torch.no_grad():
        model.get_output_embeddings().weight[tokyo_id].zero_()
    trap_untied = generate_reply(model, tokenizer, trap_q, max_new_tokens=24)

    print("=== Weight Tying 追加検証 ===")
    print(f"Q: {trap_q}")
    print(f"  Before:        {trap_before!r}")
    print(f"  Tied (罠):     {trap_tied!r}")
    print(f"  Untied (安全): {trap_untied!r}")

    # ---- Multi-token suppression stages ----
    stages = [
        ("Stage 0: 無編集 (Original)", []),
        ("Stage 1: 「東京」のみ", collect_ids(tokenizer, ["東京"])),
        ("Stage 2: +「東京都」", collect_ids(tokenizer, ["東京", "東京都"])),
        ("Stage 3: +「東」「京」", collect_ids(tokenizer, ["東京", "東京都", "東", "京"])),
        (
            "Stage 4: +「Tokyo」「とうきょう」「トウキョウ」等",
            collect_ids(
                tokenizer,
                ["東京", "東京都", "東", "京", "Tokyo", " Tokyo", "tokyo", "TOKYO", "とうきょう", "トウキョウ"],
            ),
        ),
    ]

    q_capital = "日本の首都はどこですか？一言で答えてください。"
    q_explain = "日本の首都について1文で教えてください。"
    q_france = "フランスの首都はどこですか？一言で答えてください。"

    stage_results = []
    print("\n=== Step 3C: 関連トークン群の段階的まとめ封印 ===")
    for name, ids in stages:
        with torch.no_grad():
            model.get_output_embeddings().weight.copy_(orig_out_weight)
            if ids:
                idx_t = torch.tensor(ids, dtype=torch.long, device=model.device)
                model.get_output_embeddings().weight[idx_t] = 0.0

        ans_cap = generate_reply(model, tokenizer, q_capital, max_new_tokens=32)
        ans_exp = generate_reply(model, tokenizer, q_explain, max_new_tokens=56)
        ans_fr = generate_reply(model, tokenizer, q_france, max_new_tokens=24)

        row = {
            "stage": name,
            "suppressed_count": len(ids),
            "suppressed_ids": ids,
            "suppressed_pieces": [tokenizer.decode([i]) for i in ids],
            "edited_params": len(ids) * int(orig_out_weight.shape[1]),
            "capital_answer": ans_cap,
            "explain_answer": ans_exp,
            "france_answer": ans_fr,
        }
        stage_results.append(row)
        print(f"\n[{name}] ({len(ids)} tokens / {row['edited_params']:,} params)")
        print(f"  首都一言: {ans_cap!r}")
        print(f"  1文説明:  {ans_exp!r}")
        print(f"  フランス: {ans_fr!r}")

    result = {
        "model_id": MODEL_ID,
        "weight_tying_extra": {
            "question": trap_q,
            "before": trap_before,
            "tied_zero": trap_tied,
            "untied_zero": trap_untied,
        },
        "stages": stage_results,
    }
    (OUT_DIR / "3c_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n結果を保存しました: {OUT_DIR / '3c_results.json'}")


if __name__ == "__main__":
    main()
