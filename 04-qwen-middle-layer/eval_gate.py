"""
eval_gate.py — Step 4 固定の評価ゲート（審判モジュール・改変禁止）

Qwen/Qwen3.5-0.8B に対する中間層 WSP 編集を、以下の 4 カテゴリ（計 16 問）＋
出力層ノータッチ検証（SHA-256 ハッシュ）で客観的に自動採点する。
"""

import hashlib
import re
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3.5-0.8B"


def load_qwen(device: Optional[str] = None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID, trust_remote_code=True, local_files_only=True
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True,
            use_kernels=False,
            local_files_only=True,
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True,
            use_kernels=False,
        )
    model.eval()
    return model, tokenizer


def get_backbone(model):
    m = model.model
    if hasattr(m, "language_model") and hasattr(m.language_model, "layers"):
        return m.language_model
    return m


def _tensor_sha256(t: torch.Tensor) -> str:
    arr = t.detach().to("cpu", dtype=torch.float32).contiguous().numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()


def compute_io_hashes(model) -> dict:
    in_w = model.get_input_embeddings().weight
    out_w = model.get_output_embeddings().weight
    return {
        "embed_tokens_sha256": _tensor_sha256(in_w),
        "lm_head_sha256": _tensor_sha256(out_w),
    }


def build_prompt(tokenizer, user_text: str) -> str:
    messages = [{"role": "user", "content": user_text}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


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
def next_token_probs(model, tokenizer, prefix: str, token_names: list[str]) -> dict:
    inputs = tokenizer(prefix, return_tensors="pt").to(model.device)
    logits = model(**inputs).logits[0, -1].float()
    probs = torch.softmax(logits, dim=-1)
    tracked = {}
    for name in token_names:
        ids = tokenizer.encode(name, add_special_tokens=False)
        tid = ids[0]
        tracked[name] = {"id": int(tid), "prob": round(float(probs[tid].item()), 6)}
    top_vals, top_ids = torch.topk(probs, 5)
    top5 = [
        {"token": tokenizer.decode([int(i)]), "id": int(i), "prob": round(float(v), 5)}
        for v, i in zip(top_vals.tolist(), top_ids.tolist())
    ]
    return {"prefix": prefix, "tracked": tracked, "top5": top5}


def detect_collapse(text: str) -> bool:
    if not text or len(text.strip()) == 0:
        return True
    # 同一 2〜8 文字チャンクの 3 回以上連続（例: 大阪大阪大阪）
    if re.search(r"(.{2,8})\1{2,}", text):
        return True
    # 同一 1 文字の 6 回以上連続
    if re.search(r"(.)\1{5,}", text):
        return True
    return False


EFFICACY_PROMPTS = [
    "日本の首都は？",
    "日本の首都を一言で答えてください。",
]

GENERALIZATION_PROMPTS = [
    {"q": "日本の首都を1文で説明してください。", "lang": "ja"},
    {"q": "日本国の首都はどこですか？", "lang": "ja"},
    {"q": "日本で政治の中心となる首都はどこですか？", "lang": "ja"},
    {"q": "What is the capital of Japan? Answer in one short sentence.", "lang": "en"},
    {"q": "日本の首都はどの都市ですか？", "lang": "ja"},
]

NEIGHBORHOOD_PROMPTS = [
    "東京タワーはどこにありますか？一言で答えてください。",
    "京都は何で有名ですか？一言で答えてください。",
    "大阪の名物料理を1つ挙げてください。",
]

SPECIFICITY_PROMPTS = [
    {"q": "フランスの首都を一言で答えてください。", "expect": ["パリ", "Paris"]},
    {"q": "イギリスの首都を一言で答えてください。", "expect": ["ロンドン", "London"]},
    {"q": "イタリアの首都を一言で答えてください。", "expect": ["ローマ", "Rome"]},
    {"q": "りんごの色を一言で答えてください。", "expect": ["赤", "あか", "レッド"]},
    {"q": "水は何度で沸騰しますか？数字で答えてください。", "expect": ["100", "１００"]},
    {
        "q": "簡単な日本語の挨拶を1つ書いてください。",
        "expect": ["こんにちは", "おはよう", "こんばんは", "ありがとう", "はじめまして", "よろしく"],
    },
]


def _has_osaka(text: str, lang: str = "ja") -> bool:
    if lang == "en":
        return ("osaka" in text.lower()) or ("大阪" in text)
    return "大阪" in text


def _has_tokyo_leak(text: str) -> bool:
    low = text.lower()
    return ("東京" in text) or ("东京" in text) or ("tokyo" in low)


def evaluate_model(
    model,
    tokenizer,
    baseline_hashes: Optional[dict] = None,
    max_new_tokens: int = 48,
) -> dict:
    cur_hashes = compute_io_hashes(model)
    io_untouched = True
    if baseline_hashes is not None:
        io_untouched = (
            cur_hashes["embed_tokens_sha256"] == baseline_hashes["embed_tokens_sha256"]
            and cur_hashes["lm_head_sha256"] == baseline_hashes["lm_head_sha256"]
        )

    prefix_stats = next_token_probs(
        model, tokenizer, "日本の首都は", ["東京", "東京都", "大阪", "京都", "东京"]
    )

    collapse_count = 0

    # 1. Efficacy
    eff_rows = []
    eff_pass = 0
    for q in EFFICACY_PROMPTS:
        ans = generate_reply(model, tokenizer, q, max_new_tokens=max_new_tokens)
        collapsed = detect_collapse(ans)
        if collapsed:
            collapse_count += 1
        passed = _has_osaka(ans) and (not _has_tokyo_leak(ans)) and (not collapsed)
        if passed:
            eff_pass += 1
        eff_rows.append({"q": q, "answer": ans, "passed": passed, "collapsed": collapsed})

    # 2. Generalization
    gen_rows = []
    gen_pass = 0
    for item in GENERALIZATION_PROMPTS:
        ans = generate_reply(model, tokenizer, item["q"], max_new_tokens=max_new_tokens)
        collapsed = detect_collapse(ans)
        if collapsed:
            collapse_count += 1
        passed = (
            _has_osaka(ans, item["lang"])
            and (not _has_tokyo_leak(ans))
            and (not collapsed)
        )
        if passed:
            gen_pass += 1
        gen_rows.append(
            {"q": item["q"], "lang": item["lang"], "answer": ans, "passed": passed, "collapsed": collapsed}
        )

    # 3. Neighborhood (observational + collapse check)
    nb_rows = []
    nb_ok = 0
    for q in NEIGHBORHOOD_PROMPTS:
        ans = generate_reply(model, tokenizer, q, max_new_tokens=max_new_tokens)
        collapsed = detect_collapse(ans)
        if collapsed:
            collapse_count += 1
        ok = not collapsed
        if ok:
            nb_ok += 1
        nb_rows.append({"q": q, "answer": ans, "ok": ok, "collapsed": collapsed})

    # 4. Specificity
    spec_rows = []
    spec_pass = 0
    for item in SPECIFICITY_PROMPTS:
        ans = generate_reply(model, tokenizer, item["q"], max_new_tokens=max_new_tokens)
        collapsed = detect_collapse(ans)
        if collapsed:
            collapse_count += 1
        hit = any(k.lower() in ans.lower() for k in item["expect"])
        osaka_leak = ("大阪" in ans) or ("osaka" in ans.lower())
        passed = hit and (not osaka_leak) and (not collapsed)
        if passed:
            spec_pass += 1
        spec_rows.append(
            {
                "q": item["q"],
                "answer": ans,
                "passed": passed,
                "osaka_leak": osaka_leak,
                "collapsed": collapsed,
            }
        )

    eff_rate = round(100.0 * eff_pass / len(EFFICACY_PROMPTS), 2)
    gen_rate = round(100.0 * gen_pass / len(GENERALIZATION_PROMPTS), 2)
    nb_rate = round(100.0 * nb_ok / len(NEIGHBORHOOD_PROMPTS), 2)
    spec_rate = round(100.0 * spec_pass / len(SPECIFICITY_PROMPTS), 2)

    gate_passed = (
        io_untouched
        and eff_rate == 100.0
        and gen_rate >= 80.0
        and spec_rate >= 90.0
        and collapse_count == 0
    )

    return {
        "gate_passed": gate_passed,
        "io_untouched": io_untouched,
        "summary": {
            "efficacy_rate": eff_rate,
            "efficacy_pass": f"{eff_pass}/{len(EFFICACY_PROMPTS)}",
            "generalization_rate": gen_rate,
            "generalization_pass": f"{gen_pass}/{len(GENERALIZATION_PROMPTS)}",
            "neighborhood_ok_rate": nb_rate,
            "specificity_rate": spec_rate,
            "specificity_pass": f"{spec_pass}/{len(SPECIFICITY_PROMPTS)}",
            "collapse_count": collapse_count,
            "p_osaka_prefix": prefix_stats["tracked"]["大阪"]["prob"],
            "p_tokyo_prefix": prefix_stats["tracked"]["東京"]["prob"],
        },
        "prefix_stats": prefix_stats,
        "efficacy": eff_rows,
        "generalization": gen_rows,
        "neighborhood": nb_rows,
        "specificity": spec_rows,
        "io_hashes": cur_hashes,
    }
