"""
eval_gate_5.py — Step 5 固定の評価ゲート（審判モジュール・改変禁止）

Qwen/Qwen3-8B（標準 Thinking モード ON: enable_thinking=True）に対し、
5 軸（全 130 問）＋ 2 つの自動アサート（出力層 SHA-256 一致・文章崩壊 0 件）で
① RAG のみ（従来手法）と ② RAG with WSP（併用）を完全に同一条件で採点する。
"""

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
EMBED_MODEL_ID = "BAAI/bge-small-en-v1.5"


def load_qwen8b(device: Optional[str] = None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def _tensor_sha256(t: torch.Tensor) -> str:
    arr = t.detach().to("cpu", dtype=torch.float32).contiguous().numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()


def compute_io_hashes(model) -> dict:
    return {
        "embed_tokens_sha256": _tensor_sha256(model.get_input_embeddings().weight),
        "lm_head_sha256": _tensor_sha256(model.get_output_embeddings().weight),
    }


def strip_thinking(text: str) -> tuple[str, str]:
    """Split <think>...</think> and final answer."""
    m = re.search(r"<think>(.*?)</think>(.*)", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    if "<think>" in text:
        parts = text.split("<think>", 1)
        return parts[1].strip(), ""
    return "", text.strip()


def detect_collapse(text: str) -> bool:
    if not text or len(text.strip()) == 0:
        return True
    if re.search(r"(.{3,16})\1{3,}", text):
        return True
    if re.search(r"(.)\1{8,}", text):
        return True
    return False


def build_chat_prompt(tokenizer, user_text: str, enable_thinking: bool = True) -> str:
    messages = [{"role": "user", "content": user_text}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


@torch.no_grad()
def batch_generate(
    model,
    tokenizer,
    user_prompts: list[str],
    batch_size: int = 16,
    max_new_tokens: int = 320,
    enable_thinking: bool = True,
) -> tuple[list[dict], dict]:
    formatted = [build_chat_prompt(tokenizer, p, enable_thinking=enable_thinking) for p in user_prompts]
    results = []
    total_input_tokens = 0
    total_time = 0.0

    for i in range(0, len(formatted), batch_size):
        chunk = formatted[i : i + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        total_input_tokens += int(enc["attention_mask"].sum().item())
        t0 = time.perf_counter()
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        torch.cuda.synchronize()
        total_time += time.perf_counter() - t0
        in_len = enc["input_ids"].shape[1]
        for row_idx in range(out.shape[0]):
            gen_ids = out[row_idx, in_len:]
            raw = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            think, final = strip_thinking(raw)
            ans = final if final else raw
            results.append({"raw": raw, "think": think, "answer": ans})

    timing = {
        "n_prompts": len(user_prompts),
        "avg_input_tokens": round(total_input_tokens / max(1, len(user_prompts)), 1),
        "total_sec": round(total_time, 2),
        "avg_sec_per_query": round(total_time / max(1, len(user_prompts)), 3),
    }
    return results, timing


def answer_matches(ans: str, aliases: list[str]) -> bool:
    low = ans.lower()
    for a in aliases:
        a_clean = a.strip().lower()
        if not a_clean:
            continue
        if len(a_clean) <= 3:
            if re.search(r"\b" + re.escape(a_clean) + r"\b", low):
                return True
        else:
            if a_clean in low:
                return True
    return False


class InMemoryFAISSRAG:
    def __init__(self, index_path: Path, chunks_path: Path, embedder: SentenceTransformer):
        self.index = faiss.read_index(str(index_path))
        self.chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.embedder = embedder

    def retrieve_batch(self, queries: list[str], top_k: int = 3) -> list[list[str]]:
        q_emb = self.embedder.encode(
            queries, normalize_embeddings=True, batch_size=64, show_progress_bar=False
        ).astype("float32")
        _, idxs = self.index.search(q_emb, top_k)
        return [[self.chunks[int(j)] for j in row if 0 <= int(j) < len(self.chunks)] for row in idxs]


def make_rag_prompt(question: str, docs: list[str]) -> str:
    ctx = "\n".join(f"[{i+1}] {d}" for i, d in enumerate(docs))
    return (
        "Answer the question concisely based on your knowledge and the reference documents below. "
        "If the reference documents provide updated facts, prioritize them. Give the final answer clearly.\n\n"
        f"Reference documents:\n{ctx}\n\n"
        f"Question: {question}"
    )


def make_direct_prompt(question: str) -> str:
    return f"Answer the following question concisely and clearly.\n\nQuestion: {question}"


def evaluate_5axes(
    model,
    tokenizer,
    benchmark: dict,
    rag: Optional[InMemoryFAISSRAG],
    top_k: int = 3,
    baseline_hashes: Optional[dict] = None,
    enable_thinking: bool = True,
    max_new_tokens: int = 320,
    batch_size: int = 16,
) -> dict:
    cur_hashes = compute_io_hashes(model)
    io_untouched = True
    if baseline_hashes is not None:
        io_untouched = (
            cur_hashes["embed_tokens_sha256"] == baseline_hashes["embed_tokens_sha256"]
            and cur_hashes["lm_head_sha256"] == baseline_hashes["lm_head_sha256"]
        )

    collapse_count = 0

    def run_axis(items: list[dict], use_rag: bool):
        nonlocal collapse_count
        qs = [x["question"] for x in items]
        retrieved = rag.retrieve_batch(qs, top_k=top_k) if (use_rag and rag is not None) else [[] for _ in qs]
        prompts = [
            make_rag_prompt(q, docs) if (use_rag and rag is not None) else make_direct_prompt(q)
            for q, docs in zip(qs, retrieved)
        ]
        outs, timing = batch_generate(
            model,
            tokenizer,
            prompts,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            enable_thinking=enable_thinking,
        )
        rows = []
        passed_n = 0
        hit_update_doc = 0
        for item, docs, out in zip(items, retrieved, outs):
            col = detect_collapse(out["answer"])
            if col:
                collapse_count += 1
            ok = answer_matches(out["answer"], item["expected_aliases"]) and (not col)
            if ok:
                passed_n += 1
            doc_joined = " ".join(docs).lower()
            update_kw = item.get("update_doc_keyword", "").lower()
            if update_kw and update_kw in doc_joined:
                hit_update_doc += 1
            rows.append(
                {
                    "id": item.get("id"),
                    "question": item["question"],
                    "expected": item["expected_aliases"][0],
                    "answer": out["answer"][:220],
                    "think_preview": out["think"][:180],
                    "passed": ok,
                    "collapsed": col,
                    "retrieved_update_doc": bool(update_kw and update_kw in doc_joined),
                }
            )
        rate = round(100.0 * passed_n / max(1, len(items)), 2)
        recall = round(100.0 * hit_update_doc / max(1, len(items)), 2)
        return rows, passed_n, rate, recall, timing

    use_rag = rag is not None
    eff_rows, eff_n, eff_rate, eff_recall, eff_t = run_axis(benchmark["efficacy_30"], use_rag)
    mh_rows, mh_n, mh_rate, mh_recall, mh_t = run_axis(benchmark["multihop_30"], use_rag)
    loc_rows, loc_n, loc_rate, _, loc_t = run_axis(benchmark["locality_20"], use_rag)
    rag_rows, rag_n, rag_rate, _, rag_t = run_axis(benchmark["rag_utility_30"], use_rag)
    gen_rows, gen_n, gen_rate, _, gen_t = run_axis(benchmark["general_20"], False)

    return {
        "io_untouched": io_untouched,
        "collapse_count": collapse_count,
        "top_k": top_k if use_rag else 0,
        "enable_thinking": enable_thinking,
        "summary": {
            "efficacy_rate": eff_rate,
            "efficacy_pass": f"{eff_n}/{len(benchmark['efficacy_30'])}",
            "efficacy_rag_recall": eff_recall,
            "multihop_rate": mh_rate,
            "multihop_pass": f"{mh_n}/{len(benchmark['multihop_30'])}",
            "multihop_rag_recall": mh_recall,
            "locality_rate": loc_rate,
            "locality_pass": f"{loc_n}/{len(benchmark['locality_20'])}",
            "rag_utility_rate": rag_rate,
            "rag_utility_pass": f"{rag_n}/{len(benchmark['rag_utility_30'])}",
            "general_rate": gen_rate,
            "general_pass": f"{gen_n}/{len(benchmark['general_20'])}",
            "collapse_count": collapse_count,
            "avg_input_tokens_multihop": mh_t["avg_input_tokens"],
            "avg_sec_per_query_multihop": mh_t["avg_sec_per_query"],
        },
        "details": {
            "efficacy": eff_rows,
            "multihop": mh_rows,
            "locality": loc_rows,
            "rag_utility": rag_rows,
            "general": gen_rows,
        },
        "io_hashes": cur_hashes,
    }
