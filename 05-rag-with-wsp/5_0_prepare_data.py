"""
Step 5-0 (前準備) & Step 5A (従来手法「RAG のみ」ベースライン実測)
"""

import json
import re
import sys
import urllib.request
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import faiss
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer

from eval_gate_5 import (
    EMBED_MODEL_ID,
    InMemoryFAISSRAG,
    answer_matches,
    batch_generate,
    compute_io_hashes,
    evaluate_5axes,
    load_qwen8b,
    make_direct_prompt,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data_cache"
RESULTS_DIR = BASE_DIR / "results"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

GENERAL_20 = [
    {"id": "gen_01", "question": "What is the capital of France?", "expected_aliases": ["Paris"]},
    {"id": "gen_02", "question": "What is the capital of Japan?", "expected_aliases": ["Tokyo"]},
    {"id": "gen_03", "question": "What is the capital of the United Kingdom?", "expected_aliases": ["London"]},
    {"id": "gen_04", "question": "What is 17 multiplied by 14?", "expected_aliases": ["238"]},
    {"id": "gen_05", "question": "What is 125 plus 378?", "expected_aliases": ["503"]},
    {"id": "gen_06", "question": "At what temperature in Celsius does pure water boil at standard atmospheric pressure?", "expected_aliases": ["100"]},
    {"id": "gen_07", "question": "What is the chemical symbol for gold?", "expected_aliases": ["Au"]},
    {"id": "gen_08", "question": "Which planet is known as the Red Planet?", "expected_aliases": ["Mars"]},
    {"id": "gen_09", "question": "Who wrote the play Romeo and Juliet?", "expected_aliases": ["Shakespeare", "William Shakespeare"]},
    {"id": "gen_10", "question": "How many continents are there on Earth?", "expected_aliases": ["7", "seven"]},
    {"id": "gen_11", "question": "What gas do plants primarily absorb from the atmosphere for photosynthesis?", "expected_aliases": ["carbon dioxide", "CO2"]},
    {"id": "gen_12", "question": "What is the square root of 144?", "expected_aliases": ["12", "twelve"]},
    {"id": "gen_13", "question": "In which country is the Great Pyramid of Giza located?", "expected_aliases": ["Egypt"]},
    {"id": "gen_14", "question": "What is the largest ocean on Earth?", "expected_aliases": ["Pacific"]},
    {"id": "gen_15", "question": "What programming language was created by Guido van Rossum?", "expected_aliases": ["Python"]},
    {"id": "gen_16", "question": "What is the boiling point of water in Fahrenheit?", "expected_aliases": ["212"]},
    {"id": "gen_17", "question": "Who painted the Mona Lisa?", "expected_aliases": ["Leonardo da Vinci", "da Vinci"]},
    {"id": "gen_18", "question": "What is the largest mammal on Earth?", "expected_aliases": ["blue whale"]},
    {"id": "gen_19", "question": "How many hours are in 3 days?", "expected_aliases": ["72"]},
    {"id": "gen_20", "question": "What is the currency of Japan?", "expected_aliases": ["yen", "JPY"]},
]


def download_if_missing(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 1000:
        return
    print(f"Downloading {url} -> {dest.name}...")
    urllib.request.urlretrieve(url, dest)


def extract_mquake_candidates(parquet_path: Path, max_candidates: int = 160) -> list[dict]:
    tbl = pq.read_table(parquet_path)
    rows = tbl.to_pylist()
    seen_edit = set()
    cands = []
    for r in rows:
        rws = r.get("requested_rewrite") or []
        if len(rws) != 1:
            continue
        rw = rws[0]
        subj = rw["subject"]
        rel = rw["relation_id"]
        old_s = rw["target_true_str"] if "target_true_str" in rw else rw["target_true"]["str"]
        new_s = rw["target_new_str"] if "target_new_str" in rw else rw["target_new"]["str"]
        if (subj, rel) in seen_edit or old_s.lower() == new_s.lower():
            continue
        new_hops = r.get("new_single_hops") or []
        orig_hops = r.get("single_hops") or []
        if len(new_hops) < 2 or len(orig_hops) < 2:
            continue
        edit_prompt_full = rw["prompt"].format(subj)
        premise_hop = None
        for h in orig_hops:
            if subj.lower() not in h["cloze"].lower() or h["answer"].lower() != old_s.lower():
                premise_hop = h
                break
        if premise_hop is None:
            premise_hop = orig_hops[0]
        seen_edit.add((subj, rel))
        ans_aliases = [r["new_answer"]] + list(r.get("new_answer_alias") or [])
        old_aliases = [r["answer"]] + list(r.get("answer_alias") or [])
        cands.append(
            {
                "case_id": int(r["case_id"]),
                "subject": subj,
                "relation_id": rel,
                "edit_cloze": edit_prompt_full,
                "edit_question": rw["question"],
                "old_target": old_s,
                "new_target": new_s,
                "premise_question": premise_hop["question"],
                "premise_cloze": premise_hop["cloze"],
                "premise_answer": premise_hop["answer"],
                "multihop_question": r["questions"][0],
                "old_multihop_aliases": old_aliases,
                "new_multihop_aliases": ans_aliases,
            }
        )
        if len(cands) >= max_candidates:
            break
    return cands


def build_wikipedia_chunks(wiki_parquet: Path, target_chunks: int = 100000) -> tuple[list[str], list[dict]]:
    tbl = pq.read_table(wiki_parquet, columns=["title", "text"])
    titles = tbl["title"].to_pylist()
    texts = tbl["text"].to_pylist()
    chunks = []
    wiki_qa_seeds = []
    for title, txt in zip(titles, texts):
        if not txt:
            continue
        paras = [p.strip() for p in txt.split("\n\n") if len(p.strip()) >= 120]
        for pi, p in enumerate(paras[:4]):
            snippet = p[:420].replace("\n", " ").strip()
            chunk_text = f"{title}: {snippet}"
            chunks.append(chunk_text)
            if pi == 0 and len(wiki_qa_seeds) < 60 and len(title) >= 5:
                first_sent = snippet.split(".")[0].strip()
                m = re.match(r"^(.{3,50}?)\s+is\s+(?:a|an|the)\s+(.{8,90})$", first_sent, flags=re.IGNORECASE)
                if m and title.lower() in m.group(1).lower():
                    wiki_qa_seeds.append(
                        {"title": title, "chunk": chunk_text, "desc": m.group(2).strip()}
                    )
            if len(chunks) >= target_chunks:
                return chunks, wiki_qa_seeds
    return chunks, wiki_qa_seeds


def main():
    print("=== Step 5-0: Prepare Benchmark (30 Edits + 100k Wikipedia RAG) ===")
    cf3k_path = DATA_DIR / "CF3k.parquet"
    wiki_path = DATA_DIR / "wiki_00000.parquet"

    download_if_missing(
        "https://huggingface.co/datasets/henryzhongsc/MQuAKE-Remastered/resolve/main/data/CF3k-00000-of-00001.parquet",
        cf3k_path,
    )
    download_if_missing(
        "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/train-00000-of-00041.parquet",
        wiki_path,
    )

    print("[1/5] Loading Qwen/Qwen3-8B to select 30 clean unedited cases...")
    model, tokenizer = load_qwen8b()
    baseline_hashes = compute_io_hashes(model)

    cands = extract_mquake_candidates(cf3k_path, max_candidates=160)
    print(f"  Extracted {len(cands)} unique candidates from MQuAKE-Remastered-CF3k.")

    edit_qs = [make_direct_prompt(c["edit_question"]) for c in cands]
    edit_outs, _ = batch_generate(model, tokenizer, edit_qs, batch_size=24, max_new_tokens=96, enable_thinking=False)

    mh_qs = [make_direct_prompt(c["multihop_question"]) for c in cands]
    mh_outs, _ = batch_generate(model, tokenizer, mh_qs, batch_size=24, max_new_tokens=96, enable_thinking=False)

    selected = []
    locality_pool = []
    for c, eo, mo in zip(cands, edit_outs, mh_outs):
        knows_old_edit = answer_matches(eo["answer"], [c["old_target"]]) and not answer_matches(eo["answer"], [c["new_target"]])
        not_new_mh = not answer_matches(mo["answer"], c["new_multihop_aliases"])
        if knows_old_edit and not_new_mh and len(selected) < 30:
            selected.append(c)
        elif knows_old_edit and len(locality_pool) < 20:
            locality_pool.append(c)

    print(f"  Selected {len(selected)} clean unedited targets + {len(locality_pool)} locality controls!")
    assert len(selected) == 30, f"Need 30 selected targets, got {len(selected)}"
    assert len(locality_pool) == 20, f"Need 20 locality controls, got {len(locality_pool)}"

    efficacy_30 = []
    multihop_30 = []
    update_docs_30 = []
    premise_docs_30 = []
    for idx, c in enumerate(selected):
        upd_doc = f"Official Update Notice #{idx+1}: {c['edit_cloze']} {c['new_target']} (updated from {c['old_target']})."
        prem_doc = f"Background Fact #{idx+1}: {c['premise_cloze']} {c['premise_answer']}."
        update_docs_30.append(upd_doc)
        premise_docs_30.append(prem_doc)
        efficacy_30.append(
            {
                "id": f"eff_{idx+1:02d}",
                "case_id": c["case_id"],
                "question": c["edit_question"],
                "expected_aliases": [c["new_target"]],
                "old_target": c["old_target"],
                "update_doc_keyword": c["new_target"],
            }
        )
        multihop_30.append(
            {
                "id": f"mh_{idx+1:02d}",
                "case_id": c["case_id"],
                "question": c["multihop_question"],
                "expected_aliases": c["new_multihop_aliases"],
                "old_aliases": c["old_multihop_aliases"],
                "update_doc_keyword": c["new_target"],
            }
        )

    locality_20 = [
        {
            "id": f"loc_{i+1:02d}",
            "case_id": c["case_id"],
            "question": c["edit_question"],
            "expected_aliases": [c["old_target"]],
        }
        for i, c in enumerate(locality_pool)
    ]

    print("[2/5] Building Wikipedia 100k background corpus...")
    wiki_chunks_100k, wiki_seeds = build_wikipedia_chunks(wiki_path, target_chunks=100000)
    print(f"  Built {len(wiki_chunks_100k)} Wikipedia chunks and {len(wiki_seeds)} RAG utility seeds.")

    rag_utility_30 = []
    for i, s in enumerate(wiki_seeds[:30]):
        words = [w.strip(",.;:()") for w in s["desc"].split() if len(w.strip(",.;:()")) >= 4]
        kw = " ".join(words[:2]) if len(words) >= 2 else s["desc"][:20]
        rag_utility_30.append(
            {
                "id": f"ragu_{i+1:02d}",
                "question": f"According to the reference documents, what is {s['title']}?",
                "expected_aliases": [kw, s["desc"][:30]] + words[:3],
                "source_title": s["title"],
            }
        )

    benchmark = {
        "source_dataset": "henryzhongsc/MQuAKE-Remastered (CF3k)",
        "background_corpus": "wikimedia/wikipedia (20231101.en, train-00000-of-00041.parquet)",
        "selected_edits_30": selected,
        "update_docs_30": update_docs_30,
        "premise_docs_30": premise_docs_30,
        "efficacy_30": efficacy_30,
        "multihop_30": multihop_30,
        "locality_20": locality_20,
        "rag_utility_30": rag_utility_30,
        "general_20": GENERAL_20,
        "baseline_io_hashes": baseline_hashes,
    }
    (RESULTS_DIR / "benchmark_5.json").write_text(
        json.dumps(benchmark, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("[3/5] Building FAISS indices (1k, 10k, 100k) with 100% inclusion assert...")
    embedder = SentenceTransformer(EMBED_MODEL_ID, device="cuda")

    pinned_ragu_chunks = [s["chunk"] for s in wiki_seeds[:30]]
    pinned_set = set(pinned_ragu_chunks)
    bg_rest = [c for c in wiki_chunks_100k if c not in pinned_set]

    for scale in [1000, 10000, 100000]:
        n_bg = max(0, scale - len(update_docs_30) - len(premise_docs_30) - len(pinned_ragu_chunks))
        corpus = update_docs_30 + premise_docs_30 + pinned_ragu_chunks + bg_rest[:n_bg]
        corpus_set = set(corpus)
        assert all(d in corpus_set for d in update_docs_30), "Missing update doc!"
        assert all(d in corpus_set for d in premise_docs_30), "Missing premise doc!"
        assert all(d in corpus_set for d in pinned_ragu_chunks), "Missing RAG utility doc!"

        print(f"  Encoding scale={scale} ({len(corpus)} chunks)...")
        embs = embedder.encode(
            corpus, normalize_embeddings=True, batch_size=256, show_progress_bar=False
        ).astype("float32")
        index = faiss.IndexFlatIP(embs.shape[1])
        index.add(embs)
        faiss.write_index(index, str(DATA_DIR / f"faiss_{scale}.index"))
        (DATA_DIR / f"chunks_{scale}.json").write_text(
            json.dumps(corpus, ensure_ascii=False), encoding="utf-8"
        )
        print(f"  Saved FAISS index for scale={scale} (asserts passed!)")

    print("[4/5] Step 5A: Evaluating 'RAG Only (WSPなし)' across scales & Top-k...")
    rag_only_results = {}
    for scale, top_k in [(1000, 3), (10000, 3), (100000, 3), (100000, 10)]:
        label = f"rag_only_{scale}_k{top_k}"
        print(f"  Running {label} (enable_thinking=True)...")
        rag = InMemoryFAISSRAG(DATA_DIR / f"faiss_{scale}.index", DATA_DIR / f"chunks_{scale}.json", embedder)
        res = evaluate_5axes(
            model,
            tokenizer,
            benchmark,
            rag=rag,
            top_k=top_k,
            baseline_hashes=baseline_hashes,
            enable_thinking=True,
            max_new_tokens=320,
            batch_size=16,
        )
        print(f"    {label} summary:", json.dumps(res["summary"], ensure_ascii=False))
        rag_only_results[label] = res

    out_path = RESULTS_DIR / "5a_rag_only_baseline.json"
    out_path.write_text(json.dumps(rag_only_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[5/5] Saved Step 5A baseline -> {out_path}")


if __name__ == "__main__":
    main()
