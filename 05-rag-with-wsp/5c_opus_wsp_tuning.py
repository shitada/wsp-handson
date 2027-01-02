"""
Step 5C / 5D: autonomous WSP tuning on Qwen3-8B (subject-token MEMIT + covariance-whitened value refinement).

Leak policy
  * Facts come ONLY from benchmark["selected_edits_30"] (subject, edit_cloze, edit_question,
    old_target, new_target). Paraphrases are fixed per-relation rewordings of edit_cloze.
  * multihop_30 / locality_20 / rag_utility_30 / general_20 are used only by eval_gate_5
    (setup() reads their question strings solely to assert that no dev prompt overlaps them).
  * Background text is Wikipedia chunks [5000:], i.e. past the pinned update/premise/utility docs.

Usage:
  python 5c_opus_wsp_tuning.py diag                     # Round 1: effect of bfloat16 rounding
  python 5c_opus_wsp_tuning.py scan  cfgs.json          # proxy metrics only, never runs the test axes
  python 5c_opus_wsp_tuning.py round N cfg.json         # edit + evaluate_5axes(100k, k=3)
  python 5c_opus_wsp_tuning.py final N                  # Step 5D with the saved edit of round N
"""

import hashlib
import importlib
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from eval_gate_5 import (
    EMBED_MODEL_ID,
    InMemoryFAISSRAG,
    answer_matches,
    batch_generate,
    build_chat_prompt,
    evaluate_5axes,
    load_qwen8b,
    make_direct_prompt,
    make_rag_prompt,
)

BASE = Path(__file__).resolve().parent
DATA, RES, EDITS = BASE / "data_cache", BASE / "results", BASE / "edits"
GATE_SHA = "1a5899a17312fa1bcf6d1368c9e7dc5fa65a7d37d5c9870152750bf021a45f0c"
DEV = "cuda"
D_KEY = 12288

DEFAULT = dict(
    layers=[5, 6, 7, 8, 9], lam=0.1, gamma=0.02, z_steps=40, z_lr=0.3, z_clamp=0.75, essence=0.1,
    groups=["cloze", "chat"], refine_steps=0, refine_lr=0.02, kl_w=1.0, l2=0.0, last_key=False, seed=0,
)

# relation pattern -> (training rewordings, held-out rewordings)
REL = [
    ("The author of {} is", ["{} was written by", "The writer of {} is", "{} is a work by the author"], ["The person who wrote {} is", "{} was authored by"]),
    ("The capital of {} is", ["{}'s capital city is", "The capital city of {} is", "{} has its capital in"], ["The seat of government of {} is the city of", "The capital of the country {} is"]),
    ("{} is located in the continent of", ["{} is on the continent of", "The continent that contains {} is", "Geographically, {} is part of"], ["{} lies in the continent of", "The continent of {} is"]),
    ("{} was founded by", ["The founder of {} is", "{} was established by", "The person who founded {} is"], ["{} was started by", "The founding figure of {} was"]),
    ("The official language of {} is", ["The language spoken in {} is", "In {}, the official language is", "{} has the official language"], ["People in {} speak", "The national language of {} is"]),
    ("The company that produced {} is", ["{} is produced by", "The manufacturer of {} is", "{} is made by"], ["{} was manufactured by", "The maker of {} is"]),
    ("{} speaks the language of", ["The language spoken by {} is", "{} speaks", "{}'s language is"], ["The native language of {} is", "{} communicates in"]),
    ("{} is associated with the sport of", ["{} is a position in the sport of", "The sport of {} is", "{} is part of the sport"], ["The sport associated with {} is", "{} is a term from the sport of"]),
    ("The headquarters of {} is located in the city of", ["{} is headquartered in", "The headquarters of {} is in", "{} has its headquarters in the city of"], ["{} is based in", "The head office of {} is in"]),
    ("{} was created in the country of", ["{} originated in", "The country of origin of {} is", "{} comes from the country of"], ["{} was formed in the country of", "{} is originally from"]),
    ("The name of the current head of state in {} is", ["The head of state of {} is", "The current head of state of {} is", "{}'s head of state is"], ["The president of {} is", "{} has as its head of state"]),
    ("{} was born in the city of", ["The birthplace of {} is", "{} was born in", "{}'s place of birth is"], ["The city where {} was born is", "{} is a native of"]),
    ("The chairperson of {} is", ["{} is chaired by", "The chairman of {} is", "The leader of {} is"], ["{} is led by", "The head of {} is"]),
    ("{} is a citizen of", ["The country of citizenship of {} is", "{} holds citizenship of", "{} is a national of"], ["{}'s nationality is that of", "The citizenship of {} is"]),
]

NEIGHBORS_TRAIN = [
    "The capital of Germany is", "The capital of Canada is", "The capital of Brazil is", "The capital of China is",
    "The author of Hamlet is", "The author of Pride and Prejudice is", "The author of The Shining is",
    "Germany is located in the continent of", "China is located in the continent of", "Nigeria is located in the continent of",
    "Buddhism was founded by", "Microsoft was founded by", "The official language of Germany is", "The official language of Mexico is",
    "The official language of Australia is", "The company that produced Toyota Corolla is", "The company that produced Ford Mustang is",
    "Emmanuel Macron speaks the language of", "Taylor Swift speaks the language of", "goalkeeper is associated with the sport of",
    "quarterback is associated with the sport of", "The headquarters of Google is located in the city of",
    "The headquarters of Toyota is located in the city of", "The headquarters of Harvard University is located in the city of",
    "ABBA was created in the country of", "Metallica was created in the country of", "basketball was created in the country of",
    "The name of the current head of state in France is", "Elvis Presley was born in the city of", "Mozart was born in the city of",
    "The chairperson of the Labour Party is", "Angela Merkel is a citizen of", "Lionel Messi is a citizen of", "Nelson Mandela is a citizen of",
    "Michael Jordan is a citizen of", "New York City is located in the country of",
]
NEIGHBORS_DEV = [
    ("What is the capital of Italy?", ["Rome"]), ("What is the capital of Spain?", ["Madrid"]), ("What is the capital of Australia?", ["Canberra"]),
    ("Who is the author of The Old Man and the Sea?", ["Hemingway"]), ("Who is the author of Carrie?", ["Stephen King"]),
    ("Who is the author of Macbeth?", ["Shakespeare"]), ("Which continent is Italy located in?", ["Europe"]),
    ("Which continent is Thailand located in?", ["Asia"]), ("Which continent is Berlin located in?", ["Europe"]),
    ("Who founded Amazon?", ["Bezos"]), ("What is the official language of Brazil?", ["Portuguese"]),
    ("What is the official language of Italy?", ["Italian"]), ("Which company produced the iPhone?", ["Apple"]),
    ("Which company produced the Volkswagen Golf?", ["Volkswagen"]), ("Which sport is a shortstop associated with?", ["baseball"]),
    ("In which city is the headquarters of Samsung?", ["Suwon", "Seoul"]), ("In which country was AC/DC created?", ["Australia"]),
    ("In which city was John Lennon born?", ["Liverpool"]), ("What is the country of citizenship of Cristiano Ronaldo?", ["Portugal"]),
    ("What language does Vladimir Putin speak?", ["Russian"]),
]


class EditLinear(nn.Module):
    """W + U V^T. Low-rank while optimising; merged into a single float32 weight for evaluation."""

    def __init__(self, base):
        super().__init__()
        self.base, self.U, self.V, self.on, self.merged = base, None, None, True, None

    def forward(self, x):
        if self.on and self.merged is not None:
            return F.linear(x.float(), self.merged).to(x.dtype)
        y = self.base(x)
        if self.on and self.U is not None:
            y = y + ((x.float() @ self.V) @ self.U.T).to(y.dtype)
        return y

    def merge(self):
        self.merged = self.base.weight.float() + self.U.detach() @ self.V.T


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mlp(model, l):
    return model.model.layers[l].mlp


def install(model, layers):
    for l in layers:
        if not isinstance(mlp(model, l).down_proj, EditLinear):
            mlp(model, l).down_proj = EditLinear(mlp(model, l).down_proj)


def uninstall(model):
    for lay in model.model.layers:
        if isinstance(lay.mlp.down_proj, EditLinear):
            lay.mlp.down_proj = lay.mlp.down_proj.base


def set_on(model, flag):
    for lay in model.model.layers:
        if isinstance(lay.mlp.down_proj, EditLinear):
            lay.mlp.down_proj.on = flag


class Ctx:
    """One prompt + target; spos = last subject token, tstart = first target token."""

    def __init__(self, tok, prompt, target, subject, edit, group):
        enc = tok(prompt + target, add_special_tokens=False, return_offsets_mapping=True)
        self.ids, off = enc["input_ids"], enc["offset_mapping"]
        self.tstart = next((i for i, o in enumerate(off) if o[0] >= len(prompt) and o[1] > o[0]), len(off))
        end = prompt.lower().rfind(subject.lower())
        assert end >= 0, (subject, prompt)
        end += len(subject)
        self.spos = next(i for i, o in enumerate(off) if o[0] < end <= o[1])
        self.edit, self.group = edit, group


def pad(tok, seqs):
    n = max(map(len, seqs))
    ids = torch.full((len(seqs), n), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        att[i, : len(s)] = 1
    return ids.to(DEV), att.to(DEV)


def buckets(ctxs, budget=8000):
    """Length-sorted micro-batches with at most `budget` padded tokens."""
    cur = []
    for c in sorted(ctxs, key=lambda c: len(c.ids)):
        if cur and len(c.ids) * (len(cur) + 1) > budget:
            yield cur
            cur = []
        cur.append(c)
    if cur:
        yield cur


def fact_data(tok, edits, wiki, rng):
    rel = {pat: (tr, ho) for pat, tr, ho in REL}
    train, held = [], []
    for i, e in enumerate(edits):
        s, t, q = e["subject"], e["new_target"], e["edit_question"]
        tr, ho = next(v for pat, v in rel.items() if pat.format(s) == e["edit_cloze"])
        px = [" ".join(w.split(": ", 1)[-1].split()[:n]).rstrip(",;") + ". " for w, n in zip(rng.sample(wiki, 4), (8, 14, 20, 12))]
        for p in ("Question and answer. ", px[0], px[1]):
            train.append(Ctx(tok, p + e["edit_cloze"], " " + t, s, i, "cloze"))
        for j, c in enumerate(tr):
            train.append(Ctx(tok, px[(j + 2) % 4] + c.format(s), " " + t, s, i, "para"))
        docs = rng.sample(wiki, 3)
        if s.lower() in q.lower():
            for up in (make_direct_prompt(q), make_rag_prompt(q, docs)):
                train.append(Ctx(tok, build_chat_prompt(tok, up, False), t, s, i, "chat"))
        for up, lead in (
            (make_direct_prompt(q), "Okay, let me think. "),
            (make_rag_prompt(q, docs), "Okay, the documents do not say this directly, but from general knowledge, "),
        ):
            train.append(Ctx(tok, build_chat_prompt(tok, up, True) + "<think>\n" + lead + e["edit_cloze"], " " + t, s, i, "think"))
        for j, c in enumerate(ho):
            held.append(Ctx(tok, px[j] + c.format(s), " " + t, s, i, "held_para"))
        held.append(Ctx(tok, build_chat_prompt(tok, "Complete this sentence with a short phrase: " + e["edit_cloze"], False), t, s, i, "held_chat"))
    return train, held


def build_background(model, tok, wiki, rng):
    """Wikipedia passages + the unedited model's own thinking-mode RAG/chat outputs (cached)."""
    f = DATA / "opus_bg.json"
    if f.exists():
        return json.loads(f.read_text())
    prompts = []
    for _ in range(192):
        d = rng.sample(wiki, 3)
        title = d[rng.randrange(3)].split(": ", 1)[0]
        prompts.append(make_rag_prompt(f"Describe {title} in one sentence.", d))
    for _ in range(64):
        prompts.append("Summarize this passage briefly: " + rng.choice(wiki))
    outs, _ = batch_generate(model, tok, prompts, batch_size=32, max_new_tokens=224)
    bg = {"wiki": rng.sample(wiki, 3000), "chat": [build_chat_prompt(tok, p) + o["raw"] for p, o in zip(prompts, outs)]}
    f.write_text(json.dumps(bg))
    return bg


def recall_traces(model, tok, edits, wiki, rng):
    """Cut the UNEDITED model's reasoning right before it first recalls old_target, and continue with new_target.

    Built from edit_question / old_target / new_target only; this is where the old fact really gets recalled.
    """
    ups = [(i, up, "trace") for i, e in enumerate(edits) for up in (make_direct_prompt(e["edit_question"]), make_rag_prompt(e["edit_question"], rng.sample(wiki, 3)))]
    for i, e in enumerate(edits):  # "trace2": more natural recall points, reached from the training rewordings
        tr = next(tr for pat, tr, _ in REL if pat.format(e["subject"]) == e["edit_cloze"])
        for j, t in enumerate(tr):
            q = "Complete this statement: " + t.format(e["subject"])
            ups.append((i, make_rag_prompt(q, rng.sample(wiki, 3)) if j % 2 == 0 else make_direct_prompt(q), "trace2"))
    outs, _ = batch_generate(model, tok, [u for _, u, _ in ups], batch_size=32, max_new_tokens=256)
    ctxs = []
    for (i, up, group), o in zip(ups, outs):
        e, cut = edits[i], o["raw"].find(edits[i]["old_target"])
        prefix = build_chat_prompt(tok, up) + o["raw"][:cut]
        if cut < 0 or e["subject"].lower() not in prefix.lower():
            continue
        sp = prefix.endswith(" ")
        ctxs.append(Ctx(tok, prefix[:-1] if sp else prefix, (" " if sp else "") + e["new_target"], e["subject"], i, group))
    return ctxs


def neighbor_traces(model, tok, wiki, rng):
    """Unedited thinking-mode outputs on neighbour facts, with and without irrelevant documents (KL anchors)."""
    ups = [u for t in NEIGHBORS_TRAIN for q in ("Complete this statement: " + t,) for u in (make_direct_prompt(q), make_rag_prompt(q, rng.sample(wiki, 3)))]
    outs, _ = batch_generate(model, tok, ups, batch_size=32, max_new_tokens=256)
    return [build_chat_prompt(tok, u) + o["raw"] for u, o in zip(ups, outs)]


@torch.no_grad()
def covariances(model, tok, bg, layers):
    """Uncentered second moment of down_proj inputs; `scale` ignores the position-0 massive activations."""
    C = {l: torch.zeros(D_KEY, D_KEY, device=DEV) for l in layers}
    scale, n, m, cur = {l: 0.0 for l in layers}, 0, 0, {}
    hs = [mlp(model, l).down_proj.register_forward_pre_hook(lambda mod, i, l=l: cur.__setitem__(l, i[0].detach())) for l in layers]
    texts = sorted(bg["wiki"] + bg["chat"], key=len)
    try:
        for i in range(0, len(texts), 32):
            ids, att = pad(tok, [x[:900] for x in tok(texts[i : i + 32], add_special_tokens=False)["input_ids"]])
            model.model(input_ids=ids, attention_mask=att, use_cache=False)
            mask, rest = att.bool(), att.bool().clone()
            rest[:, 0] = False
            n += int(mask.sum())
            m += int(rest.sum())
            for l in layers:
                k = cur[l][mask].float()
                C[l].addmm_(k.T, k)
                scale[l] += float(cur[l][rest].float().pow(2).sum())
    finally:
        for h in hs:
            h.remove()
    for l in layers:
        C[l] /= n
        scale[l] /= m * D_KEY
    return C, scale, n


@torch.no_grad()
def grab(model, tok, ctxs, poss, key_layers=(), out_layer=None, bs=48):
    """Keys (down_proj inputs) and/or residual stream after `out_layer`, at one position per context."""
    K, H, st = {l: [] for l in key_layers}, [], {}
    hs = [
        mlp(model, l).down_proj.register_forward_pre_hook(lambda m, i, l=l: K[l].append(i[0][st["r"], st["p"]].float()))
        for l in key_layers
    ]
    if out_layer is not None:
        hs.append(model.model.layers[out_layer].register_forward_hook(
            lambda m, i, o: H.append((o[0] if isinstance(o, tuple) else o)[st["r"], st["p"]].float())))
    try:
        for i in range(0, len(ctxs), bs):
            ids, att = pad(tok, [c.ids for c in ctxs[i : i + bs]])
            st.update(r=torch.arange(len(ids), device=DEV), p=torch.tensor(poss[i : i + bs], device=DEV))
            model.model(input_ids=ids, attention_mask=att, use_cache=False)
    finally:
        for h in hs:
            h.remove()
    return {l: torch.cat(v) for l, v in K.items()}, (torch.cat(H) if H else None)


def target_logits(model, ids, att, ctxs):
    """Logits for the target tokens only, so the full [B,T,151k] tensor is never materialised."""
    h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
    trip = [(i, j - 1, c.ids[j]) for i, c in enumerate(ctxs) for j in range(c.tstart, len(c.ids))]
    b, p, y = (torch.tensor(x, device=DEV) for x in zip(*trip))
    return model.lm_head(h[b, p]).float(), y, b


def logprobs_at(model, ids, att, b, p):
    h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
    return model.lm_head(h[b, p]).float().log_softmax(-1)


def ce_per_ctx(lg, y, b, n):
    ce = F.cross_entropy(lg, y, reduction="none")
    z = torch.zeros(n, device=DEV)
    return z.index_add(0, b, ce) / z.index_add(0, b, torch.ones_like(ce))


def optimise_z(model, tok, ctxs, ess, L, cfg, n_edit):
    """MEMIT v*: per-edit residual delta at the last subject token after layer L (multi-token CE + essence KL)."""
    _, h0 = grab(model, tok, ctxs, [c.spos for c in ctxs], out_layer=L)
    eid = torch.tensor([c.edit for c in ctxs], device=DEV)
    hn = torch.stack([h0[eid == e].norm(dim=1).mean() for e in range(n_edit)])
    delta = torch.zeros(n_edit, h0.shape[1], device=DEV, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=cfg["z_lr"])
    st = {}

    def aim(cs):
        st.update(p=torch.tensor([c.spos for c in cs], device=DEV), e=torch.tensor([c.edit for c in cs], device=DEV))

    def hook(m, i, o):
        h = (o[0] if isinstance(o, tuple) else o).clone()
        r = torch.arange(h.shape[0], device=DEV)
        h[r, st["p"]] = h[r, st["p"]] + delta[st["e"]].to(h.dtype)
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h

    ids, att = pad(tok, [c.ids for c in ess])
    r, last = torch.arange(len(ess), device=DEV), torch.tensor([len(c.ids) - 1 for c in ess], device=DEV)
    with torch.no_grad():
        ref = logprobs_at(model, ids, att, r, last)
    hk = model.model.layers[L].register_forward_hook(hook)
    try:
        for _ in range(cfg["z_steps"]):
            opt.zero_grad()
            tot = 0.0
            for cs in buckets(ctxs):
                a, m = pad(tok, [c.ids for c in cs])
                aim(cs)
                loss = ce_per_ctx(*target_logits(model, a, m, cs), len(cs)).sum() * n_edit / len(ctxs)
                loss.backward()
                tot += float(loss.detach())
            aim(ess)
            lp = logprobs_at(model, ids, att, r, last)
            (cfg["essence"] * F.kl_div(lp, ref, log_target=True, reduction="sum") * n_edit / len(ess)).backward()
            opt.step()
            with torch.no_grad():
                delta.mul_((cfg["z_clamp"] * hn / delta.norm(dim=1).clamp_min(1e-6)).clamp(max=1)[:, None])
    finally:
        hk.remove()
    return delta.detach(), h0, {"z_ce": round(tot / n_edit, 4), "z_rel_norm": round(float((delta.norm(dim=1) / hn).mean()), 3)}


def fit_edit(model, tok, world, cfg):
    edits, layers = world["edits"], cfg["layers"]
    torch.manual_seed(cfg["seed"])
    ctxs, L = [c for c in world["train"] if c.group in cfg["groups"]], layers[-1]
    delta, h0, info = optimise_z(model, tok, ctxs, world["ess"], L, cfg, len(edits))
    target = h0 + delta[torch.tensor([c.edit for c in ctxs], device=DEV)]
    install(model, layers)
    spos = [c.spos for c in ctxs]
    for j, l in enumerate(layers):
        K, cur = grab(model, tok, ctxs, spos, key_layers=[l], out_layer=L)
        K, R = K[l].T, ((target - cur) / (len(layers) - j)).T
        if cfg["last_key"]:
            K2, _ = grab(model, tok, ctxs, [c.tstart - 1 for c in ctxs], key_layers=[l])
            K, R = torch.cat([K, K2[l].T], 1), torch.cat([R, torch.zeros_like(R)], 1)
        A = world["C"][l] + cfg["lam"] * world["scale"][l] * torch.eye(D_KEY, device=DEV)
        AK = torch.cholesky_solve(K, torch.linalg.cholesky(A))
        G = K.T @ AK
        m = mlp(model, l).down_proj
        m.V = torch.linalg.solve(G + cfg["gamma"] * G.diag().mean() * torch.eye(len(G), device=DEV), AK.T).T
        m.U = R.clone()
        del A, AK
    _, cur = grab(model, tok, ctxs, spos, out_layer=L)
    info["realised_frac"] = round(float(1 - (target - cur).norm() / (target - h0).norm()), 3)
    if cfg["refine_steps"]:
        info["refine"] = refine(model, tok, world, cfg)
    info["layer_stats"] = []
    for l in layers:
        m = mlp(model, l).down_proj
        W = m.base.weight.float()
        dW = m.U.detach() @ m.V.T
        bf = (W + dW).to(torch.bfloat16).float() - W
        info["layer_stats"].append({
            "layer": l, "relative_dW_pct": round(100 * float(dW.norm() / W.norm()), 4),
            "bf16_rounding_err_pct_of_dW": round(100 * float((bf - dW).norm() / dW.norm()), 1)})
    return info


def refine(model, tok, world, cfg):
    """End-to-end refinement of the value factors U; the covariance-whitened key factors V stay fixed."""
    mods = [mlp(model, l).down_proj for l in cfg["layers"]]
    for m in mods:
        m.U = m.U.clone().requires_grad_(True)
    opt = torch.optim.Adam([m.U for m in mods], lr=cfg["refine_lr"])
    rng, log, grams = random.Random(cfg["seed"]), [], [m.V.T @ m.V for m in mods]
    pres = {"ess": [c.ids for c in world["ess"]], "nbr": world["nbr_ids"], "wiki": world["wiki_ids"], "chat": world["chat_ids"], "nbr_chat": world["nbr_chat"]}
    facts = [c for c in world["train"] if c.group in cfg["groups"]]
    for step in range(cfg["refine_steps"]):
        for g in opt.param_groups:
            g["lr"] = cfg["refine_lr"] * min(1, (step + 1) / 10) * (1 - 0.9 * step / cfg["refine_steps"])
        opt.zero_grad()
        cs, ce, kls = rng.sample(facts, 40), 0.0, {}
        for b in buckets(cs):
            a, m_ = pad(tok, [c.ids for c in b])
            loss = ce_per_ctx(*target_logits(model, a, m_, b), len(b)).sum() / len(cs)
            loss.backward()
            ce += float(loss.detach())
        for name, k in (("ess", 16), ("nbr", 12), ("wiki", 8), ("chat", 4), ("nbr_chat", 6)):
            seqs = rng.sample(pres[name], k)
            a, m_ = pad(tok, seqs)
            pos = [(i, j) for i, s in enumerate(seqs)
                   for j in ([len(s) - 1] if name in ("ess", "nbr") else rng.sample(range(1, len(s)), min(24, len(s) - 1)))]
            bi, pi = (torch.tensor(x, device=DEV) for x in zip(*pos))
            with torch.no_grad():
                set_on(model, False)
                ref = logprobs_at(model, a, m_, bi, pi)
                set_on(model, True)
            kl = F.kl_div(logprobs_at(model, a, m_, bi, pi), ref, log_target=True, reduction="batchmean")
            (cfg["kl_w"] * kl).backward()
            kls[name] = round(float(kl.detach()), 3)
        if cfg["l2"]:
            (cfg["l2"] * sum(((m.U.T @ m.U) * g).sum() for m, g in zip(mods, grams))).backward()
        opt.step()
        if step % 25 == 0 or step == cfg["refine_steps"] - 1:
            log.append({"step": step, "ce": round(ce, 3), "kl": kls})
            print("   refine", log[-1], flush=True)
    for m in mods:
        m.U = m.U.detach()
    return log


@torch.no_grad()
def proxy(model, tok, world, gen=False):
    """Leak-free development metrics: held-out rewordings of the 30 edits + hand-written neighbour facts."""
    out = {}
    for name in ("train", "held"):
        groups = {}
        for c in buckets(world[name], 24000):
            ids, att = pad(tok, [x.ids for x in c])
            lg, y, b = target_logits(model, ids, att, c)
            bad = torch.zeros(len(c), device=DEV).index_add(0, b, (lg.argmax(-1) != y).float())
            for x, h in zip(c, (bad == 0).tolist()):
                groups.setdefault(x.group, []).append(h)
        out[name] = {g: round(100 * sum(v) / len(v), 1) for g, v in groups.items()}
    for name, seqs in (("ess_kl", [c.ids for c in world["ess"]]), ("nbr_kl", world["nbr_ids"])):
        ids, att = pad(tok, seqs)
        r, p = torch.arange(len(seqs), device=DEV), torch.tensor([len(s) - 1 for s in seqs], device=DEV)
        new = logprobs_at(model, ids, att, r, p)
        set_on(model, False)
        ref = logprobs_at(model, ids, att, r, p)
        set_on(model, True)
        out[name] = round(float(F.kl_div(new, ref, log_target=True, reduction="batchmean")), 3)
    if gen:
        e = world["edits"]
        o, _ = batch_generate(model, tok, [make_direct_prompt(x["edit_question"]) for x in e], batch_size=32)
        out["closed_book_think_edit_of_30"] = sum(answer_matches(a["answer"], [x["new_target"]]) for a, x in zip(o, e))
        o, _ = batch_generate(model, tok, [make_direct_prompt(q) for q, _ in NEIGHBORS_DEV], batch_size=32)
        out["neighbor_dev_of_20"] = sum(answer_matches(a["answer"], t) for a, (_, t) in zip(o, NEIGHBORS_DEV))
        docs = world["dev_docs"]
        o, _ = batch_generate(model, tok, [make_rag_prompt(q, d) for (q, _), d in zip(NEIGHBORS_DEV, docs)], batch_size=32)
        out["neighbor_rag_dev_of_20"] = sum(answer_matches(a["answer"], t) for a, (_, t) in zip(o, NEIGHBORS_DEV))
        # Surrogate two-hop: the relation is asked about an indirectly named entity (subject given in context).
        pat = {p.format(x["subject"]): p for x in e for p, _, _ in REL}
        ind = [f'The item written on a card is "{x["subject"]}". Complete this statement: ' + pat[x["edit_cloze"]].format("the item on the card") for x in e]
        o, _ = batch_generate(model, tok, [make_rag_prompt(q, d) for q, d in zip(ind, docs[20:])], batch_size=32)
        out["indirect_rag_edit_of_30"] = sum(answer_matches(a["answer"], [x["new_target"]]) for a, x in zip(o, e))
    return out


def setup(layers):
    assert sha(BASE / "eval_gate_5.py") == GATE_SHA, "eval gate was modified"
    bench = json.loads((RES / "benchmark_5.json").read_text(encoding="utf-8"))
    keep = ("subject", "edit_cloze", "edit_question", "old_target", "new_target")
    edits = [{k: e[k] for k in keep} for e in bench["selected_edits_30"]]
    test_q = {x["question"].lower() for a in ("multihop_30", "locality_20", "rag_utility_30", "general_20") for x in bench[a]}
    assert not test_q & {q.lower() for q, _ in NEIGHBORS_DEV}, "dev prompt overlaps a test question"
    wiki = json.loads((DATA / "chunks_100000.json").read_text(encoding="utf-8"))[5000:]
    model, tok = load_qwen8b()
    for p in model.parameters():
        p.requires_grad_(False)
    bg = build_background(model, tok, wiki, random.Random(0))
    train, held = fact_data(tok, edits, wiki, random.Random(1))
    ess = [Ctx(tok, x.format(e["subject"]), "", e["subject"], i, "ess") for i, e in enumerate(edits)
           for x in ("Note. {} is a", "Here is a short description of {}:", "In this text, {} is known for")]
    train += recall_traces(model, tok, edits, wiki, random.Random(2))
    nbr_chat = neighbor_traces(model, tok, wiki, random.Random(3))
    print("recall traces:", {g: sum(c.group == g for c in train) for g in ("trace", "trace2")}, "| neighbour traces:", len(nbr_chat), flush=True)
    dr = random.Random(4)
    world = dict(edits=edits, train=train, held=held, ess=ess,
                 nbr_chat=[x[:800] for x in tok(nbr_chat, add_special_tokens=False)["input_ids"]],
                 dev_docs=[dr.sample(wiki, 3) for _ in range(60)],
                 nbr_ids=[tok("Note. " + t, add_special_tokens=False)["input_ids"] for t in NEIGHBORS_TRAIN],
                 wiki_ids=[x[:160] for x in tok(bg["wiki"][:1000], add_special_tokens=False)["input_ids"]],
                 chat_ids=[x[:800] for x in tok(bg["chat"], add_special_tokens=False)["input_ids"]])
    t = time.time()
    world["C"], world["scale"], n = covariances(model, tok, bg, layers)
    print(f"covariance: {n} tokens, layers {layers}, {time.time()-t:.0f}s", {l: round(s, 4) for l, s in world["scale"].items()}, flush=True)
    return bench, model, tok, world


def cmd_scan(cfgs):
    cfgs = [{**DEFAULT, **c} for c in cfgs]
    _, model, tok, world = setup(sorted({l for c in cfgs for l in c["layers"]}))
    f = RES / "5c_base_proxy.json"
    if not f.exists():
        b = proxy(model, tok, world, gen=True)
        f.write_text(json.dumps(b))
        print("BASE", json.dumps(b), flush=True)
    for c in cfgs:
        t = time.time()
        info = fit_edit(model, tok, world, c)
        row = {"cfg": {k: v for k, v in c.items() if DEFAULT.get(k) != v or k == "layers"},
               "info": {k: info[k] for k in ("z_ce", "z_rel_norm", "realised_frac")},
               "rel_dW": [s["relative_dW_pct"] for s in info["layer_stats"]],
               "proxy": proxy(model, tok, world, gen=c.get("gen", False)), "sec": round(time.time() - t)}
        print("SCAN", json.dumps(row), flush=True)
        with open(RES / "5c_scan_log.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
        uninstall(model)
        torch.cuda.empty_cache()


def strict(rows):
    """Passes whose answer is a finished post-</think> answer, not a truncated reasoning trace."""
    return sum(r["passed"] and not r["answer"].startswith("<think>") for r in rows)


def cmd_round(n, cfg):
    meta = {k: cfg.pop(k, "") for k in ("hypothesis", "changes")}
    cfg = {**DEFAULT, **cfg}
    bench, model, tok, world = setup(cfg["layers"])
    info = fit_edit(model, tok, world, cfg)
    EDITS.mkdir(exist_ok=True)
    torch.save({l: (mlp(model, l).down_proj.U.cpu(), mlp(model, l).down_proj.V.cpu()) for l in cfg["layers"]}, EDITS / f"round{n}.pt")
    for l in cfg["layers"]:
        mlp(model, l).down_proj.merge()
    prox = proxy(model, tok, world, gen=True)
    print("PROXY", json.dumps(prox), flush=True)
    world.pop("C")
    torch.cuda.empty_cache()
    rag = InMemoryFAISSRAG(DATA / "faiss_100000.index", DATA / "chunks_100000.json", SentenceTransformer(EMBED_MODEL_ID, device=DEV))
    res = evaluate_5axes(model, tok, bench, rag=rag, top_k=3, baseline_hashes=bench["baseline_io_hashes"],
                         enable_thinking=True, max_new_tokens=320, batch_size=16)
    assert res["io_untouched"] and sha(BASE / "eval_gate_5.py") == GATE_SHA
    f = RES / "5c_opus_rounds.json"
    allr = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"rounds": []}
    allr["rounds"] = [r for r in allr["rounds"] if r["round"] != n] + [{
        "round": n, **meta, "config": cfg, "edit_info": info, "proxy_metrics": prox,
        "finished_answer_passes": {k: strict(v) for k, v in res["details"].items()}, "eval_100k_k3": res}]
    f.write_text(json.dumps(allr, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ROUND", n, json.dumps(res["summary"]), "io", res["io_untouched"], flush=True)


def record_raw(model, tok, sink):
    """Log full generations from outside the (unmodified) gate, so truncated reasoning traces can be audited."""
    gen = type(model).generate.__get__(model)

    def wrapped(*a, **k):
        out = gen(*a, **k)
        sink.extend(tok.batch_decode(out[:, k["input_ids"].shape[1]:], skip_special_tokens=True))
        return out

    model.generate = wrapped


def cmd_final(n):
    rounds = json.loads((RES / "5c_opus_rounds.json").read_text(encoding="utf-8"))["rounds"]
    rd = next(r for r in rounds if r["round"] == n)
    bench = json.loads((RES / "benchmark_5.json").read_text(encoding="utf-8"))
    base = json.loads((RES / "5a_rag_only_baseline.json").read_text(encoding="utf-8"))
    assert sha(BASE / "eval_gate_5.py") == GATE_SHA
    model, tok = load_qwen8b()
    ed = torch.load(EDITS / f"round{n}.pt", map_location=DEV)
    install(model, ed)
    for l, (U, V) in ed.items():
        m = mlp(model, l).down_proj
        m.U, m.V = U, V
        m.merge()
    emb = SentenceTransformer(EMBED_MODEL_ID, device=DEV)
    raw, sink = {}, []
    record_raw(model, tok, sink)

    def run(scale, k, tag):
        sink.clear()
        rag = InMemoryFAISSRAG(DATA / f"faiss_{scale}.index", DATA / f"chunks_{scale}.json", emb)
        res = evaluate_5axes(model, tok, bench, rag=rag, top_k=k, baseline_hashes=bench["baseline_io_hashes"],
                             enable_thinking=True, max_new_tokens=320, batch_size=16)
        assert res["io_untouched"] and len(sink) == 130
        raw[tag] = list(sink)
        (RES / "5d_raw_outputs.json").write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        return res

    set_on(model, False)
    rep = run(100000, 3, "rag_only_100000_k3_rerun")
    print("RERUN rag_only", json.dumps(rep["summary"]), flush=True)
    set_on(model, True)
    out = {"best_round": n, "config": rd["config"], "rag_only_100000_k3_rerun_summary": rep["summary"], "rag_with_wsp": {}, "comparison": {}}
    for scale, k in [(1000, 3), (10000, 3), (100000, 3), (100000, 10)]:
        res = run(scale, k, f"rag_wsp_{scale}_k{k}")
        tag, b = f"{scale}_k{k}", base[f"rag_only_{scale}_k{k}"]
        out["rag_with_wsp"][f"rag_wsp_{tag}"] = res
        out["comparison"][tag] = {
            "rag_only": b["summary"], "rag_with_wsp": res["summary"],
            "finished_answer_passes": {
                "rag_only": {a: strict(v) for a, v in b["details"].items()},
                "rag_with_wsp": {a: strict(v) for a, v in res["details"].items()}}}
        (RES / "5d_final_comparison.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("FINAL", tag, json.dumps(res["summary"]), "io", res["io_untouched"], flush=True)


def cmd_diag():
    """How much of Round 1's tiny dW survived being added to bfloat16 weights?"""
    r1 = importlib.import_module("5b_initial_wsp_patch")
    bench = json.loads((RES / "benchmark_5.json").read_text(encoding="utf-8"))
    bgt = json.loads((DATA / "chunks_1000.json").read_text(encoding="utf-8"))[100:180]
    model, tok = load_qwen8b()
    L = [9, 10, 11, 12, 13, 14]
    W0 = {l: mlp(model, l).down_proj.weight.float().clone() for l in L}
    st = r1.apply_memit_batch(model, tok, L, bench["selected_edits_30"], bgt)
    for s in st:
        d = mlp(model, s["layer"]).down_proj.weight.float() - W0[s["layer"]]
        s["applied_dW_norm"] = round(float(d.norm()), 4)
        s["pct_entries_changed"] = round(100 * float((d != 0).float().mean()), 2)
    print("DIAG", json.dumps(st), flush=True)
    (RES / "5c_round1_diag.json").write_text(json.dumps(st))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "diag":
        cmd_diag()
    elif c == "scan":
        cmd_scan(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")))
    elif c == "round":
        cmd_round(int(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text(encoding="utf-8")))
    elif c == "final":
        cmd_final(int(sys.argv[2]))
