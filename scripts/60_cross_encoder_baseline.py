"""Baseline B3 of results/prereg_review3_ce_quant.md: off-the-shelf cross-encoder rerankers on the full MultiTQ test set.

  .venv/bin/python -I scripts/60_cross_encoder_baseline.py prep             (CPU: top-K inputs, hardwindow_date check)
  .venv/bin/python -I scripts/60_cross_encoder_baseline.py speed MODEL      (MPS: rate on 200 dev questions, K decision)
  .venv/bin/python -I scripts/60_cross_encoder_baseline.py score MODEL      (MPS, resumable in chunks of questions)
  .venv/bin/python -I scripts/60_cross_encoder_baseline.py lists            (CPU: the four top-30 lists)
  .venv/bin/python -I scripts/60_cross_encoder_baseline.py report           (CPU: LLM-free Hit@1, coverage@15, pairs)
MODEL is minilm (cross-encoder/ms-marco-MiniLM-L-6-v2) or bge (BAAI/bge-reranker-base).

Settings (K = 100 unless the speed rule of the registration sets 50 for a model; results/cross_encoder/k_<model>.txt):
  ce_<model>_none    the top K of the unreranked pool (cosine order = `none`) sorted by the cross-encoder score (ties:
                     original rank); facts after K keep their places.
  ce_<model>_hwdate  the top K of `hardwindow_date` over the whole pool (valid facts first, by cosine) sorted by the score
                     within the valid and within the invalid facts; valid facts stay first.
Pair = (stage_query(q), sentence of the fact), maximum length 128 tokens. Outputs: results/cross_encoder/
{inputs_meta.json, speed_<model>.json, k_<model>.txt, scores_<model>/chunk_*.npz, summary.csv, paired.csv,
per_question.csv, README.md}; cache/multitq_orig/rerank/ce_<model>_{none,hwdate}_rule_v2_ground_exact_anydate_top30_ids.npy.
No faiss is imported here.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DS = "multitq_orig"
TAG = "rule_v2_ground_exact_anydate"
D = ROOT / "cache" / DS
RDIR = D / "rerank"
OUT = ROOT / "results" / "cross_encoder"
KMAX = 100
CHUNK = 1000                     # questions per scoring chunk (resume unit)
MODELS = {"minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2", "bge": "BAAI/bge-reranker-base"}
COMPARE = ["none", "hardwindow_date", "tear_window", "tear_window_date", "kgx0_hardwindow_date", "kgx0_tear_window_date_dr"]


def lst_path(s):
    return RDIR / f"{s}_{TAG}_top30_ids.npy"


def k_of(m):
    f = OUT / f"k_{m}.txt"
    return int(f.read_text().split()[0]) if f.exists() else None


# ------------------------------------------------------------------------------------------------ prep (CPU)
def prep(_a):
    from tear.data.candidates import CandidatePool
    from tear.rerank.baselines import hardwindow_scores
    from tear.rerank.core import rerank
    from tear.rerank.features import build_features
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pool = CandidatePool(DS, 1000)
    slots = json.load(open(D / "slots_rule_v2.json")); anchors = json.load(open(D / "anchors.json"))
    order = [str(x) for x in json.load(open(RDIR / "question_order.json"))["question_ids"]]
    assert [pool.key(q) for q in pool.qs] == order
    none_saved = np.load(lst_path("none")); hw_saved = np.load(lst_path("hardwindow_date"))
    assert np.array_equal(pool.ids[:, :30], none_saved), "pool order differs from the saved none list"
    Q = len(order)
    hw_ids = np.empty((Q, KMAX), np.int32); hw_valid = np.empty((Q, KMAX), bool)
    for lo in range(0, Q, 4000):
        hi = min(Q, lo + 4000)
        sub = copy.copy(pool); sub.qs, sub.ids, sub.sims = pool.qs[lo:hi], pool.ids[lo:hi], pool.sims[lo:hi]
        Fe = build_features(sub, slots, None, "any", "exact", "v2", anchors, True, True)
        win = Fe["window_date"]
        perm = np.argsort(-hardwindow_scores(sub.sims, win), axis=1, kind="stable")
        ref = np.take_along_axis(sub.ids, rerank("hardwindow_date", sub.sims, Fe)[:, :30], axis=1)
        mine = np.take_along_axis(sub.ids, perm[:, :30], axis=1)
        if not (np.array_equal(mine, hw_saved[lo:hi]) and np.array_equal(ref, hw_saved[lo:hi])):
            raise SystemExit(f"hardwindow_date not reproduced in rows {lo}-{hi}")
        hw_ids[lo:hi] = np.take_along_axis(sub.ids, perm[:, :KMAX], axis=1)
        hw_valid[lo:hi] = np.take_along_axis(win, perm[:, :KMAX], axis=1)
        print(f"prep rows {lo}-{hi} ({time.time() - t0:.0f}s)", flush=True)
    np.save(OUT / "none_top100_ids.npy", pool.ids[:, :KMAX].astype(np.int32))
    np.save(OUT / "hwdate_top100_ids.npy", hw_ids); np.save(OUT / "hwdate_top100_valid.npy", hw_valid)
    # pairs to score per question at K = 100 and 50 (union of both settings)
    u100 = [len(set(pool.ids[i, :100]) | set(hw_ids[i, :100])) for i in range(Q)]
    u50 = [len(set(pool.ids[i, :50]) | set(hw_ids[i, :50])) for i in range(Q)]
    meta = {"questions": Q, "pairs_k100": int(sum(u100)), "pairs_k50": int(sum(u50)),
            "check": "hardwindow_date over the pool reproduces the saved top-30 list on every row",
            "valid_share_top100_hwdate": float(hw_valid.mean())}
    json.dump(meta, open(OUT / "inputs_meta.json", "w"), indent=1); print(meta, flush=True)


# ------------------------------------------------------------------------------------------------ model (MPS)
def load_model(m):
    import torch
    from sentence_transformers import CrossEncoder
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    return CrossEncoder(MODELS[m], max_length=128, device=dev), dev


def predict(ce, pairs, bs=256):
    """Scores in input order; pairs sorted by length for batching, then put back."""
    if not pairs:
        return np.zeros(0, np.float32)
    import torch
    lens = np.array([len(a) + len(b) for a, b in pairs]); o = np.argsort(lens, kind="stable")
    s = ce.predict([pairs[j] for j in o], batch_size=bs, show_progress_bar=False, convert_to_numpy=True,
                   activation_fct=torch.nn.Identity())        # raw logits: a sigmoid would tie scores near 1
    out = np.empty(len(pairs), np.float32); out[o] = np.asarray(s, np.float32).reshape(-1)
    return out


def truncated(ce, pairs):
    tok = ce.tokenizer
    n = 0
    for i in range(0, len(pairs), 4096):
        enc = tok([a for a, _ in pairs[i:i + 4096]], [b for _, b in pairs[i:i + 4096]], truncation=False)
        n += sum(len(x) > 128 for x in enc["input_ids"])
    return n


def speed(a):
    from tear.data.multitq import stage_query
    m = a.model; OUT.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(OUT / "inputs_meta.json"))
    qs = json.load(open(D / "questions_dev.json")); ids = np.load(D / "top1000_dev_ids.npy", mmap_mode="r")
    sents = (D / "sentences.txt").read_text(encoding="utf-8").splitlines()
    rng = np.random.default_rng(0); rows = rng.choice(len(qs), 200, replace=False)
    pairs = [(stage_query(qs[i]).rstrip("?") + "?", sents[int(f)]) for i in rows for f in ids[i, :KMAX]]
    ce, dev = load_model(m)
    predict(ce, pairs[:512])                                   # warm-up
    t0 = time.time(); predict(ce, pairs); dt = time.time() - t0
    rate = len(pairs) / dt
    est100 = meta["pairs_k100"] / rate / 3600; est50 = meta["pairs_k50"] / rate / 3600
    k = 100 if est100 <= 4.0 else 50
    rec = {"model": MODELS[m], "device": dev, "dev_pairs": len(pairs), "seconds": dt, "pairs_per_s": rate,
           "test_hours_k100": est100, "test_hours_k50": est50, "K": k}
    json.dump(rec, open(OUT / f"speed_{m}.json", "w"), indent=1)
    (OUT / f"k_{m}.txt").write_text(f"{k}  (rule of the registration: K=100 unless more than 4 h; measured {est100:.2f} h)\n")
    print(rec, flush=True)


def score(a):
    from tear.data.multitq import stage_query
    m = a.model; K = k_of(m)
    assert K, "run speed first"
    qs = json.load(open(D / "questions.json"))
    order = [str(x) for x in json.load(open(RDIR / "question_order.json"))["question_ids"]]
    assert [str(q["quid"]) for q in qs] == order
    sents = (D / "sentences.txt").read_text(encoding="utf-8").splitlines()
    nid = np.load(OUT / "none_top100_ids.npy"); hid = np.load(OUT / "hwdate_top100_ids.npy")
    sd = OUT / f"scores_{m}"; sd.mkdir(parents=True, exist_ok=True)
    ce = None; t0 = time.time(); Q = len(order); nq = 0
    for lo in range(0, Q, CHUNK):
        f = sd / f"chunk_{lo:05d}.npz"
        if f.exists():
            continue
        if ce is None:
            ce, dev = load_model(m); print(f"{MODELS[m]} on {dev}, K={K}", flush=True)
        hi = min(Q, lo + CHUNK)
        pairs, where = [], []
        for i in range(lo, hi):
            qt = stage_query(qs[i]).rstrip("?") + "?"
            u = list(dict.fromkeys([int(x) for x in nid[i, :K]] + [int(x) for x in hid[i, :K]]))
            where.append((len(pairs), u)); pairs += [(qt, sents[fid]) for fid in u]
        ntr = truncated(ce, pairs)
        s = predict(ce, pairs)
        sn = np.empty((hi - lo, K), np.float32); sh = np.empty((hi - lo, K), np.float32)
        for j, i in enumerate(range(lo, hi)):
            st, u = where[j]; d = {fid: s[st + t] for t, fid in enumerate(u)}
            sn[j] = [d[int(x)] for x in nid[i, :K]]; sh[j] = [d[int(x)] for x in hid[i, :K]]
        np.savez(f, none=sn, hwdate=sh, pairs=len(pairs), truncated=ntr)
        nq += hi - lo; el = time.time() - t0
        print(f"{m} rows {lo}-{hi}: {len(pairs)} pairs, {el / nq:.3f} s per question, truncated {ntr}", flush=True)
    print(f"{m}: scoring finished ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------------ lists and report (CPU)
def lists(_a):
    nid = np.load(OUT / "none_top100_ids.npy"); hid = np.load(OUT / "hwdate_top100_ids.npy")
    hval = np.load(OUT / "hwdate_top100_valid.npy")
    none30 = np.load(lst_path("none")); hw30 = np.load(lst_path("hardwindow_date"))
    for m in MODELS:
        K = k_of(m); sd = OUT / f"scores_{m}"
        files = sorted(sd.glob("chunk_*.npz")) if sd.exists() else []
        if K is None or len(files) * CHUNK < len(nid):
            print(f"{m}: not scored completely; skipped", flush=True); continue
        sn = np.concatenate([np.load(f)["none"] for f in files]); sh = np.concatenate([np.load(f)["hwdate"] for f in files])
        rank = np.arange(K)[None, :]
        pn = np.lexsort((np.broadcast_to(rank, sn.shape), -sn), axis=1)                    # score desc, then rank
        ln = np.take_along_axis(nid[:, :K], pn, axis=1)
        key_h = np.where(hval[:, :K], 0, 1)                                               # valid first
        ph = np.lexsort((np.broadcast_to(rank, sh.shape), -sh, key_h), axis=1)
        lh = np.take_along_axis(hid[:, :K], ph, axis=1)
        out_n = ln[:, :30] if K >= 30 else np.concatenate([ln, none30[:, K:30]], 1)
        out_h = lh[:, :30] if K >= 30 else np.concatenate([lh, hw30[:, K:30]], 1)
        np.save(lst_path(f"ce_{m}_none"), out_n.astype(np.int32)); np.save(lst_path(f"ce_{m}_hwdate"), out_h.astype(np.int32))
        tr = int(sum(int(np.load(f)["truncated"]) for f in files))
        print(f"{m}: lists written (K={K}; top-1 changed vs none {np.mean(out_n[:, 0] != none30[:, 0]):.3f}, "
              f"vs hardwindow_date {np.mean(out_h[:, 0] != hw30[:, 0]):.3f}; truncated pairs {tr})", flush=True)


def report(_a):
    import pandas as pd
    from tear.evaluation.coverage import AnswerMasks
    from tear.evaluation.hits import llmfree_rows
    from tear.evaluation.significance import mcnemar, paired_bootstrap
    t0 = time.time()
    qs = json.load(open(D / "questions.json")); slots = json.load(open(D / "slots_rule_v2.json"))
    voc = json.load(open(D / "vocab.json")); ents, rels, tss = voc["entities"], voc["relations"], voc["timestamps"]
    F = dict(np.load(D / "facts.npz"))
    order = [str(x) for x in json.load(open(RDIR / "question_order.json"))["question_ids"]]
    qby = {str(q["quid"]): q for q in qs}; Q = len(order)
    NEW = [f"ce_{m}_{v}" for m in MODELS for v in ("none", "hwdate") if lst_path(f"ce_{m}_{v}").exists()]
    settings = NEW + COMPARE
    L = {s: np.load(lst_path(s)) for s in settings}
    hit = {s: np.array([r[4] for r in llmfree_rows(L[s][:, 0], order, qby, slots, F, ents, tss, s)], bool) for s in settings}
    sm = AnswerMasks(ents, rels, tss); sizes = (len(ents), len(rels), len(tss))
    cov = {s: np.zeros(Q, bool) for s in settings}
    for i, k in enumerate(order):
        em, rm, tm = sm.union(qby[k]["answers"] if "answers" in qby[k] else [qby[k]["answer"]], sizes)
        for s in settings:
            c = L[s][i, :15]
            cov[s][i] = bool((em[F["s_id"][c]] | em[F["o_id"][c]] | rm[F["r_id"][c]] | tm[F["t_id"][c]]).any())
    for s, want in (("hardwindow_date", 0.398065), ("kgx0_hardwindow_date", 0.787648), ("kgx0_tear_window_date_dr", 0.846750)):
        got = hit[s].mean(); print(f"sanity {s}: {got:.6f} (stored {want:.6f})", flush=True)
        if abs(got - want) > 5e-7:
            raise SystemExit(f"sanity check failed for {s}")
    got = cov["hardwindow_date"].mean(); print(f"sanity hardwindow_date coverage@15: {got:.6f} (stored 0.757438)", flush=True)
    if abs(got - 0.757438) > 5e-7:
        raise SystemExit("sanity check failed for hardwindow_date coverage@15")
    import re
    cost, logt = {}, (ROOT / "logs" / "review3_chain.log").read_text() if (ROOT / "logs" / "review3_chain.log").exists() else ""
    for m in MODELS:
        files = sorted((OUT / f"scores_{m}").glob("chunk_*.npz")) if (OUT / f"scores_{m}").exists() else []
        if files:
            xs = re.findall(rf"^{m} rows \d+-\d+: \d+ pairs, ([0-9.]+) s per question", logt, re.M)
            cost[m] = {"model": MODELS[m], "K": k_of(m), "pairs_per_question": sum(int(np.load(f)["pairs"]) for f in files) / Q,
                       "s_per_question": float(xs[-1]) if xs else None,
                       "truncated_pairs": sum(int(np.load(f)["truncated"]) for f in files)}
    json.dump(cost, open(OUT / "costs.json", "w"), indent=1); print("costs", cost, flush=True)
    qtype = np.array([qby[k]["qtype"] for k in order]); qlabel = np.array([qby[k]["qlabel"] for k in order])
    atype = np.array([qby[k]["answer_type"] for k in order])
    groups = [("overall", "all", np.ones(Q, bool))] + [("qlabel", g, qlabel == g) for g in ("Single", "Multiple")] + \
             [("qtype", t, qtype == t) for t in sorted(set(qtype))] + [("answer_type", a, atype == a) for a in sorted(set(atype))]
    SU = pd.DataFrame([{"setting": s, "group_type": gt, "group": g, "n": int(m.sum()), "coverage15": cov[s][m].mean(),
                        "llmfree_hit1": hit[s][m].mean()} for s in settings for gt, g, m in groups])
    SU.to_csv(OUT / "summary.csv", index=False)
    prs = []
    for v in NEW:
        for b in COMPARE:
            for metric, vec in (("llmfree_hit1", hit), ("coverage15", cov)):
                for gt, g, m in groups:
                    if gt == "qtype" and metric == "coverage15":
                        continue
                    a_, b_ = vec[b][m], vec[v][m]
                    bs = paired_bootstrap(a_, b_, n_boot=10000, seed=0); mc = mcnemar(a_, b_)
                    prs.append({"setting": v, "baseline": b, "metric": metric, "group_type": gt, "group": g,
                                "n": int(m.sum()), "base": a_.mean(), "var": b_.mean(), "diff": bs["diff"],
                                "ci_low": bs["ci_low"], "ci_high": bs["ci_high"], "mcnemar_p": mc["p_value"],
                                "gains": mc["n01"], "losses": mc["n10"]})
        print(f"paired {v} done ({time.time() - t0:.0f}s)", flush=True)
    PR = pd.DataFrame(prs); PR.to_csv(OUT / "paired.csv", index=False)
    pd.DataFrame({"quid": order, "qtype": qtype, "qlabel": qlabel, "answer_type": atype,
                  **{f"hit1_{s}": hit[s] for s in settings}, **{f"cov15_{s}": cov[s] for s in settings}}
                 ).to_csv(OUT / "per_question.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(SU[SU.group_type.isin(["overall", "qlabel"])].round(4).to_string(index=False))
    if len(PR):
        print(PR[(PR.group == "all")].round(4).to_string(index=False))
    print(f"report done in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep", "speed", "score", "lists", "report"])
    ap.add_argument("model", nargs="?", choices=list(MODELS))
    a = ap.parse_args()
    {"prep": prep, "speed": speed, "score": score, "lists": lists, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
