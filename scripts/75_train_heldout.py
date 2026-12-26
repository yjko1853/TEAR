"""Held-out check on MultiTQ train questions (11th mock review, CRITICAL 2; registration results/prereg_review11_train_heldout.md).

TEAR was written partly from test errors (the ATC / TR rule text, the gaps that GC and DR close) and designed further on dev
questions (stated period, GC, DR, cues in GC). No TEAR rule, parameter or prompt was ever designed or tuned on the MultiTQ train
split. This script runs the frozen final system and its baselines once on a sample of train questions, drawn per
(qtype, answer_type) cell in proportion to the test composition (the rule of scripts/55_dirrel_devy_sample.py), and, with the
same code, on the test split, where every list must reproduce the saved array (the run stops otherwise).

  .venv/bin/python -I scripts/75_train_heldout.py sample              -> cache/multitq_orig/questions_train.json (new file)
  bash logs/run_train_heldout.sh                                      (search, NER, rule labels, anchors; suffix _train)
  .venv/bin/python -I scripts/75_train_heldout.py eval --split test   (check against the saved test lists; test values)
  .venv/bin/python -I scripts/75_train_heldout.py eval --split train  (lists -> cache/multitq_orig/rerank_train/, new files)
  .venv/bin/python -I scripts/75_train_heldout.py compare             -> results/train_heldout/{summary,pairs,gains}.csv

Lists (tag rule_v2_ground_exact_anydate, the paper's flags: rule-v2 labels, date parser v2, exact ATC, anchor grounding,
equal window; stated period for the _date lists; lambda1 = lambda2 = lambda3 = lambda4 = 0.8):
  none, tear_window, hardwindow_date, tear_window_date          tear.rerank.core.rerank on build_features(..., True, True)
  kgx0_tear_window_date (TEAR+GC)                               kgx_list(tear_window_date, ties=False)
  tear_window_date_dr                                           dirrel_scores (scripts/56)
  kgx0_tear_window_date_dr (DR in the pool only)                kgxc_list(tear_window_date_dr, lam4=1) = kgx_list(..., ties=False)
  kgxc_tear_window_date_dr (TEAR+GC+DR, final)                  kgxc_list(tear_window_date_dr, lam4=0.8) (scripts/69)
Metrics: LLM-free exact Hit@1 of the top-ranked fact (tear.evaluation.hits.llmfree_rows) and coverage@15 (a normalised gold
answer string in an element of a top-15 fact, the rule of scripts/69). numpy only (no torch, no faiss).
"""
import argparse
import collections
import importlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from tear.data.candidates import CandidatePool  # noqa: E402
from tear.data.multitq import stage_query  # noqa: E402
from tear.evaluation.hits import llmfree_rows  # noqa: E402
from tear.paths import EXTERNAL  # noqa: E402
from tear.rerank.core import rerank  # noqa: E402
from tear.rerank.dirrel import dirrel_masks, dirrel_scores  # noqa: E402
from tear.rerank.features import build_features  # noqa: E402
from tear.rerank.kgx import KGIndexX, kgx_list  # noqa: E402
from tear.rerank.kgxc import kgxc_list  # noqa: E402
from tear.text import normalize  # noqa: E402
from tear.utils.io import load_json  # noqa: E402

TAG = "rule_v2_ground_exact_anydate"
DS = "multitq_orig"
D = ROOT / "cache" / DS
OUT = ROOT / "results" / "train_heldout"
N = 20000
SEED = 20261226
SPLITS = {"test": ("questions.json", "", "slots_rule_v2.json", "anchors.json", "rerank", "q_emb.npy"),
          "train": ("questions_train.json", "_train", "slots_rule_v2_train.json", "anchors_train.json", "rerank_train",
                    "q_emb_train.npy")}
SETTINGS = ["none", "tear_window", "hardwindow_date", "tear_window_date", "kgx0_tear_window_date", "tear_window_date_dr",
            "kgx0_tear_window_date_dr", "kgxc_tear_window_date_dr"]
FINAL = "kgxc_tear_window_date_dr"
PAIRS = [("none", FINAL), ("tear_window_date", FINAL), ("kgx0_tear_window_date", FINAL), ("none", "tear_window"),
         ("tear_window_date", "kgx0_tear_window_date"), ("kgx0_tear_window_date_dr", FINAL)]


def sample():
    dst = D / "questions_train.json"
    assert not dst.exists(), f"{dst} exists"
    train = json.load(open(EXTERNAL / "MultiTQ_hf" / "train.json"))
    test = json.load(open(D / "questions.json"))
    share = collections.Counter((q["qtype"], q["answer_type"]) for q in test)
    tot = sum(share.values())
    out = []; rng = random.Random(SEED)
    for (qt, at), c in sorted(share.items()):
        n = round(N * c / tot)
        pool = sorted((q for q in train if q["qtype"] == qt and q["answer_type"] == at), key=lambda q: q["quid"])
        for q in rng.sample(pool, min(n, len(pool))):
            out.append({"quid": q["quid"], "question": q["question"], "rewrite": q["question"], "answers": q["answers"],
                        "answer_type": q["answer_type"], "qtype": q["qtype"], "qlabel": q["qlabel"],
                        "time_level": q["time_level"]})
    test_text = {q["question"] for q in test}
    test_quid = {q["quid"] for q in test}
    assert not ({q["quid"] for q in out} & test_quid), "a train quid is also a test quid"
    json.dump(out, open(dst, "w"), ensure_ascii=False)
    OUT.mkdir(parents=True, exist_ok=True)
    info = {"n": len(out), "seed": SEED, "train_size": len(train), "same_text_as_a_test_question":
            sum(q["question"] in test_text for q in out),
            "cells": {f"{k[0]}/{k[1]}": v for k, v in sorted(collections.Counter((q["qtype"], q["answer_type"]) for q in out).items())}}
    json.dump(info, open(OUT / "sample_info.json", "w"), indent=1)
    print(len(out), "->", dst, info, flush=True)


def evaluate(split):
    m56 = importlib.import_module("56_dirrel_eval")
    qfile, suffix, sfile, afile, rdir_name, qefile = SPLITS[split]
    rdir = D / rdir_name
    slots = load_json(D / sfile); anchors = load_json(D / afile)
    pool = CandidatePool(DS, 1000, questions_file=qfile, suffix=suffix)
    order = [pool.key(q) for q in pool.qs]
    if split == "test":
        saved = [str(x) for x in load_json(rdir / "question_order.json")["question_ids"]]
        assert order == saved, "question order differs from the saved lists"
    F = build_features(pool, slots, None, "any", "exact", "v2", anchors, True, True)
    lists = {"none": pool.ids[:, :30].astype(np.int32)}
    for nm in ("tear_window", "hardwindow_date", "tear_window_date"):
        lists[nm] = np.take_along_axis(pool.ids, rerank(nm, pool.sims, F)[:, :30], axis=1).astype(np.int32)
    dirm, relm = dirrel_masks(pool, slots)
    lists["tear_window_date_dr"] = np.take_along_axis(
        pool.ids, np.argsort(-dirrel_scores(pool.sims, F, dirm, relm), axis=1, kind="stable")[:, :30], axis=1).astype(np.int32)
    voc = load_json(D / "vocab.json"); ents = voc["entities"]; rels = voc.get("relations") or voc["predicates"]
    tss = voc["timestamps"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    Fk = np.load(D / "facts.npz"); Fk = {k: Fk[k] for k in Fk.files}   # in memory: each NpzFile access decompresses (1.8 ms)
    idx = KGIndexX(Fk["s_id"], Fk["r_id"], Fk["o_id"], Fk["t_days"], len(ents), len(rels))
    femb = np.load(D / "fact_emb.npy", mmap_mode="r"); qemb = np.load(D / qefile, mmap_mode="r")
    assert qemb.shape[0] == len(pool.qs)
    args_q = [(stage_query(q), slots.get(pool.key(q)), anchors.get(pool.key(q))) for q in pool.qs]
    print(f"{split}: {len(order)} questions; base lists done", flush=True)
    lists["kgx0_tear_window_date"] = np.stack([
        kgx_list(lists["tear_window_date"][i], i, t, s, a, idx, femb, qemb, e2i, r2i, Fk, ties=False)
        for i, (t, s, a) in enumerate(args_q)]).astype(np.int32)
    ref = np.stack([kgx_list(lists["tear_window_date_dr"][i], i, t, s, a, idx, femb, qemb, e2i, r2i, Fk, ties=False)
                    for i, (t, s, a) in enumerate(args_q)]).astype(np.int32)

    def run(lam4):
        res = [kgxc_list(lists["tear_window_date_dr"][i], i, t, s, a, idx, femb, qemb, e2i, r2i, Fk, rels, lam4=lam4,
                         with_branch=True) for i, (t, s, a) in enumerate(args_q)]
        return np.stack([r[0] for r in res]).astype(np.int32), [r[1] for r in res]

    old, branch = run(1.0)
    new, branch_new = run(0.8)
    assert branch == branch_new, "the factor changed which branch fires"
    if not (ref == old).all():
        raise SystemExit("kgxc_list with the factor off does not reproduce kgx_list(..., ties=False)")
    lists["kgx0_tear_window_date_dr"] = old; lists[FINAL] = new
    if split == "test":
        for nm in SETTINGS:
            p = rdir / f"{nm}_{TAG}_top30_ids.npy"
            if not (np.load(p) == lists[nm]).all():
                raise SystemExit(f"saved test list {nm} not reproduced")
        print("every saved test list reproduced", flush=True)
    else:
        rdir.mkdir(exist_ok=True)
        json.dump({"question_ids": order}, open(rdir / "question_order.json", "w"))
        for nm in SETTINGS:
            p = rdir / f"{nm}_{TAG}_top30_ids.npy"
            if p.exists() and not (np.load(p) == lists[nm]).all():
                raise SystemExit(f"{p} exists with other content; not overwritten")
            np.save(p, lists[nm])

    qby = {pool.key(q): q for q in pool.qs}
    En = [normalize(x) for x in ents]; Rn = [normalize(x) for x in rels]; Tn = [normalize(x) for x in tss]
    golds = [[x for x in (normalize(a) for a in q["answers"]) if x] for q in pool.qs]

    def cov15(L):
        out_ = np.zeros(len(L), bool)
        for i in range(len(L)):
            for fid in L[i, :15]:
                els = (En[Fk["s_id"][fid]], Rn[Fk["r_id"][fid]], En[Fk["o_id"][fid]], Tn[Fk["t_id"][fid]])
                if any(x in e for x in golds[i] for e in els):
                    out_[i] = True
                    break
        return out_

    pq = pd.DataFrame({"quid": order, "qtype": [q["qtype"] for q in pool.qs], "qlabel": [q["qlabel"] for q in pool.qs],
                       "answer_type": [q["answer_type"] for q in pool.qs], "gc_branch": branch})
    for nm in SETTINGS:
        r = llmfree_rows(lists[nm][:, 0], order, qby, slots, Fk, ents, tss, nm)
        pq[f"hit_{nm}"] = np.array([x[4] for x in r], bool)
        pq[f"cov15_{nm}"] = cov15(lists[nm])
    OUT.mkdir(parents=True, exist_ok=True)
    pq.to_csv(OUT / f"{split}_per_question.csv", index=False)

    rows = []
    for nm in SETTINGS:
        h = pq[f"hit_{nm}"].values; c = pq[f"cov15_{nm}"].values
        rec = {"split": split, "setting": nm, "n": len(pq), "hit1": h.mean(), "coverage15": c.mean()}
        for col in ("qlabel", "answer_type", "qtype"):
            for v, g in pq.groupby(col):
                rec[f"{col}={v}"] = g[f"hit_{nm}"].mean()
        rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT / f"{split}_llmfree.csv", index=False)
    prs = []
    groups = [("all", np.ones(len(pq), bool))] + [(f"{c}={v}", (pq[c] == v).values) for c in ("qlabel", "answer_type")
                                                  for v in sorted(pq[c].unique())]
    for a, b in PAIRS:
        for grp, m in groups:
            d, lo, hi, p, b01, b10 = m56.sig(pq[f"hit_{a}"].values[m], pq[f"hit_{b}"].values[m])
            prs.append({"split": split, "base": a, "variant": b, "group": grp, "n": int(m.sum()),
                        "base_hit1": pq[f"hit_{a}"].values[m].mean(), "variant_hit1": pq[f"hit_{b}"].values[m].mean(),
                        "diff": d, "ci_lo": lo, "ci_hi": hi, "mcnemar_p": p, "gained": b01, "lost": b10})
    pd.DataFrame(prs).to_csv(OUT / f"{split}_pairs.csv", index=False)
    print(pd.DataFrame(rows)[["setting", "hit1", "coverage15", "qlabel=Single", "qlabel=Multiple"]].round(4).to_string(index=False),
          flush=True)


def _boot_mean(x, rng, B=10000):
    x = np.asarray(x, float)
    return np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)])


def compare():
    tr = pd.read_csv(OUT / "train_per_question.csv"); te = pd.read_csv(OUT / "test_per_question.csv")
    groups = [("all", None)] + [(f"{c}={v}", (c, v)) for c in ("qlabel", "answer_type", "qtype") for v in sorted(te[c].unique())]
    rows = []
    for nm in SETTINGS:
        for metric in ("hit", "cov15"):
            for grp, sel in groups:
                a = tr if sel is None else tr[tr[sel[0]] == sel[1]]
                b = te if sel is None else te[te[sel[0]] == sel[1]]
                rng = np.random.default_rng(0)
                ba = _boot_mean(a[f"{metric}_{nm}"], rng); bb = _boot_mean(b[f"{metric}_{nm}"], rng)
                va, vb = a[f"{metric}_{nm}"].mean(), b[f"{metric}_{nm}"].mean()
                rows.append({"setting": nm, "metric": "hit1" if metric == "hit" else "coverage15", "group": grp,
                             "n_train": len(a), "train": va, "train_lo": np.percentile(ba, 2.5), "train_hi": np.percentile(ba, 97.5),
                             "n_test": len(b), "test": vb, "train_minus_test": va - vb,
                             "diff_lo": np.percentile(ba - bb, 2.5), "diff_hi": np.percentile(ba - bb, 97.5)})
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    gains = []
    for a_, b_ in PAIRS:
        for grp, sel in groups[:3]:
            a = tr if sel is None else tr[tr[sel[0]] == sel[1]]
            b = te if sel is None else te[te[sel[0]] == sel[1]]
            da = a[f"hit_{b_}"].astype(float) - a[f"hit_{a_}"].astype(float)
            db = b[f"hit_{b_}"].astype(float) - b[f"hit_{a_}"].astype(float)
            rng = np.random.default_rng(0)
            ba = _boot_mean(da, rng); bb = _boot_mean(db, rng)
            gains.append({"base": a_, "variant": b_, "group": grp, "gain_train": da.mean(), "gain_train_lo": np.percentile(ba, 2.5),
                          "gain_train_hi": np.percentile(ba, 97.5), "gain_test": db.mean(), "train_minus_test": da.mean() - db.mean(),
                          "diff_lo": np.percentile(ba - bb, 2.5), "diff_hi": np.percentile(ba - bb, 97.5)})
    pd.DataFrame(gains).to_csv(OUT / "gains.csv", index=False)
    pd.concat([pd.read_csv(OUT / "train_pairs.csv"), pd.read_csv(OUT / "test_pairs.csv")]).to_csv(OUT / "pairs.csv", index=False)
    s = pd.DataFrame(rows)
    print(s[(s.metric == "hit1") & s.group.isin(["all", "qlabel=Single", "qlabel=Multiple"])].round(4).to_string(index=False))
    print(pd.DataFrame(gains).round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample")
    e = sub.add_parser("eval"); e.add_argument("--split", required=True, choices=list(SPLITS))
    sub.add_parser("compare")
    a = ap.parse_args()
    if a.cmd == "sample":
        sample()
    elif a.cmd == "eval":
        evaluate(a.split)
    else:
        compare()


if __name__ == "__main__":
    main()
