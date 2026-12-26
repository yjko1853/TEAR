"""Relation cues of DR in the date supplement of group completion (tear/rerank/kgxc.py; results/prereg_gc_cues.md): the list
`kgxc_tear_window_date_dr`, LLM-free exact Hit@1, coverage@15 and paired tests against the registered TEAR+GC+DR list
`kgx0_tear_window_date_dr`. Saved lists are read, never written; the new list is written only when no file of that name exists.
Each run first checks that the DR list reproduces the saved `tear_window_date_dr` and that kgxc_list with the factor off reproduces
the saved `kgx0_tear_window_date_dr` (dev splits: kgx_list(..., ties=False) computed here), and stops otherwise. numpy only.

  .venv/bin/python -I scripts/69_gc_cues_eval.py <dataset> [--split test|devy]
  dataset: multitq_orig, multitq_bge, icews18, multitq_para; devy writes nothing to cache/
Outputs: results/gc_cues/<dataset>_<split>_{llmfree,pairs,branch}.csv
"""
import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from tear.data.candidates import CandidatePool  # noqa: E402
from tear.data.multitq import stage_query  # noqa: E402
from tear.evaluation.hits import llmfree_rows  # noqa: E402
from tear.rerank.dirrel import dirrel_masks, dirrel_scores  # noqa: E402
from tear.rerank.features import build_features  # noqa: E402
from tear.rerank.kgx import KGIndexX, kgx_list  # noqa: E402
from tear.rerank.kgxc import kgxc_list  # noqa: E402
from tear.text import normalize  # noqa: E402
from tear.utils.io import load_json  # noqa: E402

m56 = importlib.import_module("56_dirrel_eval")
TAG = m56.TAG; SPLITS = m56.SPLITS; sig = m56.sig
NEW = "kgxc_tear_window_date_dr"; OLD = "kgx0_tear_window_date_dr"; NOGC = "tear_window_date_dr"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--split", default="test", choices=["test", "devy"])
    args = ap.parse_args()
    ds, split = args.dataset, args.split
    qfile, suffix, sfile, afile, rdir_name, qefile = SPLITS[split]
    D = ROOT / "cache" / ds; rdir = D / rdir_name
    out = ROOT / "results" / "gc_cues"; out.mkdir(parents=True, exist_ok=True)
    name = f"{ds}_{split}"
    slots = load_json(D / sfile); anchors = load_json(D / afile)
    pool = CandidatePool(ds, 1000, questions_file=qfile, suffix=suffix)
    order = [str(x) for x in load_json(rdir / "question_order.json")["question_ids"]]
    assert [pool.key(q) for q in pool.qs] == order, "question order differs from the saved lists"
    F = build_features(pool, slots, None, "any", "exact", "v2", anchors, True, True)
    dirm, relm = dirrel_masks(pool, slots)
    dr = np.take_along_axis(pool.ids, np.argsort(-dirrel_scores(pool.sims, F, dirm, relm), axis=1, kind="stable")[:, :30],
                            axis=1).astype(np.int32)
    voc = load_json(D / "vocab.json"); ents = voc["entities"]; rels = voc.get("relations") or voc["predicates"]; tss = voc["timestamps"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    Fk = np.load(D / "facts.npz"); idx = KGIndexX(Fk["s_id"], Fk["r_id"], Fk["o_id"], Fk["t_days"], len(ents), len(rels))
    femb = np.load(D / "fact_emb.npy", mmap_mode="r"); qemb = np.load(D / qefile, mmap_mode="r")
    args_q = [(stage_query(q), slots.get(pool.key(q)), anchors.get(pool.key(q))) for q in pool.qs]

    def run(lam4):
        res = [kgxc_list(dr[i], i, t, s, a, idx, femb, qemb, e2i, r2i, Fk, rels, lam4=lam4, with_branch=True)
               for i, (t, s, a) in enumerate(args_q)]
        return np.stack([r[0] for r in res]).astype(np.int32), [r[1] for r in res]

    old, branch = run(1.0)
    new, branch_new = run(0.8)
    assert branch == branch_new, "the factor changed which branch fires"
    if split == "test":
        for nm, L in ((NOGC, dr), (OLD, old)):
            if not (np.load(rdir / f"{nm}_{TAG}_top30_ids.npy") == L).all():
                raise SystemExit(f"saved {nm} not reproduced")
        p = rdir / f"{NEW}_{TAG}_top30_ids.npy"
        if p.exists():
            if not (np.load(p) == new).all():
                raise SystemExit(f"{p} exists with other content; not overwritten")
        else:
            np.save(p, new)
    else:
        ref = np.stack([kgx_list(dr[i], i, t, s, a, idx, femb, qemb, e2i, r2i, Fk, ties=False)
                        for i, (t, s, a) in enumerate(args_q)]).astype(np.int32)
        if not (ref == old).all():
            raise SystemExit("kgxc_list with the factor off does not reproduce kgx_list(..., ties=False)")
    print(f"{NOGC} and {OLD} reproduced; {NEW}: top-1 changed for {(new[:, 0] != old[:, 0]).sum()} questions, top-15 for "
          f"{(new[:, :15] != old[:, :15]).any(1).sum()}", flush=True)

    qby = {pool.key(q): q for q in pool.qs}
    lists = {NOGC: dr, OLD: old, NEW: new}
    meta = pd.DataFrame([{"qtype": q["qtype"], "qlabel": q.get("qlabel"), "answer_type": q["answer_type"]} for q in pool.qs])
    meta["branch"] = branch
    # coverage@15: a normalised gold answer string inside an element of a top-15 fact (rule of paper/derived/dirrel_stats.py)
    En = [normalize(x) for x in ents]; Rn = [normalize(x) for x in rels]
    Tn = [normalize(x) for x in tss] if "t_id" in Fk.files else None
    golds = [[normalize(a) for a in q["answers"]] for q in pool.qs]

    def cov15(L):
        if Tn is None:
            return np.full(len(L), np.nan)
        out_ = np.zeros(len(L), bool)
        for i in range(len(L)):
            g = [x for x in golds[i] if x]
            for fid in L[i, :15]:
                els = (En[Fk["s_id"][fid]], Rn[Fk["r_id"][fid]], En[Fk["o_id"][fid]], Tn[Fk["t_id"][fid]])
                if any(x in e for x in g for e in els):
                    out_[i] = True
                    break
        return out_

    hits, rows = {}, []
    for nm, L in lists.items():
        r = llmfree_rows(L[:, 0], order, qby, slots, Fk, ents, tss, nm)
        df = pd.DataFrame(r, columns=["reranker", "qtype", "qlabel", "answer_type", "exact", "lenient"])
        hits[nm] = df.exact.values.astype(bool)
        cv = cov15(L)
        rec = {"list": nm, "n": len(df), "hit1": df.exact.mean(), "coverage15": np.nanmean(cv) if len(cv) else np.nan}
        for col in ("answer_type", "qtype", "qlabel", "branch"):
            for v, g in pd.DataFrame({"v": meta[col].values, "h": hits[nm], "c": cv}).groupby("v"):
                rec[f"{col}={v}"] = g.h.mean()
                if col == "qlabel":
                    rec[f"coverage15_{col}={v}"] = g.c.mean()
        rows.append(rec)
    res = pd.DataFrame(rows); res.to_csv(out / f"{name}_llmfree.csv", index=False)
    print(res.T.round(4).to_string(), flush=True)

    prs = []
    groups = [("all", np.ones(len(meta), bool)), ("time", (meta.answer_type == "time").values),
              ("entity", (meta.answer_type == "entity").values), ("e1", (meta.branch == "e1").values),
              ("e2", (meta.branch == "e2").values)]
    for qt in sorted(meta.qtype.unique()):
        groups.append((f"qtype={qt}", (meta.qtype == qt).values))
    for a, b in [(OLD, NEW), (NOGC, NEW), (NOGC, OLD)]:
        for grp, m in groups:
            if m.sum() == 0:
                continue
            d, lo, hi, p, b01, b10 = sig(hits[a][m], hits[b][m])
            prs.append({"base": a, "variant": b, "group": grp, "n": int(m.sum()), "base_hit1": hits[a][m].mean(),
                        "variant_hit1": hits[b][m].mean(), "diff": d, "ci_lo": lo, "ci_hi": hi, "mcnemar_p": p,
                        "gained": b01, "lost": b10})
    pr = pd.DataFrame(prs); pr.to_csv(out / f"{name}_pairs.csv", index=False)
    print(pr.round(4).to_string(index=False), flush=True)
    br = meta.assign(top1_changed=(new[:, 0] != old[:, 0]), hit_old=hits[OLD], hit_new=hits[NEW], hit_nogc=hits[NOGC])
    br.groupby(["branch", "qtype"]).agg(n=("qtype", "size"), changed=("top1_changed", "sum"), nogc=("hit_nogc", "mean"),
                                        old=("hit_old", "mean"), new=("hit_new", "mean")).reset_index().to_csv(
        out / f"{name}_branch.csv", index=False)


if __name__ == "__main__":
    main()
