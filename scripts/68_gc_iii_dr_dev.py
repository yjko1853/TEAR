"""Follow-up of review 9 (design on MultiTQ dev only; 2026-12-25): the relation cues of DR inside the date supplement of group
completion (kgx_list branches e1 / e2, tear/rerank/kgx.py).

Known before the design (post hoc test analysis, scripts/65b_review9_gc_case_detail.py, aggregate only): on the test split the
e2 branch (explicit before / after date, no grounded anchor, no cue, entity answer) fires for 6,289 questions, where the final
list answers 0.837 against 0.876 for the same list without group completion. The supplement head is ordered by question-fact
similarity alone, so the relation-cue penalty of DR (x 0.8 on a relation that does not fit the question's event words) is lost
for the facts the head places first. No test question is read here.

Variants of the supplement head (everything else as in kgx_list(..., ties=False) on `tear_window_date_dr`):
  base   kgx0_tear_window_date_dr (the saved final setting)
  r2     e2 head ordered by similarity x 0.8 for a relation that fails the question's cues (relation_mask, tear/rerank/dirrel.py)
  r12    the same in e1 (stated period) and e2

  .venv/bin/python -I scripts/68_gc_iii_dr_dev.py [--split devx|devy]
Writes results/gc_iii_dr/multitq_orig_<split>_{llmfree,pairs,cases}.csv; nothing in cache/.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from tear.data.candidates import CandidatePool  # noqa: E402
from tear.data.multitq import stage_query  # noqa: E402
from tear.evaluation.hits import llmfree_rows  # noqa: E402
from tear.rerank.dirrel import dirrel_masks, dirrel_scores, relation_mask  # noqa: E402
from tear.rerank.features import build_features  # noqa: E402
from tear.rerank.kgexec import apply_lookup, lookup, lookup_window, question_cue, resolve_inputs, resolve_period_anchor, \
    resolve_stated_period  # noqa: E402
from tear.rerank.kgx import KGIndexX, kgx_list  # noqa: E402
from tear.temporal import explicit_period, period_bounds, target_days  # noqa: E402
from tear.utils.io import load_json  # noqa: E402

import importlib
m56 = importlib.import_module("56_dirrel_eval")
TAG = m56.TAG; SPLITS = m56.SPLITS; sig = m56.sig


def supp_head(idx, femb, qvec, slot, topic, lo, hi, q_text, rels, lam4, k=15):
    """period_supplement_head with the relation-cue factor (lam4 = 1 gives the original head exactly)."""
    cand = idx.facts_with(slot, topic, lo, hi)
    if len(cand) == 0:
        return cand
    sc = np.asarray(femb[cand] @ np.asarray(qvec), np.float64)
    if lam4 != 1.0:
        sc = sc * np.where(relation_mask(q_text, idx.r[cand], rels), lam4, 1.0)
    return cand[np.lexsort((cand, -sc))][:k]


def gc_variant(base_row, i, q_text, slot_rec, anchor_rec, idx, femb, qemb, e2i, r2i, F, rels, lam_e1, lam_e2, k=30):
    """kgx_list(..., ties=False) with the relation-cue factor in the supplement heads; returns (list, branch)."""
    sims = lambda f: (femb[np.asarray(f)] @ np.asarray(qemb[i])) if len(f) else np.zeros(0)
    cue = question_cue(q_text)
    inp = resolve_inputs(slot_rec, anchor_rec, e2i, r2i)
    if inp is not None:
        sl, topic, rel, anc, day, op = inp
        h = lookup(idx, sl, topic, rel, anc, day, op, cue, sims=sims, tie_break="similarity", no_cue_order="nearest", exclude_anchor=True)
        if len(h):
            return apply_lookup(base_row, h, k=k), "anchor"
    pa = resolve_period_anchor(slot_rec, anchor_rec, e2i, r2i)
    if pa is not None:
        sl, topic, rel, anc, lo, hi = pa
        h = lookup_window(idx, sl, topic, rel, lo, hi, cue, anchor=anc, sims=sims)
        if len(h):
            return apply_lookup(base_row, h, k=k), "anchor_period"
    st = resolve_stated_period(slot_rec, anchor_rec, q_text, e2i)
    if st is not None:
        sl, topic, lo, hi, cue_ = st
        h = lookup_window(idx, sl, topic, int(F["r_id"][base_row[0]]), lo, hi, cue_, sims=sims)
        if len(h):
            return apply_lookup(base_row, h, k=k), "stated_period"
    a = anchor_rec or {}
    if a.get("type") not in ("after", "before", "day", "month", "year"):
        slot = (slot_rec or {}).get("answer_slot"); topic = (slot_rec or {}).get("topic_entity")
        if slot in ("subject", "object") and topic in e2i:
            sp = explicit_period(q_text)
            if cue is None and sp is not None:
                lo, hi = period_bounds(sp[1], sp[0])
                h = supp_head(idx, femb, qemb[i], slot, e2i[topic], lo, hi, q_text, rels, lam_e1)
                if len(h):
                    return apply_lookup(base_row, h, k=k), "e1"
            td = target_days(q_text, "any", "v2")
            if cue is None and sp is None and td:
                lo = max([d + 1 for t, d in td if t == "after"], default=-10**9)
                hi = min([d - 1 for t, d in td if t == "before"], default=10**9)
                h = supp_head(idx, femb, qemb[i], slot, e2i[topic], lo, hi, q_text, rels, lam_e2)
                if len(h):
                    return apply_lookup(base_row, h, k=k), "e2"
            if cue is not None and sp is None:
                h = lookup_window(idx, slot, e2i[topic], int(F["r_id"][base_row[0]]), -10**9, 10**9, cue, sims=sims)
                if len(h):
                    return apply_lookup(base_row, h, k=k), "f1"
    return np.asarray(base_row[:k], np.int32), "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="devx", choices=["devx", "devy"])
    args = ap.parse_args()
    ds, split = "multitq_orig", args.split
    qfile, suffix, sfile, afile, rdir_name, qefile = SPLITS[split]
    D = ROOT / "cache" / ds; rdir = D / rdir_name
    out = ROOT / "results" / "gc_iii_dr"; out.mkdir(parents=True, exist_ok=True)
    slots = load_json(D / sfile); anchors = load_json(D / afile)
    pool = CandidatePool(ds, 1000, questions_file=qfile, suffix=suffix)
    order = [str(x) for x in load_json(rdir / "question_order.json")["question_ids"]]
    assert [pool.key(q) for q in pool.qs] == order
    F = build_features(pool, slots, None, "any", "exact", "v2", anchors, True, True)
    dirm, relm = dirrel_masks(pool, slots)
    dr = np.take_along_axis(pool.ids, np.argsort(-dirrel_scores(pool.sims, F, dirm, relm), axis=1, kind="stable")[:, :30],
                            axis=1).astype(np.int32)
    voc = load_json(D / "vocab.json"); ents = voc["entities"]; rels = voc.get("relations") or voc["predicates"]; tss = voc["timestamps"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    Fk = np.load(D / "facts.npz"); idx = KGIndexX(Fk["s_id"], Fk["r_id"], Fk["o_id"], Fk["t_days"], len(ents), len(rels))
    femb = np.load(D / "fact_emb.npy", mmap_mode="r"); qemb = np.load(D / qefile, mmap_mode="r")
    qby = {pool.key(q): q for q in pool.qs}

    def run(l1, l2):
        res = [gc_variant(dr[i], i, stage_query(q), slots.get(pool.key(q)), anchors.get(pool.key(q)), idx, femb, qemb, e2i, r2i,
                          Fk, rels, l1, l2) for i, q in enumerate(pool.qs)]
        return np.stack([r[0] for r in res]).astype(np.int32), [r[1] for r in res]

    lists, cases = {}, None
    lists["base"], cases = run(1.0, 1.0)
    ref = np.stack([kgx_list(dr[i], i, stage_query(q), slots.get(pool.key(q)), anchors.get(pool.key(q)), idx, femb, qemb, e2i, r2i,
                             Fk, ties=False) for i, q in enumerate(pool.qs)]).astype(np.int32)
    assert (ref == lists["base"]).all(), "variant code does not reproduce kgx0_tear_window_date_dr"
    print("kgx0_tear_window_date_dr reproduced", flush=True)
    for lam in (0.8, 0.5):
        tag = "" if lam == 0.8 else f"_{lam}"
        lists[f"r2{tag}"], _ = run(1.0, lam)
        lists[f"r12{tag}"], _ = run(lam, lam)
    lists["nogc"] = dr

    hits = {}
    for nm, L in lists.items():
        r = llmfree_rows(L[:, 0], order, qby, slots, Fk, ents, tss, nm)
        hits[nm] = pd.DataFrame(r, columns=["reranker", "qtype", "qlabel", "answer_type", "exact", "lenient"]).exact.values.astype(bool)
    meta = pd.DataFrame([{"quid": pool.key(q), "qtype": q["qtype"], "answer_type": q["answer_type"]} for q in pool.qs])
    meta["case"] = cases
    rows = []
    for nm in lists:
        rec = {"list": nm, "n": len(meta), "hit1": hits[nm].mean()}
        for c in ("e1", "e2"):
            m = (meta.case == c).values
            rec[f"case={c}_n"] = int(m.sum()); rec[f"case={c}"] = hits[nm][m].mean()
        for at in ("entity", "time"):
            rec[f"answer_type={at}"] = hits[nm][(meta.answer_type == at).values].mean()
        rows.append(rec)
    res = pd.DataFrame(rows); res.to_csv(out / f"{ds}_{split}_llmfree.csv", index=False)
    print(res.round(4).to_string(index=False), flush=True)
    prs = []
    for v in [k for k in lists if k not in ("base",)]:
        for grp, m in [("all", np.ones(len(meta), bool)), ("e1", (meta.case == "e1").values), ("e2", (meta.case == "e2").values)]:
            d, lo, hi, p, b01, b10 = sig(hits["base"][m], hits[v][m])
            prs.append({"base": "base", "variant": v, "group": grp, "n": int(m.sum()), "diff": d, "ci_lo": lo, "ci_hi": hi,
                        "mcnemar_p": p, "gained": b01, "lost": b10})
    pr = pd.DataFrame(prs); pr.to_csv(out / f"{ds}_{split}_pairs.csv", index=False)
    print(pr.round(4).to_string(index=False), flush=True)
    for nm in lists:
        meta[f"hit_{nm}"] = hits[nm]
    meta["rel_cue_top1_base"] = [bool(relation_mask(stage_query(q), [Fk["r_id"][lists["base"][i, 0]]], rels)[0])
                                 for i, q in enumerate(pool.qs)]
    meta.to_csv(out / f"{ds}_{split}_cases.csv", index=False)


if __name__ == "__main__":
    main()
