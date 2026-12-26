"""Review 9 (post hoc, not registered; 2026-12-25): analyses of the final setting on the MultiTQ test split, numpy only.

1. Leave-one-out from TEAR+GC+DR (`kgx0_tear_window_date_dr`): the same pipeline with one component removed
   (ATC: lambda1 = 1; TR: lambda2 = 1; window: no window step; AG: no grounded anchors in features or group completion;
   stated period: window and TR without the stated period (group completion unchanged); GC: no group completion;
   DR: lambda3 = lambda4 = 1).
2. Scope of group completion: which branch of kgx_list fires per question (grounded anchor lookup, period anchor, stated
   period, period supplement e1 / e2, first/last over the whole history f1, none), with LLM-free Hit@1 where it fires and
   where it does not.
3. MRR@30 and coverage@1 (any slot; the upper bound of a slot reader on the top-ranked fact) of the saved lists.
4. The two baselines described in Section 4.2 but not in Table 4 (Distance penalty, sym.; Chronological sort): coverage@15,
   LLM-free Hit@1 by group and top-15 slot occupancy, from the saved lists.

  .venv/bin/python -I scripts/65_review9_loo_scope.py
Outputs: results/review9/{loo,gc_scope,mrr,baselines}.csv. Saved lists are read, never written.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.data.candidates import CandidatePool  # noqa: E402
from tear.data.multitq import stage_query  # noqa: E402
from tear.evaluation.coverage import AnswerMasks  # noqa: E402
from tear.evaluation.hits import llmfree_rows  # noqa: E402
from tear.rerank.dirrel import dirrel_masks  # noqa: E402
from tear.rerank.features import build_features  # noqa: E402
from tear.rerank.kgexec import apply_lookup, lookup, lookup_window, question_cue, resolve_inputs, resolve_period_anchor, \
    resolve_stated_period  # noqa: E402
from tear.rerank.kgx import KGIndexX, kgx_list, period_supplement_head  # noqa: E402
from tear.temporal import explicit_period, period_bounds, target_days  # noqa: E402
from tear.utils.io import load_json  # noqa: E402

TAG = "rule_v2_ground_exact_anydate"
DS = "multitq_orig"


def sig(a, b):
    a = np.asarray(a, bool); b = np.asarray(b, bool); rng = np.random.default_rng(0)
    b01 = int((~a & b).sum()); b10 = int((a & ~b).sum())
    p = math.erfc(math.sqrt(((abs(b01 - b10) - 1) ** 2 / max(1, b01 + b10)) / 2)) if b01 + b10 else 1.0
    d = b.astype(float) - a.astype(float)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, b01, b10


def gc_case(base_row, i, q_text, slot_rec, anchor_rec, idx, femb, qemb, e2i, r2i, F, k=30):
    """kgx_list(..., ties=False) with the branch that fired; must reproduce kgx_list exactly (checked below)."""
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
                h = period_supplement_head(idx, femb, qemb[i], slot, e2i[topic], lo, hi)
                if len(h):
                    return apply_lookup(base_row, h, k=k), "stated_period_supplement"
            td = target_days(q_text, "any", "v2")
            if cue is None and sp is None and td:
                lo = max([d + 1 for t, d in td if t == "after"], default=-10**9)
                hi = min([d - 1 for t, d in td if t == "before"], default=10**9)
                h = period_supplement_head(idx, femb, qemb[i], slot, e2i[topic], lo, hi)
                if len(h):
                    return apply_lookup(base_row, h, k=k), "stated_date_supplement"
            if cue is not None and sp is None:
                h = lookup_window(idx, slot, e2i[topic], int(F["r_id"][base_row[0]]), -10**9, 10**9, cue, sims=sims)
                if len(h):
                    return apply_lookup(base_row, h, k=k), "first_last_history"
    return np.asarray(base_row[:k], np.int32), "none"


def scores(sims, F, dirm, relm, lam1=0.8, lam2=0.8, lam3=0.8, lam4=0.8, window=True, date=True):
    sc = sims * np.where(F["atc"], lam1, 1.0).astype(np.float32)
    sc = sc * np.where(F["tr_date" if date else "tr"], lam2, 1.0).astype(np.float32)
    sc = sc * np.where(dirm, lam3, 1.0).astype(np.float32)
    sc = sc * np.where(relm, lam4, 1.0).astype(np.float32)
    if window:
        sc[~F["window_date" if date else "window"]] -= 10.0
    return sc


def main():
    D = ROOT / "cache" / DS; rdir = D / "rerank"
    out = ROOT / "results" / "review9"; out.mkdir(parents=True, exist_ok=True)
    slots = load_json(D / "slots_rule_v2.json"); anchors = load_json(D / "anchors.json")
    pool = CandidatePool(DS, 1000, questions_file="questions.json", suffix="")
    order = [str(x) for x in load_json(rdir / "question_order.json")["question_ids"]]
    assert [pool.key(q) for q in pool.qs] == order
    qby = {pool.key(q): q for q in pool.qs}
    voc = load_json(D / "vocab.json"); ents = voc["entities"]; rels = voc.get("relations") or voc["predicates"]; tss = voc["timestamps"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    Fk = np.load(D / "facts.npz"); idx = KGIndexX(Fk["s_id"], Fk["r_id"], Fk["o_id"], Fk["t_days"], len(ents), len(rels))
    femb = np.load(D / "fact_emb.npy", mmap_mode="r"); qemb = np.load(D / "q_emb.npy", mmap_mode="r")
    meta = pd.DataFrame([{"qtype": q["qtype"], "qlabel": q.get("qlabel"), "answer_type": q["answer_type"]} for q in pool.qs])

    F = build_features(pool, slots, None, "any", "exact", "v2", anchors, True, True)
    Fna = build_features(pool, slots, None, "any", "exact", "v2", None, True, True)
    dirm, relm = dirrel_masks(pool, slots)
    saved = {nm: np.load(rdir / f"{nm}_{TAG}_top30_ids.npy") for nm in
             ("kgx0_tear_window_date_dr", "kgx0_tear_window_date", "tear_window_date_dr", "tear_window_date")}

    def top30(sc):
        return np.take_along_axis(pool.ids, np.argsort(-sc, axis=1, kind="stable")[:, :30], axis=1).astype(np.int32)

    def gc(lst, anc=True, cases=False):
        res = [gc_case(lst[i], i, stage_query(q), slots.get(pool.key(q)), anchors.get(pool.key(q)) if anc else None, idx, femb,
                       qemb, e2i, r2i, Fk) for i, q in enumerate(pool.qs)]
        L = np.stack([r[0] for r in res]).astype(np.int32)
        return (L, [r[1] for r in res]) if cases else L

    full_pre = top30(scores(pool.sims, F, dirm, relm))
    assert (full_pre == saved["tear_window_date_dr"]).all(), "DR list not reproduced"
    full, case = gc(full_pre, cases=True)
    assert (full == saved["kgx0_tear_window_date_dr"]).all(), "TEAR+GC+DR not reproduced"
    # spot check against the library function
    for i in range(0, len(order), 997):
        q = pool.qs[i]
        ref = kgx_list(full_pre[i], i, stage_query(q), slots.get(pool.key(q)), anchors.get(pool.key(q)), idx, femb, qemb, e2i, r2i,
                       Fk, ties=False)
        assert (ref == full[i]).all()
    print("TEAR+GC+DR reproduced", flush=True)

    variants = {"full": full,
                "minus_ATC": gc(top30(scores(pool.sims, F, dirm, relm, lam1=1.0))),
                "minus_TR": gc(top30(scores(pool.sims, F, dirm, relm, lam2=1.0))),
                "minus_window": gc(top30(scores(pool.sims, F, dirm, relm, window=False))),
                "minus_AG": gc(top30(scores(pool.sims, Fna, dirm, relm)), anc=False),
                "minus_stated_period": gc(top30(scores(pool.sims, F, dirm, relm, date=False))),
                "minus_GC": saved["tear_window_date_dr"],
                "minus_DR": saved["kgx0_tear_window_date"],
                "minus_ATC_TR": gc(top30(scores(pool.sims, F, dirm, relm, lam1=1.0, lam2=1.0)))}
    assert (variants["minus_DR"] == gc(saved["tear_window_date"])).all()
    hits = {}
    for nm, L in variants.items():
        r = llmfree_rows(L[:, 0], order, qby, slots, Fk, ents, tss, nm)
        hits[nm] = pd.DataFrame(r, columns=["reranker", "qtype", "qlabel", "answer_type", "exact", "lenient"]).exact.values.astype(bool)
    rows = []
    groups = {"all": np.ones(len(meta), bool), "entity": (meta.answer_type == "entity").values,
              "time": (meta.answer_type == "time").values, "Multiple": (meta.qlabel == "Multiple").values}
    for nm in variants:
        for g, m in groups.items():
            d, lo, hi, p, b01, b10 = sig(hits["full"][m], hits[nm][m])
            rows.append({"variant": nm, "group": g, "n": int(m.sum()), "hit1": hits[nm][m].mean(), "diff_vs_full": d,
                         "ci_lo": lo, "ci_hi": hi, "mcnemar_p": p, "gained": b01, "lost": b10})
    loo = pd.DataFrame(rows); loo.to_csv(out / "loo.csv", index=False)
    print(loo.query("group == 'all'").round(4).to_string(index=False), flush=True)

    cs = pd.Series(case)
    rows = []
    for g, m in [("all", np.ones(len(meta), bool))] + [(f"qtype={t}", (meta.qtype == t).values) for t in sorted(meta.qtype.unique())] \
            + [(f"answer_type={t}", (meta.answer_type == t).values) for t in ("entity", "time")]:
        fired = (cs != "none").values & m
        rows.append({"group": g, "n": int(m.sum()), "gc_fires": fired.sum() / max(1, m.sum()),
                     "hit1_fires": hits["full"][fired].mean() if fired.any() else np.nan,
                     "hit1_not": hits["full"][m & ~fired].mean() if (m & ~fired).any() else np.nan,
                     "hit1_fires_without_gc": hits["minus_GC"][fired].mean() if fired.any() else np.nan,
                     "hit1_not_without_gc": hits["minus_GC"][m & ~fired].mean() if (m & ~fired).any() else np.nan})
    for c in sorted(cs.unique()):
        m = (cs == c).values
        rows.append({"group": f"case={c}", "n": int(m.sum()), "gc_fires": m.mean(), "hit1_fires": hits["full"][m].mean(),
                     "hit1_fires_without_gc": hits["minus_GC"][m].mean()})
    sc_df = pd.DataFrame(rows); sc_df.to_csv(out / "gc_scope.csv", index=False)
    print(sc_df.round(4).to_string(index=False), flush=True)

    sm = AnswerMasks(ents, rels, tss); sizes = (len(ents), len(rels), len(tss))
    lists = {nm: np.load(rdir / f"{nm}_{TAG}_top30_ids.npy") for nm in
             ("none", "timer4", "timer4_sym", "chrono", "hardwindow", "atc", "tr", "tear", "tear_window", "hardwindow_date",
              "tear_window_date", "kgx0_hardwindow_date", "kgx0_tear_window_date", "kgx0_tear_window_date_dr")}
    first = {s: np.full(len(order), 99, np.int32) for s in lists}
    for i, k in enumerate(order):
        q = qby[k]
        em, rm, tm = sm.union(q["answers"] if "answers" in q else [q["answer"]], sizes)
        for s, L in lists.items():
            c = L[i]
            h = em[Fk["s_id"][c]] | em[Fk["o_id"][c]] | rm[Fk["r_id"][c]] | tm[Fk["t_id"][c]]
            first[s][i] = int(np.argmax(h)) if h.any() else 99
    rows = []
    for s in lists:
        f = first[s]
        r = llmfree_rows(lists[s][:, 0], order, qby, slots, Fk, ents, tss, s)
        ex = pd.DataFrame(r, columns=["reranker", "qtype", "qlabel", "answer_type", "exact", "lenient"]).exact.values.astype(bool)
        rows.append({"list": s, "mrr30": float(np.where(f < 30, 1.0 / (f + 1), 0.0).mean()),
                     "mrr15": float(np.where(f < 15, 1.0 / (f + 1), 0.0).mean()), "coverage1_anyslot": float((f < 1).mean()),
                     "coverage15": float((f < 15).mean()), "llmfree_hit1": ex.mean(),
                     "slot_reading_loss": float((f < 1).mean() - ex.mean())})
    mrr = pd.DataFrame(rows); mrr.to_csv(out / "mrr.csv", index=False)
    print(mrr.round(4).to_string(index=False), flush=True)

    # Table 4 columns for the two missing baselines (and None / Distance penalty as a check)
    pos_rows = []
    order_ids = np.argsort(pool.ids, axis=1)
    sorted_ids = np.take_along_axis(pool.ids, order_ids, axis=1)
    avail = np.array([bool((slots.get(pool.key(q)) or {}).get("answer_slot")) and bool((slots.get(pool.key(q)) or {}).get("topic_entity"))
                      for q in pool.qs])
    for s in ("none", "timer4", "timer4_sym", "chrono"):
        L = lists[s][:, :15]
        pos = np.empty_like(L)
        for i in range(len(L)):
            j = np.searchsorted(sorted_ids[i], L[i]); pos[i] = order_ids[i][j]
            assert (pool.ids[i][pos[i]] == L[i]).all()
        occ = np.take_along_axis(F["atc"], pos, axis=1).mean(1)
        r = llmfree_rows(lists[s][:, 0], order, qby, slots, Fk, ents, tss, s)
        df = pd.DataFrame(r, columns=["reranker", "qtype", "qlabel", "answer_type", "exact", "lenient"])
        ex = df.exact.values.astype(bool)
        f = first[s]
        mult = (meta.qlabel == "Multiple").values
        pos_rows.append({"list": s, "cov15": (f < 15).mean(), "cov15_mult": (f[mult] < 15).mean(), "hit1": ex.mean(),
                         "d_none": ex.mean() - pos_rows[0]["hit1"] if pos_rows else 0.0, "mult": ex[mult].mean(),
                         "entity": ex[(meta.answer_type == "entity").values].mean(), "time": ex[(meta.answer_type == "time").values].mean(),
                         "occ15": occ[avail].mean()})
    bl = pd.DataFrame(pos_rows); bl.to_csv(out / "baselines.csv", index=False)
    print(bl.round(4).to_string(index=False), flush=True)
    for s in ("timer4_sym", "chrono"):
        r = llmfree_rows(lists[s][:, 0], order, qby, slots, Fk, ents, tss, s)
        ex = pd.DataFrame(r, columns=["reranker", "qtype", "qlabel", "answer_type", "exact", "lenient"]).exact.values.astype(bool)
        r0 = llmfree_rows(lists["none"][:, 0], order, qby, slots, Fk, ents, tss, "none")
        e0 = pd.DataFrame(r0, columns=["reranker", "qtype", "qlabel", "answer_type", "exact", "lenient"]).exact.values.astype(bool)
        print(s, "vs none", [round(x, 5) if isinstance(x, float) else x for x in sig(e0, ex)], flush=True)


if __name__ == "__main__":
    main()
