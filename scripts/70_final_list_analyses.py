"""Post hoc (review 10, 2026-12-25; not registered): the analyses of scripts/65_review9_loo_scope.py repeated on the final lists
with the relation cues in case (iii) of group completion (`kgxc_tear_window_date_dr`, tear.rerank.kgxc.kgxc_list), numpy only.

1. Leave-one-out from the final lists: the same pipeline with one component removed (ATC: lambda1 = 1; TR: lambda2 = 1;
   window: no window step; AG: no grounded anchors in features or group completion; stated period: window and TR without the
   stated period (group completion unchanged); GC: no group completion; DR: lambda3 = lambda4 = 1 in the pool and lambda4 = 1
   in the cued head (= kgx0_tear_window_date); cues in GC: lambda4 = 1 in the cued head only (= kgx0_tear_window_date_dr)).
2. Scope of group completion: the branch that fires per question, with LLM-free Hit@1 where it fires and where it does not.
3. MRR@15 and coverage@1 (any slot) of the final lists.

  .venv/bin/python -I scripts/70_final_list_analyses.py
Outputs: results/final_lists/{loo.csv, gc_scope.csv, mrr.csv, per_question_hits.npz}. Saved lists are read, never written.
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
from tear.rerank.kgx import KGIndexX  # noqa: E402
from tear.rerank.kgxc import kgxc_list  # noqa: E402
from tear.utils.io import load_json  # noqa: E402

TAG = "rule_v2_ground_exact_anydate"
DS = "multitq_orig"
FIN = "kgxc_tear_window_date_dr"


def sig(a, b):
    a = np.asarray(a, bool); b = np.asarray(b, bool); rng = np.random.default_rng(0)
    b01 = int((~a & b).sum()); b10 = int((a & ~b).sum())
    p = math.erfc(math.sqrt(((abs(b01 - b10) - 1) ** 2 / max(1, b01 + b10)) / 2)) if b01 + b10 else 1.0
    d = b.astype(float) - a.astype(float)
    if not d.any():
        return 0.0, 0.0, 0.0, 1.0, 0, 0
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, b01, b10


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
    out = ROOT / "results" / "final_lists"; out.mkdir(parents=True, exist_ok=True)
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
    texts = [stage_query(q) for q in pool.qs]

    F = build_features(pool, slots, None, "any", "exact", "v2", anchors, True, True)
    Fna = build_features(pool, slots, None, "any", "exact", "v2", None, True, True)
    dirm, relm = dirrel_masks(pool, slots)
    saved = {nm: np.load(rdir / f"{nm}_{TAG}_top30_ids.npy") for nm in
             (FIN, "kgx0_tear_window_date_dr", "kgx0_tear_window_date", "tear_window_date_dr", "tear_window_date")}

    def top30(sc):
        return np.take_along_axis(pool.ids, np.argsort(-sc, axis=1, kind="stable")[:, :30], axis=1).astype(np.int32)

    def gc(lst, anc=True, lam4=0.8, branches=False):
        res = [kgxc_list(lst[i], i, texts[i], slots.get(order[i]), anchors.get(order[i]) if anc else None, idx, femb, qemb, e2i,
                         r2i, Fk, rels, lam4=lam4, with_branch=True) for i in range(len(order))]
        L = np.stack([r[0] for r in res]).astype(np.int32)
        return (L, [r[1] for r in res]) if branches else L

    pre = top30(scores(pool.sims, F, dirm, relm))
    assert (pre == saved["tear_window_date_dr"]).all(), "DR list not reproduced"
    full, case = gc(pre, branches=True)
    assert (full == saved[FIN]).all(), "final list not reproduced"
    no_dr = gc(saved["tear_window_date"], lam4=1.0)
    assert (no_dr == saved["kgx0_tear_window_date"]).all(), "kgxc with lambda4 = 1 on the list without DR is not TEAR+GC"
    print("final lists reproduced", flush=True)

    variants = {"full": full,
                "minus_ATC": gc(top30(scores(pool.sims, F, dirm, relm, lam1=1.0))),
                "minus_TR": gc(top30(scores(pool.sims, F, dirm, relm, lam2=1.0))),
                "minus_window": gc(top30(scores(pool.sims, F, dirm, relm, window=False))),
                "minus_AG": gc(top30(scores(pool.sims, Fna, dirm, relm)), anc=False),
                "minus_stated_period": gc(top30(scores(pool.sims, F, dirm, relm, date=False))),
                "minus_GC": saved["tear_window_date_dr"],
                "minus_DR": saved["kgx0_tear_window_date"],
                "minus_cues_in_GC": saved["kgx0_tear_window_date_dr"],
                "minus_ATC_TR": gc(top30(scores(pool.sims, F, dirm, relm, lam1=1.0, lam2=1.0)))}
    hits = {}
    for nm, L in variants.items():
        r = llmfree_rows(L[:, 0], order, qby, slots, Fk, ents, tss, nm)
        hits[nm] = pd.DataFrame(r, columns=["reranker", "qtype", "qlabel", "answer_type", "exact", "lenient"]).exact.values.astype(bool)
    np.savez_compressed(out / "per_question_hits.npz", quid=np.array(order), **hits)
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
    for g, m in [("all", np.ones(len(meta), bool))] + [(f"answer_type={t}", (meta.answer_type == t).values) for t in ("entity", "time")]:
        fired = (cs != "none").values & m
        rows.append({"group": g, "n": int(m.sum()), "gc_fires": fired.sum() / max(1, m.sum()),
                     "hit1_fires": hits["full"][fired].mean(), "hit1_not": hits["full"][m & ~fired].mean(),
                     "hit1_fires_without_gc": hits["minus_GC"][fired].mean(), "hit1_not_without_gc": hits["minus_GC"][m & ~fired].mean()})
    for c in sorted(cs.unique()):
        m = (cs == c).values
        rows.append({"group": f"case={c}", "n": int(m.sum()), "gc_fires": m.mean(), "hit1_fires": hits["full"][m].mean(),
                     "hit1_fires_without_gc": hits["minus_GC"][m].mean(), "hit1_fires_without_cues": hits["minus_cues_in_GC"][m].mean()})
    sc_df = pd.DataFrame(rows); sc_df.to_csv(out / "gc_scope.csv", index=False)
    print(sc_df.round(4).to_string(index=False), flush=True)

    sm = AnswerMasks(ents, rels, tss); sizes = (len(ents), len(rels), len(tss))
    rows = []
    for nm in (FIN, "kgx0_tear_window_date_dr"):
        L = saved[nm]; first = np.full(len(order), 99, np.int32)
        for i, k in enumerate(order):
            q = qby[k]
            em, rm, tm = sm.union(q["answers"] if "answers" in q else [q["answer"]], sizes)
            c = L[i]
            h = em[Fk["s_id"][c]] | em[Fk["o_id"][c]] | rm[Fk["r_id"][c]] | tm[Fk["t_id"][c]]
            first[i] = int(np.argmax(h)) if h.any() else 99
        ex = hits["full"] if nm == FIN else hits["minus_cues_in_GC"]
        rows.append({"list": nm, "mrr30": float(np.where(first < 30, 1.0 / (first + 1), 0.0).mean()),
                     "mrr15": float(np.where(first < 15, 1.0 / (first + 1), 0.0).mean()), "coverage1_anyslot": float((first < 1).mean()),
                     "coverage15": float((first < 15).mean()), "llmfree_hit1": ex.mean()})
    mrr = pd.DataFrame(rows); mrr.to_csv(out / "mrr.csv", index=False)
    print(mrr.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
