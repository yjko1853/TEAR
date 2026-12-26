"""Post hoc (review 11, 2026-12-26; not registered): group completion without the dense retrieval pool.

A mock review asked how much of TEAR+GC+DR needs the retriever's top-1000 pool. Two lists are built on the 54,584 MultiTQ test
questions (original wording, anchors grounded):
  entsub_gc    base list = Topic subgraph + window (entsub_hardwindow_date, scripts/58: every KG fact of the topic entity, by
               question-fact similarity, with the window and stated period of Hard window + date); group completion with the
               relation cues (tear.rerank.kgxc.kgxc_list, lam4 = 0.8) on top. In case (ii) the seed relation is then the
               relation of the top fact of this base list. No pool of the retriever is read; the encoder still orders facts.
  gc_head_only the final list's head where group completion fires, nothing otherwise (counted wrong): the share of the test
               set that the KG operations answer on their own.
Hit@1 is the LLM-free exact Hit@1 of tear.evaluation.hits.llmfree_rows, as in Tables 4 and 5.
Outputs: results/review11/gc_without_pool.csv (with coverage@1, MRR@15, coverage@15 in any slot, as scripts/76),
gc_without_pool_hits.npz, gc_without_pool_significance.csv (paired bootstrap and McNemar, as scripts/70) and
entsub_gc_top30_ids.npy. Saved lists of the cache are read, never written.
Run from the repository root:  .venv/bin/python -I scripts/79_gc_without_pool.py   (numpy only)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.data.candidates import CandidatePool  # noqa: E402
from tear.data.multitq import stage_query  # noqa: E402
from tear.evaluation.hits import llmfree_rows  # noqa: E402
from tear.rerank.kgx import KGIndexX  # noqa: E402
from tear.rerank.kgxc import kgxc_list  # noqa: E402
from tear.utils.io import load_json  # noqa: E402

TAG = "rule_v2_ground_exact_anydate"
DS = "multitq_orig"
FIN = "kgxc_tear_window_date_dr"


def main():
    D = ROOT / "cache" / DS; rdir = D / "rerank"
    out = ROOT / "results" / "review11"; out.mkdir(parents=True, exist_ok=True)
    slots = load_json(D / "slots_rule_v2.json"); anchors = load_json(D / "anchors.json")
    pool = CandidatePool(DS, 1000, questions_file="questions.json", suffix="")
    order = [str(x) for x in load_json(rdir / "question_order.json")["question_ids"]]
    assert [pool.key(q) for q in pool.qs] == order
    qby = {pool.key(q): q for q in pool.qs}
    voc = load_json(D / "vocab.json"); ents = voc["entities"]; rels = voc.get("relations") or voc["predicates"]; tss = voc["timestamps"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    Fk = dict(np.load(D / "facts.npz")); idx = KGIndexX(Fk["s_id"], Fk["r_id"], Fk["o_id"], Fk["t_days"], len(ents), len(rels))
    femb = np.load(D / "fact_emb.npy", mmap_mode="r"); qemb = np.load(D / "q_emb.npy", mmap_mode="r")
    meta = pd.DataFrame([{"answer_type": q["answer_type"], "qlabel": q.get("qlabel")} for q in pool.qs])
    texts = [stage_query(q) for q in pool.qs]
    ent = np.load(rdir / f"entsub_hardwindow_date_{TAG}_top30_ids.npy")
    fin = np.load(rdir / f"{FIN}_{TAG}_top30_ids.npy")

    L, case = [], []
    for i in range(len(order)):
        lst, b = kgxc_list(ent[i], i, texts[i], slots.get(order[i]), anchors.get(order[i]), idx, femb, qemb, e2i, r2i, Fk,
                           rels, lam4=0.8, with_branch=True)
        L.append(lst); case.append(b)
        if (i + 1) % 10000 == 0:
            print(i + 1, flush=True)
    L = np.stack(L).astype(np.int32)

    # GC branches of the final list (to count where the KG operations alone decide)
    fcase = []
    for i in range(len(order)):
        _, b = kgxc_list(fin[i], i, texts[i], slots.get(order[i]), anchors.get(order[i]), idx, femb, qemb, e2i, r2i, Fk,
                         rels, lam4=0.8, with_branch=True)
        fcase.append(b)
    fired = np.array([c != "none" for c in fcase])

    def hit(top):
        r = llmfree_rows(top, order, qby, slots, Fk, ents, tss, "x")
        return pd.DataFrame(r, columns=["reranker", "qtype", "qlabel", "answer_type", "exact", "lenient"]).exact.values.astype(bool)

    np.save(out / "entsub_gc_top30_ids.npy", L)
    from tear.evaluation.coverage import AnswerMasks
    sm = AnswerMasks(ents, rels, tss); sizes = (len(ents), len(rels), len(tss))
    first = {nm: np.full(len(order), 99, np.int32) for nm in ("entsub", "entsub_gc", "final")}
    for i, k in enumerate(order):
        q = qby[k]
        em, rm, tm = sm.union(q["answers"] if "answers" in q else [q["answer"]], sizes)
        for nm, A in (("entsub", ent), ("entsub_gc", L), ("final", fin)):
            c = A[i]
            hh = em[Fk["s_id"][c]] | em[Fk["o_id"][c]] | rm[Fk["r_id"][c]] | tm[Fk["t_id"][c]]
            first[nm][i] = int(np.argmax(hh)) if hh.any() else 99
    h = {"entsub": hit(ent[:, 0]), "entsub_gc": hit(L[:, 0]), "final": hit(fin[:, 0])}
    import importlib.util
    spec = importlib.util.spec_from_file_location("s70", ROOT / "scripts" / "70_final_list_analyses.py")
    s70 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s70)
    none = hit(np.load(rdir / f"none_{TAG}_top30_ids.npy")[:, 0])
    sg = []
    for a_nm, a_v, b_nm in (("none", none, "entsub_gc"), ("entsub", h["entsub"], "entsub_gc"), ("entsub_gc", h["entsub_gc"], "final")):
        d, lo, hi, pv, b01, b10 = s70.sig(a_v, h[b_nm])
        sg.append({"from": a_nm, "to": b_nm, "diff": d, "ci_lo": lo, "ci_hi": hi, "mcnemar_p": pv, "gained": b01, "lost": b10})
    pd.DataFrame(sg).to_csv(out / "gc_without_pool_significance.csv", index=False)
    print(pd.DataFrame(sg).round(4).to_string(index=False))
    h["gc_head_only"] = h["final"] & fired
    np.savez_compressed(out / "gc_without_pool_hits.npz", quid=np.array(order), fired=fired, **h)
    rows = []
    groups = {"all": np.ones(len(meta), bool), "entity": (meta.answer_type == "entity").values,
              "time": (meta.answer_type == "time").values, "Multiple": (meta.qlabel == "Multiple").values}
    for nm, v in h.items():
        for g, m in groups.items():
            f = first.get(nm)
            extra = {} if f is None else {"cov1": float((f[m] < 1).mean()), "mrr15": float(np.where(f[m] < 15, 1.0 / (f[m] + 1), 0.0).mean()),
                                          "cov15": float((f[m] < 15).mean())}
            rows.append({"list": nm, "group": g, "n": int(m.sum()), "hit1": float(v[m].mean()), **extra,
                         "gc_fires": float(fired[m].mean()) if nm in ("final", "gc_head_only") else
                         float(np.mean([c != "none" for c, mm in zip(case, m) if mm]))})
    R = pd.DataFrame(rows); R.to_csv(out / "gc_without_pool.csv", index=False)
    print(R.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
