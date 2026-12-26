"""Hard window with the final group completion (lists of build_kgx_hardwindow.py) against TEAR+GC, in the format of
scripts/41_kgx_eval.py (same functions: llmfree_rows, AnswerMasks, paired bootstrap with 10,000 draws and
seed 0 per comparison, McNemar with continuity correction). Written 2026-12-14 by the final-review session.

Run from the repository root:  .venv/bin/python -I paper/derived/group_completion_hardwindow.py multitq_orig multitq_bge
Output (paper/derived/): gc_hw_llmfree.csv, gc_hw_coverage.csv (k = 15), gc_hw_pairs.csv.
Self-check: the rows of the settings that results/kg_group/kgx_<ds>_llmfree.csv also holds must agree with it to 1e-12."""
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from tear.evaluation.coverage import AnswerMasks  # noqa: E402
from tear.evaluation.hits import llmfree_rows  # noqa: E402

TAG = "rule_v2_ground_exact_anydate"; OUT = Path(__file__).resolve().parent
SETTINGS = ["hardwindow_date", "kgp_hardwindow_date", "kgx0_hardwindow_date", "kgx_hardwindow_date",
            "tear_window_date", "kgp_tear_window_date", "kgx0_tear_window_date", "kgx_tear_window_date"]
PAIRS = [("hardwindow_date", "kgx0_hardwindow_date"), ("kgp_hardwindow_date", "kgx0_hardwindow_date"),
         ("kgx0_hardwindow_date", "kgx0_tear_window_date"), ("kgx_hardwindow_date", "kgx_tear_window_date"),
         ("tear_window_date", "kgx0_tear_window_date"), ("kgp_tear_window_date", "kgx0_tear_window_date"),
         ("kgx0_tear_window_date", "kgx_tear_window_date")]


def sig(a, b):
    a = np.asarray(a, bool); b = np.asarray(b, bool); rng = np.random.default_rng(0)
    b01 = int((~a & b).sum()); b10 = int((a & ~b).sum())
    p = math.erfc(math.sqrt(((abs(b01 - b10) - 1) ** 2 / max(1, b01 + b10)) / 2)) if b01 + b10 else 1.0
    d = b.astype(float) - a.astype(float)
    bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, b01, b10


ll, cv, pr = [], [], []
for ds in sys.argv[1:]:
    D = Path("cache") / ds; rdir = D / "rerank"
    qs = json.load(open(D / "questions.json")); slots = json.load(open(D / "slots_rule_v2.json"))
    voc = json.load(open(D / "vocab.json")); ents = voc["entities"]; rels = voc.get("relations") or voc["predicates"]; tss = voc["timestamps"]
    F = np.load(D / "facts.npz")
    order = [str(x) for x in json.load(open(rdir / "question_order.json"))["question_ids"]]
    qby = {str(q["quid"]): q for q in qs}
    lists = {s: np.load(rdir / f"{s}_{TAG}_top30_ids.npy") for s in SETTINGS if (rdir / f"{s}_{TAG}_top30_ids.npy").exists()}
    print(ds, "settings:", list(lists), flush=True)
    hit = {s: np.array([r[4] for r in llmfree_rows(lists[s][:, 0], order, qby, slots, F, ents, tss, s)], bool) for s in lists}
    qtype = np.array([qby[k]["qtype"] for k in order]); qlabel = np.array([qby[k]["qlabel"] for k in order])
    atype = np.array([qby[k]["answer_type"] for k in order])
    groups = [("all", np.ones(len(qs), bool))] + [(t, qtype == t) for t in sorted(set(qtype))] + \
             [(g, qlabel == g) for g in sorted(set(qlabel))] + [(g, atype == g) for g in sorted(set(atype))]
    ll += [{"dataset": ds, "setting": s, "group": g, "n": int(m.sum()), "llmfree_hit1": hit[s][m].mean()} for s in lists for g, m in groups]
    for b, v in PAIRS:
        if b in hit and v in hit:
            for g, m in groups:
                d, lo, hi, p, gn, ls = sig(hit[b][m], hit[v][m])
                pr.append({"dataset": ds, "baseline": b, "setting": v, "group": g, "n": int(m.sum()), "base": hit[b][m].mean(),
                           "var": hit[v][m].mean(), "diff": d, "ci_low": lo, "ci_high": hi, "mcnemar_p": p, "gains": gn, "losses": ls})
    sm = AnswerMasks(ents, rels, tss); sizes = (len(ents), len(rels), len(tss))
    first = {s: np.full(len(qs), 99, np.int32) for s in lists}
    for i, k in enumerate(order):
        em, rm, tm = sm.union(qby[k]["answers"] if "answers" in qby[k] else [qby[k]["answer"]], sizes)
        for s in lists:
            c = lists[s][i]
            h = em[F["s_id"][c]] | em[F["o_id"][c]] | rm[F["r_id"][c]] | tm[F["t_id"][c]]
            first[s][i] = int(np.argmax(h)) if h.any() else 99
    cv += [{"dataset": ds, "setting": s, "k": 15, "group": g, "n": int(m.sum()), "coverage": float((first[s][m] < 15).mean())}
           for s in lists for g, m in groups]
    ref = Path("results/kg_group") / f"kgx_{ds}_llmfree.csv"
    if ref.exists():
        R = {(r.setting, r.group): r.llmfree_hit1 for r in pd.read_csv(ref).itertuples()}
        bad = [(x["setting"], x["group"]) for x in ll if x["dataset"] == ds and (x["setting"], x["group"]) in R
               and abs(R[(x["setting"], x["group"])] - x["llmfree_hit1"]) > 1e-12]
        assert not bad, f"disagrees with {ref}: {bad[:5]}"
        print(ds, "agrees with", ref.name, flush=True)
pd.DataFrame(ll).to_csv(OUT / "gc_hw_llmfree.csv", index=False)
pd.DataFrame(cv).to_csv(OUT / "gc_hw_coverage.csv", index=False)
pd.DataFrame(pr).to_csv(OUT / "gc_hw_pairs.csv", index=False)
L = pd.DataFrame(ll); print(L[L.group.isin(["all", "Multiple", "Single"])].pivot(index=["dataset", "setting"], columns="group", values="llmfree_hit1").round(4).to_string())
P = pd.DataFrame(pr); print(P[P.group.isin(["all", "Multiple", "Single"])][["dataset", "baseline", "setting", "group", "base", "var", "diff", "ci_low", "ci_high", "gains", "losses"]].round(4).to_string(index=False))
