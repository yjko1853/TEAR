"""Final lists (+ cues in GC, kgxc_tear_window_date_dr) next to TEAR+GC+DR (kgx0_tear_window_date_dr): a copy of dirrel_stats.py
(written 2026-12-25, review 10) with other settings and output names; same definitions.

Values of the role-direction and relation-cue penalties (DR) for the manuscript (written 2026-12-20, final-review session).

Run from the repository root:  .venv/bin/python -I paper/derived/final_stats.py
Reads the saved top-30 lists (cache/<ds>/rerank/<setting>_rule_v2_ground_exact_anydate_top30_ids.npy) of the registered run
(results/prereg_dirrel.md, logs/run_dirrel.sh); no LLM, no pool. A code path separate from scripts/56_dirrel_eval.py.
Outputs (paper/derived/):
  dirrel_stats.csv       per dataset and setting: LLM-free Hit@1 (all, Multiple, Single, entity, time, each qtype, each
                         qtype x answer type), error classes A / B / C as in group_completion_stats.py, coverage@15
                         (a gold answer string in any element of a top-15 fact, as group_completion_stats.py)
  dirrel_pairs.csv       paired differences (bootstrap 10,000 draws, seed 0; exact McNemar)
  dirrel_paraphrase.csv  the 439 valid paraphrases against their original wording, as group_completion_paraphrase.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, ".")
from tear.data.multitq import stage_query  # noqa: E402
from tear.evaluation.hits import read_answer_from_fact  # noqa: E402
from tear.text import exact_match, normalize  # noqa: E402

OUT = Path(__file__).resolve().parent
TAG = "rule_v2_ground_exact_anydate"
SET = ["kgx0_tear_window_date", "kgx0_tear_window_date_dr", "kgxc_tear_window_date_dr"]
DATASETS = ["multitq_orig", "multitq_bge", "icews18"]
PAIRS = [("kgx0_tear_window_date_dr", "kgxc_tear_window_date_dr"), ("kgx0_tear_window_date", "kgxc_tear_window_date_dr")]

stat, per, metas = [], {}, {}
for ds in DATASETS:
    d = Path("cache") / ds
    qs = json.load(open(d / "questions.json")); qby = {str(q["quid"]): q for q in qs}
    order = [str(k) for k in json.load(open(d / "rerank" / "question_order.json"))["question_ids"]]
    slots = json.load(open(d / "slots_rule_v2.json"))
    f = np.load(d / "facts.npz"); voc = json.load(open(d / "vocab.json"))
    E, R, T = voc["entities"], voc["relations"], voc["timestamps"]
    En = [normalize(x) for x in E]; Rn = [normalize(x) for x in R]; Tn = [normalize(x) for x in T]
    s_id, r_id, o_id, t_id = f["s_id"], f["r_id"], f["o_id"], f["t_id"]

    def contains(fid, golds):
        els = (En[s_id[fid]], Rn[r_id[fid]], En[o_id[fid]], Tn[t_id[fid]])
        return any(g and g in e for g in golds for e in els)

    meta = pd.DataFrame([{"qtype": qby[k]["qtype"], "qlabel": qby[k]["qlabel"], "answer_type": qby[k]["answer_type"]} for k in order])
    metas[ds] = meta
    for name in SET:
        top = np.load(d / "rerank" / f"{name}_{TAG}_top30_ids.npy", mmap_mode="r")
        ok = np.zeros(len(order), bool); err = np.full(len(order), "", dtype="U1"); cov = np.zeros(len(order), bool)
        for i, k in enumerate(order):
            q = qby[k]; sl = slots[k]["answer_slot"]; ids = [int(x) for x in top[i, :15]]
            ok[i] = exact_match(read_answer_from_fact(sl, ids[0], f, E, T, stage_query(q)), q["answers"])
            golds = [normalize(a) for a in q["answers"]]
            cov[i] = any(contains(x, golds) for x in ids)
            if not ok[i]:
                err[i] = "C" if contains(ids[0], golds) else ("B" if cov[i] else "A")
        per[(ds, name)] = ok
        row = {"dataset": ds, "setting": name, "n": len(order), "hit1": ok.mean(), "coverage15": cov.mean(),
               "err_A_not_in_top15": (err == "A").mean(), "err_B_in_top15_not_top1": (err == "B").mean(),
               "err_C_in_top1_wrong_slot_or_format": (err == "C").mean()}
        for col in ("qlabel", "answer_type", "qtype"):
            for v in sorted(meta[col].unique()):
                row[f"{col}={v}"] = ok[(meta[col] == v).values].mean()
        for (qt, at), g in meta.groupby(["qtype", "answer_type"]):
            row[f"{qt}/{at}"] = ok[g.index.values].mean()
        stat.append(row)
        print(ds, name, round(row["hit1"], 4), flush=True)
pd.DataFrame(stat).to_csv(OUT / "final_stats.csv", index=False)

rows = []
rng = np.random.default_rng(0)
for ds in DATASETS:
    for a, b in PAIRS:
        for grp in ("all", "time", "entity"):
            m = np.ones(len(metas[ds]), bool) if grp == "all" else (metas[ds].answer_type == grp).values
            x, y = per[(ds, a)][m].astype(float), per[(ds, b)][m].astype(float); dlt = y - x; n = len(dlt)
            boot = np.array([dlt[rng.integers(0, n, n)].mean() for _ in range(10000)])
            g, l = int((dlt > 0).sum()), int((dlt < 0).sum())
            rows.append({"dataset": ds, "baseline": a, "setting": b, "group": grp, "n": n, "base": x.mean(), "var": y.mean(),
                         "diff": dlt.mean(), "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
                         "gains": g, "losses": l, "mcnemar_p": binomtest(g, g + l, 0.5).pvalue if g + l else 1.0})
pp = pd.DataFrame(rows); pp.to_csv(OUT / "final_pairs.csv", index=False)
print(pp.round(4).to_string(index=False))

# paraphrases (as group_completion_paraphrase.py)
from tear.evaluation.hits import llmfree_rows  # noqa: E402
D0 = Path("cache/multitq_orig"); Dp = Path("cache/multitq_para")


def load(D):
    q = {str(x["quid"]): x for x in json.load(open(D / "questions.json"))}
    order = [str(x) for x in json.load(open(D / "rerank" / "question_order.json"))["question_ids"]]
    return q, {k: i for i, k in enumerate(order)}, json.load(open(D / "slots_rule_v2.json")), np.load(D / "facts.npz"), json.load(open(D / "vocab.json"))


q0, pos0, s0, F0, v0 = load(D0); qp, posp, sp, Fp, vp = load(Dp)
keys = [k for k, q in qp.items() if q["paraphrase_valid"]]
rows = []; rng = np.random.default_rng(0)
for s in ("kgx0_tear_window_date_dr", "kgxc_tear_window_date_dr"):
    t0 = np.load(D0 / "rerank" / f"{s}_{TAG}_top30_ids.npy", mmap_mode="r")[:, 0]
    tp = np.load(Dp / "rerank" / f"{s}_{TAG}_top30_ids.npy", mmap_mode="r")[:, 0]
    h0 = np.array([x[4] for x in llmfree_rows([t0[pos0[k]] for k in keys], keys, q0, s0, F0, v0["entities"], v0["timestamps"], s)], bool)
    hp = np.array([x[4] for x in llmfree_rows([tp[posp[k]] for k in keys], keys, qp, sp, Fp, vp["entities"], vp["timestamps"], s)], bool)
    d = hp.astype(float) - h0.astype(float); n = len(d)
    b = np.array([d[rng.integers(0, n, n)].mean() for _ in range(10000)])
    rows.append({"setting": s, "n": n, "original": h0.mean(), "paraphrase": hp.mean(), "diff": d.mean(),
                 "ci_low": np.percentile(b, 2.5), "ci_high": np.percentile(b, 97.5)})
df = pd.DataFrame(rows); df.to_csv(OUT / "final_paraphrase.csv", index=False); print(df.round(4).to_string(index=False))
