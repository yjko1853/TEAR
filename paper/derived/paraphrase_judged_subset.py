"""Paraphrase results restricted to the 322 valid paraphrases that the separate LLM judge marked as keeping the meaning
(results/paraphrase_judge.csv, same_meaning == yes). Written 2026-12-24 for the fourth simulated review
(reviewer: "report the numbers on the 322"). Same scoring as group_completion_paraphrase.py and dirrel_stats.py
(LLM-free Hit@1, exact; paired bootstrap of paraphrase - original, 10,000 draws, seed 0).
Run from the repository root:  .venv/bin/python -I paper/derived/paraphrase_judged_subset.py
Output: paper/derived/paraphrase_judged_subset.csv"""
import csv, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from tear.evaluation.hits import llmfree_rows  # noqa: E402
TAG = "rule_v2_ground_exact_anydate"; OUT = Path(__file__).resolve().parent
D0 = Path("cache/multitq_orig"); Dp = Path("cache/multitq_para")


def load(D):
    q = {str(x["quid"]): x for x in json.load(open(D / "questions.json"))}
    order = [str(x) for x in json.load(open(D / "rerank" / "question_order.json"))["question_ids"]]
    return q, {k: i for i, k in enumerate(order)}, json.load(open(D / "slots_rule_v2.json")), np.load(D / "facts.npz"), json.load(open(D / "vocab.json"))


q0, pos0, s0, F0, v0 = load(D0); qp, posp, sp, Fp, vp = load(Dp)
judge = {r["quid"]: r["same_meaning"].strip().lower() for r in csv.DictReader(open("results/paraphrase_judge.csv"))}
valid = [k for k, q in qp.items() if q["paraphrase_valid"]]
assert len(valid) == 439
groups = {"valid paraphrases": valid,
          "valid, judged same meaning": [k for k in valid if judge.get(k) == "yes"],
          "valid, judged changed": [k for k in valid if judge.get(k) != "yes"]}
assert len(groups["valid, judged same meaning"]) == 322, len(groups["valid, judged same meaning"])
H = {}
for s in ("none", "tear_window", "kgx0_tear_window_date", "kgx0_tear_window_date_dr"):
    t0 = np.load(D0 / "rerank" / f"{s}_{TAG}_top30_ids.npy", mmap_mode="r")[:, 0]
    tp = np.load(Dp / "rerank" / f"{s}_{TAG}_top30_ids.npy", mmap_mode="r")[:, 0]
    h0 = {k: x[4] for k, x in zip(valid, llmfree_rows([t0[pos0[k]] for k in valid], valid, q0, s0, F0, v0["entities"], v0["timestamps"], s))}
    hp = {k: x[4] for k, x in zip(valid, llmfree_rows([tp[posp[k]] for k in valid], valid, qp, sp, Fp, vp["entities"], vp["timestamps"], s))}
    H[s] = (h0, hp)
rows = []; rng = np.random.default_rng(0)


def boot(d):
    n = len(d); b = np.array([d[rng.integers(0, n, n)].mean() for _ in range(10000)])
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


for g, keys in groups.items():
    for s, (h0, hp) in H.items():
        a = np.array([h0[k] for k in keys], float); b = np.array([hp[k] for k in keys], float)
        m, lo, hi = boot(b - a)
        rows.append({"group": g, "n": len(keys), "measure": s, "original": a.mean(), "paraphrase": b.mean(),
                     "diff": m, "ci_low": lo, "ci_high": hi})
    # gain of TEAR+window over none in each wording, and its change
    for s in ("tear_window", "kgx0_tear_window_date_dr"):
        g0 = np.array([H[s][0][k] - H["none"][0][k] for k in keys], float)
        gp = np.array([H[s][1][k] - H["none"][1][k] for k in keys], float)
        m, lo, hi = boot(gp)
        rows.append({"group": g, "n": len(keys), "measure": f"gain {s} - none", "original": g0.mean(),
                     "paraphrase": gp.mean(), "diff": gp.mean() - g0.mean(), "ci_low": lo, "ci_high": hi})
df = pd.DataFrame(rows); df.to_csv(OUT / "paraphrase_judged_subset.csv", index=False)
print(df.round(4).to_string(index=False))
print("note: for the gain rows, ci_low/ci_high are the interval of the paraphrase gain, not of the change")
