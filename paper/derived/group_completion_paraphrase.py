"""Paraphrased questions against the original wording of the same questions, for the group-completion settings
(kg_ and kgp_; results/kg_group/kg_group_paraphrase.csv has kg_ only). Written 2026-12-14, final-review session.
Run from the repository root:  .venv/bin/python -I paper/derived/group_completion_paraphrase.py
Output: paper/derived/group_completion_paraphrase.csv (LLM-free Hit@1, exact; 439 valid paraphrases; paired
bootstrap of the difference paraphrase - original, 10,000 draws, seed 0)."""
import json, sys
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
keys = [k for k, q in qp.items() if q["paraphrase_valid"]]
anc = json.load(open(Dp / "anchors.json")); found = np.array([k in anc for k in keys])
rows = []; rng = np.random.default_rng(0)
for s in ("none", "tear_window", "tear_window_date", "kg_tear_window_date", "kgp_tear_window_date",
          "kgx0_tear_window_date", "kgx_tear_window_date"):   # kgx0 / kgx added 2026-12-14 (results/prereg_kgx.md)
    p0 = D0 / "rerank" / f"{s}_{TAG}_top30_ids.npy"; pp = Dp / "rerank" / f"{s}_{TAG}_top30_ids.npy"
    if not (p0.exists() and pp.exists()):
        print("missing", s, p0.exists(), pp.exists()); continue
    t0 = np.load(p0, mmap_mode="r")[:, 0]; tp = np.load(pp, mmap_mode="r")[:, 0]
    h0 = np.array([x[4] for x in llmfree_rows([t0[pos0[k]] for k in keys], keys, q0, s0, F0, v0["entities"], v0["timestamps"], s)], bool)
    hp = np.array([x[4] for x in llmfree_rows([tp[posp[k]] for k in keys], keys, qp, sp, Fp, vp["entities"], vp["timestamps"], s)], bool)
    for g, m in (("valid paraphrases", np.ones(len(keys), bool)), ("anchor phrase found", found), ("no anchor phrase", ~found)):
        d = hp[m].astype(float) - h0[m].astype(float); n = len(d)
        b = np.array([d[rng.integers(0, n, n)].mean() for _ in range(10000)])
        rows.append({"setting": s, "group": g, "n": n, "original": h0[m].mean(), "paraphrase": hp[m].mean(), "diff": d.mean(),
                     "ci_low": np.percentile(b, 2.5), "ci_high": np.percentile(b, 97.5)})
df = pd.DataFrame(rows); df.to_csv(OUT / "group_completion_paraphrase.csv", index=False); print(df.round(4).to_string(index=False))
