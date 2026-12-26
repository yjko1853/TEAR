"""Post-hoc description for the reader experiment on the lookup lists (not registered; descriptive only).

For each pair (older list -> newer list) the questions of a panel are split by whether the top-15 list changed, and
the strict accuracy of each reader and of the first fact is given before and after on each part. A second table gives
the reader's strict accuracy on the newer list by whether the first fact of that list is right.

Reads  results/kg_reader/per_question_{6000,1200}.csv (written by scripts/46_kg_reader_report.py) and the rank arrays.
Writes results/kg_reader/posthoc_changed_lists.csv and results/kg_reader/posthoc_reader_given_first_fact.csv.
A pair is skipped when a reader has no rows for one of its lists.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "cache" / "multitq_orig"
OUT = ROOT / "results" / "kg_reader"
TAG = "rule_v2_ground_exact_anydate"
PAIRS = [("tear_window_date", "kgp_tear_window_date"), ("kgp_tear_window_date", "kgx0_tear_window_date"),
         ("tear_window_date", "kgx0_tear_window_date"), ("kgx0_tear_window_date", "kgx_tear_window_date")]
K = 15


def main():
    qs = json.load(open(D / "questions.json"))
    pos = {str(q["quid"]): i for i, q in enumerate(qs)}
    top = {}

    def top15(s):
        if s not in top:
            top[s] = np.asarray(np.load(D / "rerank" / f"{s}_{TAG}_top30_ids.npy", mmap_mode="r")[:, :K])
        return top[s]

    A, B = [], []
    for panel in ("6000", "1200"):
        pq = pd.read_csv(OUT / f"per_question_{panel}.csv", dtype={"quid": str})
        keys = list(pq[(pq.system == "TimeR4")].quid)
        col = {(sy, s): g.set_index("quid").strict.astype(bool).reindex(keys)
               for (sy, s), g in pq.groupby(["system", "setting"])}
        has = {(sy, s): g.set_index("quid").has_list.reindex(keys)
               for (sy, s), g in pq[pq.system.isin(["7B", "14B"])].groupby(["system", "setting"])}
        idx = np.array([pos[k] for k in keys])
        for old, new in PAIRS:
            ch = pd.Series((top15(old)[idx] != top15(new)[idx]).any(axis=1), index=keys)
            ch1 = pd.Series(top15(old)[idx][:, 0] != top15(new)[idx][:, 0], index=keys)
            for sy in ("7B", "14B", "first fact"):
                if (sy, old) not in col or (sy, new) not in col:
                    continue
                for part, m in (("top-15 changed", ch), ("top-15 unchanged", ~ch), ("first fact changed", ch1), ("all", ch | ~ch)):
                    a, b = col[(sy, old)][m], col[(sy, new)][m]
                    A.append({"panel": panel, "old": old, "new": new, "system": sy, "part": part, "n": int(m.sum()),
                              "strict_old": a.mean() if len(a) else np.nan, "strict_new": b.mean() if len(b) else np.nan,
                              "gains": int((~a & b).sum()), "losses": int((a & ~b).sum()),
                              "no_bracketed_list_new": (int((~has[(sy, new)][m].astype(bool)).sum())
                                                        if (sy, new) in has else np.nan)})
            for rd in ("7B", "14B"):
                if (rd, new) not in col:
                    continue
                f = col[("first fact", new)]; r = col[(rd, new)]
                for part, m in (("top-15 changed", ch), ("top-15 unchanged", ~ch), ("all", ch | ~ch)):
                    for lab, mm in (("first fact right", m & f), ("first fact wrong", m & ~f)):
                        B.append({"panel": panel, "old": old, "new": new, "reader": rd, "part": part, "first_fact": lab,
                                  "n": int(mm.sum()), "reader_strict": r[mm].mean() if mm.sum() else np.nan})
    pd.DataFrame(A).to_csv(OUT / "posthoc_changed_lists.csv", index=False)
    pd.DataFrame(B).to_csv(OUT / "posthoc_reader_given_first_fact.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 400, "display.float_format", "{:.4f}".format):
        print(pd.DataFrame(A).to_string(index=False)); print(); print(pd.DataFrame(B).to_string(index=False))


if __name__ == "__main__":
    main()
