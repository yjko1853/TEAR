"""Post hoc descriptive values of the stronger-reader experiment (not pre-registered; computed after the result).

From results/stronger_reader/per_question.csv (written by scripts/40_stronger_reader_report.py):
  posthoc_reader_vs_first_fact.csv  per reader and setting: reader+date minus the LLM-free answer of the first fact on
                                    the same questions (paired bootstrap 95% interval, 10,000 draws, seed 0; McNemar
                                    with continuity correction), for all questions and per question type
  posthoc_losses.csv                per reader and question type, tear_window against none: questions the reader
                                    answered with none and not with tear_window (losses), and in how many of them the
                                    first fact of the tear_window list holds a gold answer
Run: .venv/bin/python -I scripts/44_stronger_reader_posthoc.py
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "stronger_reader"


def sig(a, b):
    a = np.asarray(a, bool); b = np.asarray(b, bool); rng = np.random.default_rng(0)
    b01 = int((~a & b).sum()); b10 = int((a & ~b).sum())
    p = math.erfc(math.sqrt(((abs(b01 - b10) - 1) ** 2 / max(1, b01 + b10)) / 2)) if b01 + b10 else 1.0
    d = b.astype(float) - a.astype(float); bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, b01, b10


def main():
    df = pd.read_csv(R / "per_question.csv", dtype={"quid": str})
    rows = []
    for rd in ("7B", "14B"):
        for s in ("none", "hardwindow", "tear_window"):
            sub = df[(df.reader == rd) & (df.setting == s)]
            for g in ["all"] + sorted(sub.qtype.unique()):
                x = sub if g == "all" else sub[sub.qtype == g]
                d, lo, hi, p, up, down = sig(x.direct.values, x.reader_date.values)
                rows.append({"reader": rd, "setting": s, "group": g, "n": len(x), "first_fact": x.direct.mean(),
                             "reader_date": x.reader_date.mean(), "diff": d, "ci_low": lo, "ci_high": hi,
                             "mcnemar_p": p, "reader_only": up, "first_fact_only": down})
    pd.DataFrame(rows).to_csv(R / "posthoc_reader_vs_first_fact.csv", index=False)
    rows = []
    for rd in ("7B", "14B"):
        a = df[(df.reader == rd) & (df.setting == "none")].set_index("quid")
        b = df[(df.reader == rd) & (df.setting == "tear_window")].set_index("quid").loc[a.index]
        for g in ["all"] + sorted(a.qtype.unique()):
            m = np.ones(len(a), bool) if g == "all" else (a.qtype == g).values
            loss = m & a.reader_date.values & ~b.reader_date.values
            gain = m & ~a.reader_date.values & b.reader_date.values
            rows.append({"reader": rd, "group": g, "n": int(m.sum()), "gains": int(gain.sum()),
                         "losses": int(loss.sum()),
                         "losses_first_fact_correct_with_tear": int((loss & b.direct.values).sum()),
                         "losses_first_fact_correct_with_none": int((loss & a.direct.values).sum()),
                         "losses_list_changed": int((loss & ~b.copied.values).sum())})
    pd.DataFrame(rows).to_csv(R / "posthoc_losses.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(pd.read_csv(R / "posthoc_reader_vs_first_fact.csv").round(4).to_string(index=False))
    print(pd.read_csv(R / "posthoc_losses.csv").to_string(index=False))


if __name__ == "__main__":
    main()
