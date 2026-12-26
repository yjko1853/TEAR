"""LaTeX rows of the tables of the stated-period extension (supplementary Section S17), straight from the result CSVs.

Run from the repository root:  .venv/bin/python -I paper/derived/derive_date_window_tables.py
Inputs : results/date_window_dev_design.csv                       (scripts/31_date_window_dev_design.py)
         results/date_window/date_window_coverage.csv             (scripts/32_date_window_report.py)
         results/date_window/date_window_reader_{summary,significance}.csv (scripts/33_date_window_reader_report.py; optional)
Output : paper/derived/date_window_tables.tex  (fragments that supplementary.tex repeats; every number is read, none typed)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "date_window_tables.tex"
R = Path("results")
TYPES = [("equal", r"\sv{equal}"), ("before_after", r"\sv{before\_after}"), ("first_last", r"\sv{first\_last}"),
         ("equal_multi", r"\sv{equal\_multi}"), ("after_first", r"\sv{after\_first}"), ("before_last", r"\sv{before\_last}")]
NAMES = {"none": r"\rk{None}", "hardwindow": r"\rk{Hard window}", "hardwindow_date": r"\rk{Hard window + date}",
         "atc": r"\rk{ATC}", "tear_window": r"\rk{TEAR+window}", "tear_window_date": r"\rk{TEAR+window + date}"}
POOLS = [("multitq_orig", "all-mpnet-base-v2", list(NAMES)),
         ("multitq_bge", "bge-base-en-v1.5", ["hardwindow", "hardwindow_date", "tear_window", "tear_window_date"]),
         ("icews18", "ICEWS18 (generated)", ["hardwindow", "hardwindow_date", "tear_window", "tear_window_date"])]


def f3(x):
    """Three decimals, rounded half-up from the (exact) fraction, as in the other tables of the paper."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(repr(round(float(x), 10))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def main():
    out = []
    # ---- Table: development design
    d = pd.read_csv(R / "date_window_dev_design.csv")
    d = d[d.qtype == "ALL"]
    out.append("% --- dev design rows (period found / missed / false fires / gold fact inside the period)")
    for _, r in d.iterrows():
        out.append(f"{r.setting} & {int(r.mentions_year):,} & {int(r.period - r.false_fire):,} & {int(r.miss):,} & "
                   f"{int(r.false_fire):,} & {int(r.consistent):,}\\\\")
    # ---- Table: retrieval side by type
    cv = pd.read_csv(R / "date_window" / "date_window_coverage.csv")
    for ds, label, sets in POOLS:
        for col, title in (("llmfree_hit1", "LLM-free Hit@1"), ("coverage15", "Coverage@15")):
            out.append(f"% --- {label}: {title}")
            for s in sets:
                vals = []
                for g, _ in TYPES:
                    v = cv[(cv.dataset == ds) & (cv.setting == s) & (cv.group == g)]
                    vals.append(f3(v[col].iloc[0]) if len(v) else "---")
                a = cv[(cv.dataset == ds) & (cv.setting == s) & (cv.group == "all")][col].iloc[0]
                out.append(f"{NAMES[s]} & " + " & ".join(vals) + f" & {f3(a)}\\\\")
    # ---- reader (when the run is complete)
    sm_path = R / "date_window" / "date_window_reader_summary.csv"
    if sm_path.exists():
        sm = pd.read_csv(sm_path)
        for metric, title in (("reader_date", "reader+date"),):
            out.append(f"% --- reader: {title} (n per setting in the CSV)")
            for s in ["none", "hardwindow", "hardwindow_date", "tear_window", "tear_window_date", "timer4_public"]:
                r = sm[(sm.metric == metric) & (sm.setting == s)]
                if r.empty:
                    continue
                r = r.iloc[0]
                nm = NAMES.get(s, r"\rk{Fine-tuned retriever}")
                out.append(f"{nm} & " + " & ".join(f3(r[f"qt_{g}"]) for g, _ in TYPES) + f" & {f3(r.hit1)} & {f3(r.test_weighted)}\\\\")
    OUT.write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
