"""Readers on the final list with TR-promote in the base list (pre-registration: results/prereg_promote_gc_reader.md).

The scoring code is scripts/46_kg_reader_report.py, loaded unchanged; this script only adds the new lists and pairs and
sends the output to results/promote_gc_reader/ (per_question_{6000,1200}.csv, summary.csv, paired.csv,
between_readers.csv, vs_first_fact.csv, vs_timer4.csv, summary.md, decisions.txt). The files of results/kg_reader/ are
not written. Every row of results/kg_reader/{summary,paired,between_readers,vs_first_fact,vs_timer4}.csv must reappear
with the same values (checked at the end; the script stops otherwise).
A reader's predictions on a new list are scored only when its file is complete (7B: 6,000 questions, 14B: 1,200).

  .venv/bin/python -I scripts/51_promote_gc_reader_report.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = "results/promote_gc_reader"
BASE_NEW = "tear_window_promote_date"
NEW = ["kgx0_" + BASE_NEW, "kgp_" + BASE_NEW, BASE_NEW]
FINAL_P = NEW[0]


def main():
    spec = importlib.util.spec_from_file_location("kg_reader_report", ROOT / "scripts" / "46_kg_reader_report.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    old_pred_dir = m.pred_dir
    m.pred_dir = lambda reader, s: (OUT + "/pred") if s in NEW else old_pred_dir(reader, s)
    m.KG = m.KG + NEW; m.LISTS = m.BASE + m.KG
    m.PAIRS = m.PAIRS + [(m.FINAL, FINAL_P), (m.FINAL_HW, FINAL_P), ("tear_window_date", FINAL_P), ("tear_window", FINAL_P),
                         ("none", FINAL_P), ("hardwindow_date", FINAL_P), ("kgp_tear_window_date", "kgp_" + BASE_NEW),
                         ("kgp_" + BASE_NEW, FINAL_P), ("tear_window_date", BASE_NEW)]
    sys.argv = [sys.argv[0], "--out_dir", OUT]
    m.main()

    # ---- every row of experiment 4 reproduced
    keys = {"summary": ["panel", "system", "setting", "group_type", "group"],
            "paired": ["panel", "reader", "measure", "baseline", "setting", "group_type", "group"],
            "between_readers": ["panel", "setting", "measure", "group_type", "group"],
            "vs_first_fact": ["panel", "reader", "reader_setting", "fact_setting", "measure", "group_type", "group"],
            "vs_timer4": ["panel", "system", "setting", "measure", "group_type", "group"]}
    for name, k in keys.items():
        old = pd.read_csv(ROOT / "results" / "kg_reader" / f"{name}.csv"); new = pd.read_csv(ROOT / OUT / f"{name}.csv")
        mg = old.merge(new, on=k, how="left", suffixes=("", "_new"), indicator=True)
        assert (mg["_merge"] == "both").all() and len(mg) == len(old), f"{name}: rows of experiment 4 are missing"
        worst = 0.0
        for c in [c for c in old.columns if c not in k]:
            x, y = pd.to_numeric(mg[c], errors="coerce").values, pd.to_numeric(mg[c + "_new"], errors="coerce").values
            assert (np.isnan(x) == np.isnan(y)).all(), f"{name}.{c}: missing values differ"
            if (~np.isnan(x)).any():
                worst = max(worst, float(np.nanmax(np.abs(x - y))))
        assert worst == 0.0, f"{name}: values differ by {worst}"
        print(f"{name}: {len(old)} rows of experiment 4 reproduced (largest difference {worst}); {len(new) - len(old)} new rows")

    # ---- registered decisions of results/prereg_promote_gc_reader.md
    pa = pd.read_csv(ROOT / OUT / "paired.csv", dtype={"panel": str}); lines = []
    for rd, panel, label in (("7B", "6000", "(P)"), ("14B", "1200", "(14B)")):
        r = pa[(pa.panel == panel) & (pa.reader == rd) & (pa.measure == "strict") & (pa.setting == FINAL_P)]
        x = r[(r.baseline == "kgx0_tear_window_date") & (r.group_type == "all")]
        if len(x) == 0:
            lines.append(f"{label} {rd}: {FINAL_P} not scored (file incomplete or run not made)"); continue
        x = x.iloc[0]; w = r[(r.baseline == "kgx0_tear_window_date") & (r.group == "test distribution")].iloc[0]
        name = "the 7B reader's" if rd == "7B" else "the 14B reader's"
        lines.append("%s %s, %s questions, strict, %s - kgx0_tear_window_date: %+.4f [%.4f, %.4f], McNemar p %.2g, gains %d, "
                     "losses %d -> %s (re-weighted %+.4f [%.4f, %.4f])" % (
                         label, rd, panel, FINAL_P, x["diff"], x.ci_low, x.ci_high, x.mcnemar_p, x.gains, x.losses,
                         m.verdict(x.ci_low, x.ci_high, f"the promote form raises {name} accuracy on the final list",
                                   "no change confirmed", "it lowers the accuracy"), w["diff"], w.ci_low, w.ci_high))
        h = r[(r.baseline == "kgx0_hardwindow_date") & (r.group_type == "all")]
        if len(h):
            h = h.iloc[0]; w = r[(r.baseline == "kgx0_hardwindow_date") & (r.group == "test distribution")].iloc[0]
            lines.append("(H) %s, %s questions, strict, %s - kgx0_hardwindow_date: %+.4f [%.4f, %.4f], McNemar p %.2g, gains %d, "
                         "losses %d -> %s (re-weighted %+.4f [%.4f, %.4f])" % (
                             rd, panel, FINAL_P, h["diff"], h.ci_low, h.ci_high, h.mcnemar_p, h.gains, h.losses,
                             m.verdict(h.ci_low, h.ci_high, "higher than Hard window + GC", "not distinguishable from Hard "
                                       "window + GC at this sample size", "lower than Hard window + GC"),
                             w["diff"], w.ci_low, w.ci_high))
    (ROOT / OUT / "decisions.txt").write_text("\n".join(lines) + "\n")
    for x in lines:
        print(x)


if __name__ == "__main__":
    main()
