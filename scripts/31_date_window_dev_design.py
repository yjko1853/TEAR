"""Design of the stated-period rule ('in 2014', 'on 22 February 2010') on the MultiTQ dev split only
(results/prereg_date_window.md; same idea as scripts/14_ground_anchors.py --dev_design).

For every dev question the rule reads a period P(q) (tear.temporal.explicit_period). Criterion, as for the anchors:
the resolved constraint must be consistent with the gold answer in the KG - some fact whose date lies in P(q) has a
gold answer as its subject or object (entity-answer questions). The check needs neither a retriever nor the slot
labels, and it uses no test question. It also counts the questions where the rule fires although the question states no
date after 'in'/'on' (false fires: every before_after / after_first / before_last / first_last question and the time
questions), and the questions that mention a year and get no period (misses).
Variants differ in one design choice each: the reading order of a dotted date (22.02.2010: day first / month first),
'the year (of)' before the year, the guard that gives a question with a before/after constraint no period (its dates
bound the constraint or date the reference event), and a date anywhere in the question instead of after 'in'/'on'.

  .venv/bin/python -I scripts/31_date_window_dev_design.py   ->  results/date_window_dev_design.csv
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.data.multitq import DEFAULT_TEST  # noqa: E402
from tear.temporal import _explicit_period, period_bounds  # noqa: E402
from tear.text import normalize  # noqa: E402

VARIANTS = [
    ("final: in/on + all forms, dotted day-first", dict()),
    ("dotted date read month-first", dict(dotted="mdy")),
    ("no 'the year (of)' before the year", dict(year_phrase=False)),
    ("no before/after guard", dict(guard=False)),
    ("date anywhere (not only after in/on)", dict(anywhere=True)),
]
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")


def main():
    dev = json.load(open(Path(DEFAULT_TEST).with_name("dev.json")))
    d = ROOT / "cache" / "multitq_orig"
    f = np.load(d / "facts.npz"); voc = json.load(open(d / "vocab.json"))
    S, O, TD = f["s_id"], f["o_id"], f["t_days"].astype(np.int64)
    order = np.argsort(TD, kind="stable"); TDs, Ss, Os = TD[order], S[order], O[order]
    eid = {}
    for i, e in enumerate(voc["entities"]):
        eid.setdefault(normalize(e), []).append(i)
    rows = []
    for name, kw in VARIANTS:
        acc = {}
        for q in dev:
            a = acc.setdefault(q["qtype"], dict(n=0, n_entity=0, mentions_year=0, period=0, miss=0, false_fire=0,
                                                consistent=0, day=0, month=0, year=0))
            a["n"] += 1
            ent = q["answer_type"] == "entity"
            a["n_entity"] += ent
            p = _explicit_period(q["question"], **kw)
            has_year = bool(YEAR.search(q["question"])) and q["qtype"] in ("equal", "equal_multi") and ent
            a["mentions_year"] += has_year
            if p is None:
                a["miss"] += has_year
                continue
            a["period"] += 1
            if not (q["qtype"] in ("equal", "equal_multi") and ent):
                a["false_fire"] += 1
                continue
            a[p[0]] += 1
            lo, hi = period_bounds(p[1], p[0])
            i0, i1 = np.searchsorted(TDs, lo, "left"), np.searchsorted(TDs, hi, "right")
            inside = set(Ss[i0:i1].tolist()) | set(Os[i0:i1].tolist())
            gold = {i for g in q["answers"] for i in eid.get(normalize(g), [])}
            a["consistent"] += bool(gold & inside)
        tot = {k: sum(a[k] for a in acc.values()) for k in next(iter(acc.values()))}
        for qt, a in list(acc.items()) + [("ALL", tot)]:
            rows.append({"setting": name, "qtype": qt, **a,
                         "period_share_of_year_mentions": (a["period"] - a["false_fire"]) / a["mentions_year"] if a["mentions_year"] else np.nan,
                         "gold_consistent_share": a["consistent"] / (a["period"] - a["false_fire"]) if a["period"] - a["false_fire"] else np.nan})
    tab = pd.DataFrame(rows)
    tab.to_csv(ROOT / "results" / "date_window_dev_design.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(tab[tab.qtype.isin(["equal", "equal_multi", "before_after", "ALL"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
