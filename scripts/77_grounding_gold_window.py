"""Post hoc (review 11, 2026-12-26; descriptive, not registered): is the grounded anchor date consistent with the gold answer?

MultiTQ gives no gold date for the reference event, so the resolution rate of anchor grounding (98.8%) says nothing about
whether the date is right. A date that is right keeps the gold answer's fact inside the window; a wrong date can remove it.
For every event-anchored test question with an entity answer and a subject or object answer slot (rule-v2 labels), the gold
facts are the KG facts that hold the topic entity on the non-answer side and a gold answer on the answer side (the layout
L_q of Eq. (layout) restricted to gold partners), either with the relation of the grounded reference fact ("same relation",
the structural assumption of AG) or with any relation. The window of the anchor type is applied with
  ours      the grounded date of cache/multitq_orig/anchors.json (the date TEAR uses: latest occurrence for before, earliest
            for after, the period of the earliest occurrence for day / month / year)
  timer4    the date written into TimeR4's released rewrite of the question (anchors.json timer4_date)
and the share of questions that keep at least one gold fact is reported, next to the share with any gold fact at all (the
ceiling: no window). Questions without a gold fact in the layout count in the denominator of every column. TimeR4's rewrite
gives no date for before_after questions and only a year or month for some others; the *_on_t4day_* columns compare the two
on the questions where it gives a day.
numpy only.   .venv/bin/python -I scripts/77_grounding_gold_window.py -> results/review11/grounding_gold_window.csv
"""
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.utils.io import load_json  # noqa: E402

D = ROOT / "cache" / "multitq_orig"


def period(d: str, unit: str):
    y, m, dd = int(d[:4]), int(d[5:7]), int(d[8:10])
    if unit == "day":
        return d, d
    if unit == "month":
        nxt = date(y + (m == 12), m % 12 + 1, 1)
        return f"{y:04d}-{m:02d}-01", (date.fromordinal(nxt.toordinal() - 1)).isoformat()
    return f"{y:04d}-01-01", f"{y:04d}-12-31"


def keeps(ts, typ, d):
    if not d or not isinstance(d, str) or len(d) < 10:
        return False
    if typ == "before":
        return any(t < d for t in ts)
    if typ == "after":
        return any(t > d for t in ts)
    lo, hi = period(d, typ)
    return any(lo <= t <= hi for t in ts)


def main():
    qs = {str(q["quid"]): q for q in load_json(D / "questions.json")}
    anchors = load_json(D / "anchors.json"); slots = load_json(D / "slots_rule_v2.json")
    F = dict(np.load(D / "facts.npz")); voc = load_json(D / "vocab.json")   # dict: an NpzFile re-reads an array on every access
    ents, rels, tss = voc["entities"], voc["relations"], voc["timestamps"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    by_o = defaultdict(list); by_s = defaultdict(list)
    for i, (s, o) in enumerate(zip(F["s_id"], F["o_id"])):
        by_o[int(o)].append(i); by_s[int(s)].append(i)
    rows = []
    for k, a in anchors.items():
        q = qs.get(k); sl = slots.get(k, {})
        if q is None or q.get("answer_type") != "entity" or a.get("status") != "resolved":
            continue
        slot, topic = sl.get("answer_slot"), sl.get("topic_entity")
        if slot not in ("subject", "object") or topic not in e2i:
            continue
        gold = {e2i[g] for g in q["answers"] if g in e2i}
        ti = e2i[topic]
        cand = by_o[ti] if slot == "subject" else by_s[ti]
        part = F["s_id"] if slot == "subject" else F["o_id"]
        gf = [f for f in cand if int(part[f]) in gold]
        rel = r2i.get(a.get("relation"))
        gs = [f for f in gf if int(F["r_id"][f]) == rel]
        t4 = a.get("timer4_date")
        rec = {"quid": k, "qtype": q["qtype"], "anchor_type": a["type"], "n_gold_any": len(gf), "n_gold_same": len(gs),
               "timer4_has": isinstance(t4, str) and len(t4) >= 10}
        for nm, fs in (("any", gf), ("same", gs)):
            ts = [tss[int(F["t_id"][f])] for f in fs]
            rec[f"gold_{nm}"] = bool(fs)
            rec[f"ours_{nm}"] = keeps(ts, a["type"], a.get("date"))
            rec[f"timer4_{nm}"] = keeps(ts, a["type"], a.get("timer4_date"))
        rows.append(rec)
    df = pd.DataFrame(rows)
    out = []
    for g, sub in [("all", df)] + [(f"qtype={t}", s) for t, s in df.groupby("qtype")] + \
                  [(f"anchor_type={t}", s) for t, s in df.groupby("anchor_type")]:
        r = {"group": g, "n": len(sub)}
        for nm in ("any", "same"):
            for c in ("gold", "ours", "timer4"):
                r[f"{c}_{nm}"] = sub[f"{c}_{nm}"].mean()
            has = sub[f"gold_{nm}"]
            r[f"ours_given_gold_{nm}"] = sub.loc[has, f"ours_{nm}"].mean() if has.any() else np.nan
            r[f"timer4_given_gold_{nm}"] = sub.loc[has, f"timer4_{nm}"].mean() if has.any() else np.nan
            both = has & sub["timer4_has"]          # questions where TimeR4's rewrite gives a day date (none for before_after)
            r[f"n_t4day_gold_{nm}"] = int(both.sum())
            r[f"ours_on_t4day_given_gold_{nm}"] = sub.loc[both, f"ours_{nm}"].mean() if both.any() else np.nan
            r[f"timer4_on_t4day_given_gold_{nm}"] = sub.loc[both, f"timer4_{nm}"].mean() if both.any() else np.nan
        out.append(r)
    res = pd.DataFrame(out)
    o = ROOT / "results" / "review11"; o.mkdir(parents=True, exist_ok=True)
    res.to_csv(o / "grounding_gold_window.csv", index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
