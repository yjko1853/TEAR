"""Post hoc diagnostic for the Temp-R1 insertion experiment (NOT preregistered; written after the results were seen).

Question: when TEAR reorders the 1,000-candidate pool of each search call with the labels of the ORIGINAL question,
does the fact that the agent's sub-query asks for (the reference event of an "after X / before X / same day as X"
question) still reach the 30 facts shown to the agent?

For every question and arm it reads the logged search calls (`ids` = the 30 facts shown, `base_ids` = the retriever's
own top 30 for the same query) and writes, per question:

  first_top1_kept     the retriever's top-1 fact of the first call is among the 30 shown
  first_overlap       share of the retriever's top 30 of the first call that is among the 30 shown
  anchor_in_base      (questions with a grounded anchor) a fact naming the anchor entity with the anchor relation
                      and the anchor date is in the retriever's top 30 of some call
  anchor_shown        the same fact is among the 30 shown in some call
  stated_year         (questions without a grounded anchor that write exactly one four-digit year) that year
  first_in_year       share of the 30 facts shown by the first call that are dated in that year
  answered, cap_hit, correct (exact match as in script 37)

The anchor entity, relation and date are the ones TEAR's own grounding step produced (`anchors.json`); they are not
gold annotations. Output: `<out_dir>/posthoc_anchor_per_question.csv`, `<out_dir>/posthoc_anchor.csv` (by arm and
question type) and `<out_dir>/posthoc_by_constraint.csv` (paired with the baseline, by the form of the time constraint).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.text import exact_match  # noqa: E402

CACHE = ROOT / "cache"


def us(s: str) -> str:
    return s.replace(" ", "_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", default="results/plugin_strong_system/pred")
    ap.add_argument("--out_dir", default="results/plugin_strong_system")
    ap.add_argument("--arms", default="none,tear_window,tear_window_top30")
    args = ap.parse_args()
    pred_dir, out_dir = ROOT / args.pred_dir, ROOT / args.out_dir
    contents = json.load(open(CACHE / "temp_r1" / "corpus_contents.json"))
    anchors = json.load(open(CACHE / "multitq_orig" / "anchors.json"))

    def is_anchor_fact(fid: int, an: dict) -> bool:
        t = contents[fid]
        return us(an["anchor"]) in t and us(an["relation"]) in t and t.rstrip().endswith(an["date"])

    rows = []
    for arm in args.arms.split(","):
        for line in open(pred_dir / f"{arm}.jsonl"):
            r = json.loads(line)
            an = anchors.get(r["quid"])
            grounded = bool(an and an.get("status") == "resolved" and an.get("date") and an.get("anchor"))
            s = r["searches"]
            pred = r["prediction"] or ""
            row = {"quid": r["quid"], "arm": arm, "qtype": r["qtype"], "grounded_anchor": grounded,
                   "anchor_type": an.get("type") if an else None,
                   "n_searches": len(s),
                   "answered": bool(pred),
                   "cap_hit": any(t.get("cap") for t in r["turns"]),
                   "correct": bool(exact_match(pred.replace("_", " "), r["answers"]))}
            if s:
                shown, base = set(s[0]["ids"]), s[0]["base_ids"]
                row["first_top1_kept"] = base[0] in shown
                row["first_overlap"] = len(shown & set(base)) / len(base)
            years = re.findall(r"\b(?:19|20)\d\d\b", r["question"])
            if not grounded and len(years) == 1:
                row["stated_year"] = years[0]
                if s:
                    row["first_in_year"] = sum(contents[i].rstrip()[-10:-6] == years[0] for i in s[0]["ids"]) / len(s[0]["ids"])
            if grounded:
                row["anchor_in_base"] = any(is_anchor_fact(i, an) for c in s for i in c["base_ids"])
                row["anchor_shown"] = any(is_anchor_fact(i, an) for c in s for i in c["ids"])
            rows.append(row)
    pq = pd.DataFrame(rows)
    pq.to_csv(out_dir / "posthoc_anchor_per_question.csv", index=False)

    out = []
    for (arm, qtype), g in pq.groupby(["arm", "qtype"]):
        gg = g[g["grounded_anchor"]]
        out.append({"arm": arm, "qtype": qtype, "n": len(g), "accuracy": g["correct"].mean(),
                    "answered": g["answered"].mean(), "cap_hits": int(g["cap_hit"].sum()),
                    "searches": g["n_searches"].mean(),
                    "first_top1_kept": g["first_top1_kept"].mean(), "first_overlap": g["first_overlap"].mean(),
                    "n_grounded": len(gg),
                    "anchor_in_base": gg["anchor_in_base"].mean() if len(gg) else float("nan"),
                    "anchor_shown": gg["anchor_shown"].mean() if len(gg) else float("nan"),
                    "acc_anchor_shown": gg[gg["anchor_shown"] == True]["correct"].mean() if len(gg) else float("nan"),  # noqa: E712
                    "n_anchor_shown": int((gg["anchor_shown"] == True).sum()) if len(gg) else 0,  # noqa: E712
                    "acc_anchor_not_shown": gg[gg["anchor_shown"] == False]["correct"].mean() if len(gg) else float("nan"),  # noqa: E712
                    "n_anchor_not_shown": int((gg["anchor_shown"] == False).sum()) if len(gg) else 0})  # noqa: E712
    df = pd.DataFrame(out).round(4)
    df.to_csv(out_dir / "posthoc_anchor.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False))

    # ---- paired with the baseline, by the form of the time constraint
    def form(r) -> str:
        if r["grounded_anchor"] and r["anchor_type"] in ("before", "after"):
            return "reference event, before/after"
        if r["grounded_anchor"]:
            return "reference event, same day/month/year"
        return {"before_after": "stated date, before/after", "equal_multi": "stated period with first/last",
                "equal": "stated date or none (equal)", "first_last": "first/last, no date (first_last)"}.get(
                    r["qtype"], "other (no grounded anchor)")
    base = pq[pq.arm == "none"].set_index("quid")
    base = base.assign(form=base.apply(form, axis=1))
    out2 = []
    for arm in [a for a in args.arms.split(",") if a != "none"]:
        cur = pq[pq.arm == arm].set_index("quid").reindex(base.index)
        for f, g in base.groupby("form"):
            c = cur.loc[g.index]
            out2.append({"arm": arm, "form": f, "n": len(g), "base": g["correct"].mean(), "with_arm": c["correct"].mean(),
                         "diff": c["correct"].mean() - g["correct"].mean(),
                         "gains": int((c["correct"] & ~g["correct"]).sum()),
                         "losses": int((~c["correct"] & g["correct"]).sum()),
                         "base_answered": g["answered"].mean(), "arm_answered": c["answered"].mean(),
                         "base_cap_hits": int(g["cap_hit"].sum()), "arm_cap_hits": int(c["cap_hit"].sum()),
                         "base_first_in_year": g["first_in_year"].mean(), "arm_first_in_year": c["first_in_year"].mean(),
                         "base_anchor_shown": g["anchor_shown"].mean(), "arm_anchor_shown": c["anchor_shown"].mean()})
    df2 = pd.DataFrame(out2).round(4)
    df2.to_csv(out_dir / "posthoc_by_constraint.csv", index=False)
    print(df2.to_string(index=False))


if __name__ == "__main__":
    main()
