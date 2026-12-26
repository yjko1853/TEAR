"""Post hoc (review 11, 2026-12-26; not registered, descriptive only): why the reader answers fewer time questions than
the top-ranked fact on the final lists (TEAR+GC+DR = kgxc_tear_window_date_dr; 7B reader, head prompt, 6,000-question
sample; reader 0.732 vs first fact 0.949 on the 1,305 time questions).

For every time question whose top-ranked fact is right and whose reader answer is wrong, the reader's first answer is
compared, at the unit of the gold answer, with the dates of the facts in its prompt:
  other_fact   the date of another listed fact (for first/last: whether that fact has the same triple as the top fact,
               i.e. the reader picked another occurrence of the same event)
  not_listed   a date that no listed fact has
  no_date      no date in the answer
and, for first/last questions, whether the reader's date is the earliest (first) or latest (last) date of the whole list.
The script reads results/gc_cues_reader/{prompts.json, per_question.csv, pred/*7B*heada.jsonl}; it writes
results/review11/reader_time_errors.csv. Run from the repository root:  .venv/bin/python -I scripts/78_reader_time_errors.py
"""
import ast
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
G = ROOT / "results" / "gc_cues_reader"
FIN = "kgxc_tear_window_date_dr"
PRED = G / "pred" / f"{FIN}_rule_v2_ground_exact_anydate__Qwen2.5-7B-Instruct-4bit__k15__p-heada.jsonl"
LINE = re.compile(r"^\d+\. (.*) in (\d{4}-\d{2}-\d{2})$")
DATE = re.compile(r"\d{4}(?:-\d{2}(?:-\d{2})?)?")


def first_answer(pred):
    try:
        v = ast.literal_eval(pred)
        v = v if isinstance(v, list) else [v]
    except Exception:
        v = [pred]
    return str(v[0]) if v else ""


def main():
    recs = {r["quid"]: r for r in json.load(open(G / "prompts.json"))}
    pq = pd.read_csv(G / "per_question.csv", dtype={"quid": str})
    sel = (pq.panel == 6000) & (pq.setting == FIN)
    rd = pq[sel & (pq.system == "7B") & (pq.prompt == "heada")].set_index("quid")
    ff = pq[sel & (pq.system == "first fact")].set_index("quid")
    pred = {x["quid"]: x for x in map(json.loads, open(PRED)) if True}
    rows = []
    for k, r in rd.iterrows():
        if r.answer_type != "time":
            continue
        rec = recs[k]; p = pred[k]
        lines = [m.groups() for m in (LINE.match(l) for l in rec["prompts"][FIN]["heada"].splitlines()) if m]
        unit = len(p["answers"][0])                      # 4, 7 or 10 characters: year, month or day
        dates = [d[:unit] for _, d in lines]
        triples = [t for t, _ in lines]
        a = first_answer(p["prediction"]); m = DATE.search(a); ad = m.group(0)[:unit] if m else None
        gold = {g[:unit] for g in p["answers"]}
        if ad is None:
            kind = "no_date"
        elif ad in gold:
            kind = "right_date"                         # right after the cut (multiple answers or extra text)
        elif ad in dates:
            j = dates.index(ad)
            kind = "other_fact_same_triple" if triples[j] == triples[0] else "other_fact_other_triple"
        else:
            kind = "not_listed"
        same = sum(t == triples[0] for t in triples) if triples else 0
        qline = [l for l in rec["prompts"][FIN]["heada"].splitlines() if l.startswith("Question:")][0].lower()
        ext = (min(dates) if "first" in qline else max(dates)) if dates else None
        extreme = bool(ad is not None and kind.startswith("other_fact") and ad == ext)   # earliest / latest date of the whole list
        rows.append({"quid": k, "qtype": r.qtype, "head_prompt": rec["head_len"] > 0, "unit": {4: "year", 7: "month", 10: "day"}[unit],
                     "reader": bool(r.strict), "first_fact": bool(ff.loc[k].strict), "kind": kind,
                     "listed": len(lines), "same_triple_listed": same, "list_extreme": extreme})
    D = pd.DataFrame(rows)
    out = ROOT / "results" / "review11"; out.mkdir(parents=True, exist_ok=True)
    D.to_csv(out / "reader_time_errors.csv", index=False)
    print("time questions", len(D), "reader", round(D.reader.mean(), 4), "first fact", round(D.first_fact.mean(), 4))
    lost = D[D.first_fact & ~D.reader]
    print("first fact right, reader wrong:", len(lost))
    print(lost.groupby(["qtype", "kind"]).size().unstack(fill_value=0).to_string())
    print(lost.groupby("head_prompt").size().to_string())
    print("listed facts sharing the top fact's triple (median, lost):", lost.same_triple_listed.median())
    fl = lost[(lost.qtype == "first_last") & lost.kind.str.startswith("other_fact")]
    print("first/last, another fact's date:", len(fl), "of which the earliest / latest date of the whole list:", int(fl.list_extreme.sum()))
    print(D.groupby(["qtype", "head_prompt"])[["reader", "first_fact"]].agg(["mean", "size"]).to_string())


if __name__ == "__main__":
    main()
