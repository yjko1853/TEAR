"""Reader values on the final TEAR+GC+DR lists (DR also in case (iii) of group completion), review 10, post hoc.

Run from the repository root:  .venv/bin/python -I paper/derived/final_reader_values.py
Reads results/gc_cues_reader/{per_question,paired}.csv (scripts/71_gc_cues_reader.py: the readers read only
the prompts that the final lists changed; the other predictions are copied from the runs on the lists with DR in the
pool only) and re-weights entity and date answers over the cells of the test set, as derived/make_supp_dirrel_reader.py
does for Supplementary Table S50. Writes derived/final_reader_values.csv and prints the table rows of Section S32.
"""
import collections
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd

M = Path(__file__).resolve().parent.parent
T = M.parent
R = T / "results" / "gc_cues_reader"
GC, DR, FIN = "kgx0_tear_window_date", "kgx0_tear_window_date_dr", "kgxc_tear_window_date_dr"
qs = json.load(open(T / "cache" / "multitq_orig" / "questions.json"))
cell = collections.Counter((q["qtype"], q["answer_type"]) for q in qs)
share = collections.Counter(q["qtype"] for q in qs); NQ = sum(share.values())
MULTI = ("equal_multi", "after_first", "before_last")
PQ = pd.read_csv(R / "per_question.csv", dtype={"quid": str})
PQ["panel"] = PQ.panel.astype(str)


def r(x, k=3):
    return str(Decimal(repr(float(x))).quantize(Decimal(10) ** -k, ROUND_HALF_UP))


def stats(panel, system, setting, prompt, col="strict"):
    x = PQ[(PQ.panel == panel) & (PQ.system == system) & (PQ.setting == setting) & (PQ.prompt == prompt)]
    if len(x) != (6000 if panel == "6000" else 1200):
        return None
    v = x[col].map(lambda s: str(s) in ("True", "1", "1.0")).astype(float)
    by = v.groupby(x.qtype).mean(); bya = v.groupby([x.qtype, x.answer_type]).mean()
    out = {"sample": v.mean(), "rw": sum(by[t] * share[t] for t in share) / NQ,
           "mult": sum(by[t] * share[t] for t in MULTI) / sum(share[t] for t in MULTI)}
    for a in ("entity", "time"):
        ts = [t for t in share if (t, a) in bya.index]
        out[a] = sum(bya[(t, a)] * cell[(t, a)] for t in ts) / sum(cell[(t, a)] for t in ts)
    return out


rows, tex = [], []
for panel, rd in (("6000", "7B"), ("1200", "14B")):
    for sysn, s, p, label in [(rd, FIN, "v3", "top-15 list (v3)"), (rd, FIN, "heada", "head prompt"),
                              (rd, DR, "v3", "top-15 list (v3), DR in the pool only"),
                              (rd, DR, "heada", "head prompt, DR in the pool only"),
                              ("first fact", FIN, "-", "Top-ranked fact"), ("TimeR4", "released", "-", "TimeR4")]:
        a = stats(panel, sysn, s, p)
        if a is None:
            print(f"{rd} {sysn} {s} {p}: not complete")
            continue
        li = stats(panel, sysn, s, p, "list") if sysn != "first fact" else None
        rows.append({"reader": rd, "system": sysn, "setting": s, "prompt": p, **a,
                     "list_sample": li["sample"] if li else None, "list_rw": li["rw"] if li else None})
        tex.append(f"{rd} {label} & {r(a['sample'])} & {r(a['rw'])} & {r(a['mult'])} & {r(a['entity'])} & {r(a['time'])}"
                   + (f" & {r(li['sample'])} & {r(li['rw'])}" if li else " & -- & --") + "\\\\")
pd.DataFrame(rows).to_csv(M / "derived" / "final_reader_values.csv", index=False)
print("\n".join(tex))
P = pd.read_csv(R / "paired.csv")
for x in P.itertuples():
    print(f"{x.panel} {x.variant} - {x.baseline}: {x.base:.4f} -> {x.with_variant:.4f}, {x.diff:+.4f} [{x.ci_low:+.4f}, "
          f"{x.ci_high:+.4f}], p {x.mcnemar_p:.3g}, +{x.gains} -{x.losses}; rw {x.rw_diff:+.4f} [{x.rw_low:+.4f}, {x.rw_high:+.4f}]")
