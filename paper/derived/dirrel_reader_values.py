"""Reader values of experiment 7 (readers on the TEAR+GC+DR lists) for the manuscript, re-aggregated independently of
scripts/57_dirrel_reader.py score with the re-weighting of derived/check_gc_reader_values.py (types to the test shares;
entity and time over the (type, answer type) cells of the test set). Run from the repository root:

  python3 paper/derived/dirrel_reader_values.py

Reads results/dirrel_reader/per_question.csv; prints one line per (panel, system, list, prompt) and paired counts.
"""
import collections
import csv
import json

qs = json.load(open("cache/multitq_orig/questions.json"))
cell = collections.Counter((q["qtype"], q["answer_type"]) for q in qs)
share = collections.Counter(q["qtype"] for q in qs); N = sum(share.values())
MULTI = ("equal_multi", "after_first", "before_last")
TYPES = ("equal", "before_after", "first_last", "equal_multi", "after_first", "before_last")
m = lambda x: sum(x) / len(x)
f = lambda x: 1.0 if x == "True" else 0.0

rows = collections.defaultdict(list)
for r in csv.DictReader(open("results/dirrel_reader/per_question.csv", encoding="utf-8")):
    rows[(r["panel"], r["system"], r["setting"], r["prompt"])].append(r)


def stats(rs, col="strict"):
    by = collections.defaultdict(list); bya = collections.defaultdict(list)
    for r in rs:
        v = f(r[col]); by[r["qtype"]].append(v); bya[(r["qtype"], r["answer_type"])].append(v)
    allv = [v for x in by.values() for v in x]
    out = {"n": len(allv), "sample": m(allv), "rw": sum(m(by[t]) * share[t] / N for t in share)}
    out["Mult_rw"] = sum(m(by[t]) * share[t] for t in MULTI) / sum(share[t] for t in MULTI)
    for a in ("entity", "time"):
        ts = [t for t in share if bya.get((t, a))]
        out[a + "_rw"] = sum(m(bya[(t, a)]) * cell[(t, a)] for t in ts) / sum(cell[(t, a)] for t in ts)
    out["types"] = {t: round(m(by[t]), 4) for t in TYPES}
    return out


if __name__ == "__main__":
    for key in sorted(rows):
        s = stats(rows[key])
        print(*key, "n", s["n"], "sample %.4f rw %.4f Mult_rw %.4f entity_rw %.4f time_rw %.4f" %
              (s["sample"], s["rw"], s["Mult_rw"], s["entity_rw"], s["time_rw"]), s["types"])
        if key[1] in ("7B", "14B", "TimeR4"):
            sl = stats(rows[key], "list"); print("   list rule: sample %.4f rw %.4f" % (sl["sample"], sl["rw"]))
    for panel, rd in (("6000", "7B"), ("1200", "14B")):
        for prompt in ("heada", "v3"):
            a = {r["quid"]: f(r["strict"]) for r in rows.get((panel, rd, "kgx0_tear_window_date", prompt), [])}
            b = {r["quid"]: f(r["strict"]) for r in rows.get((panel, rd, "kgx0_tear_window_date_dr", prompt), [])}
            if a and b:
                print(panel, rd, prompt, "TEAR+GC -> TEAR+GC+DR: gains", sum(b[k] > a[k] for k in a),
                      "losses", sum(b[k] < a[k] for k in a), "sample %.4f -> %.4f" % (m(list(a.values())), m(list(b.values()))))
