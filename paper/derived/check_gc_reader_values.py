"""Independent re-aggregation of the reader values on the group-completion lists (run from the repository root)."""
import csv, json, collections
qs = json.load(open("cache/multitq_orig/questions.json"))
cell = collections.Counter((q["qtype"], q["answer_type"]) for q in qs)
share = collections.Counter(q["qtype"] for q in qs); N = sum(share.values())
MULTI = ("equal_multi", "after_first", "before_last")
TYPES = ("equal", "before_after", "first_last", "equal_multi", "after_first", "before_last")
def f(x):
    return {"True": 1.0, "False": 0.0, "": None, "nan": None}.get(x, None) if x in ("True", "False", "", "nan") else float(x)
def load(path):
    d = collections.defaultdict(list)
    for r in csv.DictReader(open(path, encoding="utf-8")):
        d[(r["system"], r["setting"])].append(r)
    return d
P = {"6000": load("results/kg_reader/per_question_6000.csv"), "1200": load("results/kg_reader/per_question_1200.csv")}
m = lambda x: sum(x) / len(x)
def stats(rows, col="strict"):
    by = collections.defaultdict(list); bya = collections.defaultdict(list)
    for r in rows:
        v = f(r[col])
        if v is None: continue
        by[r["qtype"]].append(v); bya[(r["qtype"], r["answer_type"])].append(v)
    allv = [v for x in by.values() for v in x]
    out = {"n": len(allv), "sample": m(allv), "rw": sum(m(by[t]) * share[t] / N for t in share)}
    out["Mult_s"] = m([v for t in MULTI for v in by[t]])
    out["Mult_rw"] = sum(m(by[t]) * share[t] for t in MULTI) / sum(share[t] for t in MULTI)
    for a in ("entity", "time"):
        ts = [t for t in share if bya.get((t, a))]
        out[a + "_rw"] = sum(m(bya[(t, a)]) * cell[(t, a)] for t in ts) / sum(cell[(t, a)] for t in ts)
    out["types"] = {t: round(m(by[t]), 4) for t in TYPES}
    return out
if __name__ == "__main__":
    for panel, system, setting in (("6000","7B","tear_window"),("1200","14B","tear_window"),("6000","7B","tear_window_date"),("6000","7B","kgx0_tear_window_date"),("1200","14B","kgx0_tear_window_date"),("1200","7B","kgx0_tear_window_date"),("6000","first fact","kgx0_tear_window_date"),("1200","first fact","kgx0_tear_window_date"),("6000","7B","kgx_tear_window_date"),("6000","TimeR4","released"),("1200","TimeR4","released")):
        s = stats(P[panel][(system, setting)])
        print(panel, system, setting, "n", s["n"], "sample %.4f rw %.4f Mult_s %.4f Mult_rw %.4f entity_rw %.4f time_rw %.4f" % (s["sample"], s["rw"], s["Mult_s"], s["Mult_rw"], s["entity_rw"], s["time_rw"]), s["types"])
    for panel, system in (("6000","7B"),("1200","14B")):
        s = stats(P[panel][(system, "kgx0_tear_window_date")], "list"); print("list", panel, system, "sample %.4f rw %.4f" % (s["sample"], s["rw"]))
    def paired(panel, sa, a, sb, b, sub=None):
        A = {r["quid"]: r for r in P[panel][(sa, a)]}; B = {r["quid"]: r for r in P[panel][(sb, b)]}
        ks = [k for k in A if k in B and (sub is None or sub(A[k]))]
        g = sum(1 for k in ks if f(B[k]["strict"]) > f(A[k]["strict"])); l = sum(1 for k in ks if f(B[k]["strict"]) < f(A[k]["strict"]))
        return len(ks), round(m([f(A[k]["strict"]) for k in ks]), 4), round(m([f(B[k]["strict"]) for k in ks]), 4), g, l
    print("7B twd -> kgx0", paired("6000","7B","tear_window_date","7B","kgx0_tear_window_date"))
    print("14B twd -> kgx0", paired("1200","14B","tear_window_date","14B","kgx0_tear_window_date"))
    print("7B kgx0 -> first fact", paired("6000","7B","kgx0_tear_window_date","first fact","kgx0_tear_window_date"))
    print("7B Multiple: reader -> first fact", paired("6000","7B","kgx0_tear_window_date","first fact","kgx0_tear_window_date", lambda r: r["qlabel"]=="Multiple"))
    print("14B Multiple: reader -> first fact", paired("1200","14B","kgx0_tear_window_date","first fact","kgx0_tear_window_date", lambda r: r["qlabel"]=="Multiple"))
    print("14B all: reader -> first fact", paired("1200","14B","kgx0_tear_window_date","first fact","kgx0_tear_window_date"))
