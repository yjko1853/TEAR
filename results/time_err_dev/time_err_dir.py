"""Direction check for the dev time-answer errors: is the top fact the reverse (o, r, s) of an event with the gold date?"""
import collections, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from tear.data.multitq import stage_query
from tear.evaluation.hits import read_answer_from_fact
from tear.text import exact_match
D = Path("cache/multitq_orig"); TAG = "rule_v2_ground_exact_anydate"
qs = json.load(open(D / "questions_devx.json")); qby = {str(q["quid"]): q for q in qs}
order = [str(k) for k in json.load(open(D / "rerank_devx" / "question_order.json"))["question_ids"]]
slots = json.load(open(D / "slots_rule_v2_devx.json"))
f = np.load(D / "facts.npz"); voc = json.load(open(D / "vocab.json")); E, R, T = voc["entities"], voc["relations"], voc["timestamps"]
S, Rr, O, Tt = f["s_id"], f["r_id"], f["o_id"], f["t_id"]
top = np.load(D / "rerank_devx" / f"tear_window_date_{TAG}_top30_ids.npy", mmap_mode="r")
by_triple = collections.defaultdict(list)
for fid in range(len(S)):
    by_triple[(int(S[fid]), int(Rr[fid]), int(O[fid]))].append(fid)
c = collections.Counter(); ex = []
for i, k in enumerate(order):
    q = qby[k]
    if q["answer_type"] != "time": continue
    sl = slots[k]["answer_slot"]; ids = [int(x) for x in top[i, :15]]; t1 = ids[0]
    if exact_match(read_answer_from_fact(sl, t1, f, E, T, stage_query(q)), q["answers"]): continue
    gold = [str(a) for a in q["answers"]]; g = len(gold[0])
    s, r, o = int(S[t1]), int(Rr[t1]), int(O[t1])
    dates = lambda tri: [T[int(Tt[x])] for x in by_triple.get(tri, [])]
    rev = dates((o, r, s))
    rev_hit = any(d[:g] in gold for d in rev)
    # would the reversed event's extreme (first/last) or, for equal, any date match?
    ql = q["question"].lower()
    cue = "first" if "first" in ql else ("last" if "last" in ql or "most recent" in ql else None)
    rev_ext = None
    if rev:
        rev_ext = (min(rev) if cue == "first" else max(rev) if cue == "last" else None)
    rev_fix = rev_ext is not None and rev_ext[:g] in gold
    # reversed fact present in the top 15?
    rev_in15 = any((int(S[x]), int(Rr[x]), int(O[x])) == (o, r, s) for x in ids)
    key = "reverse of top event has the gold date" if rev_hit else "not a direction error"
    c[(q["qtype"], key)] += 1
    if rev_hit:
        c[(q["qtype"], "  of which: reverse event's first/last = gold")] += rev_fix
        c[(q["qtype"], "  of which: reverse event in top 15")] += rev_in15
        if len(ex) < 12: ex.append((q["question"], f"{E[s]} | {R[r]} | {E[o]}", gold))
n_time = sum(1 for k in order if qby[k]["answer_type"] == "time")
print("time questions", n_time)
for k_, v in sorted(c.items()): print(k_, v)
for e in ex: print("-", e)
