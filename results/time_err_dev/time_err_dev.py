"""Where do the time-answer errors of TEAR+window + date (= TEAR+GC for time answers) come from? Development split only.

Run from tear-revision/ with .venv/bin/python. Reads the saved devx lists; no retrieval, no LLM.
For time answers kgx0_tear_window_date equals tear_window_date (group completion applies to entity answers only),
which the test tables confirm (time 0.8608 for both).
"""
import collections, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from tear.data.multitq import stage_query
from tear.evaluation.hits import answer_granularity, read_answer_from_fact
from tear.text import exact_match

D = Path("cache/multitq_orig")
TAG = "rule_v2_ground_exact_anydate"
qs = json.load(open(D / "questions_devx.json")); qby = {str(q["quid"]): q for q in qs}
order = [str(k) for k in json.load(open(D / "rerank_devx" / "question_order.json"))["question_ids"]]
slots = json.load(open(D / "slots_rule_v2_devx.json"))
anchors = json.load(open(D / "anchors_devx.json"))
f = np.load(D / "facts.npz"); voc = json.load(open(D / "vocab.json"))
E, R, T = voc["entities"], voc["relations"], voc["timestamps"]
S, Rr, O, Tt = f["s_id"], f["r_id"], f["o_id"], f["t_id"]
top = np.load(D / "rerank_devx" / f"tear_window_date_{TAG}_top30_ids.npy", mmap_mode="r")
assert len(order) == top.shape[0] == len(qs)

eidx = {e: i for i, e in enumerate(E)}
by_triple = collections.defaultdict(list)
by_ent = collections.defaultdict(list)
for fid in range(len(S)):
    by_triple[(int(S[fid]), int(Rr[fid]), int(O[fid]))].append(fid)
    by_ent[int(S[fid])].append(fid); by_ent[int(O[fid])].append(fid)

rows = []
for i, k in enumerate(order):
    q = qby[k]
    if q["answer_type"] != "time":
        continue
    sl = slots[k]["answer_slot"]; topic = slots[k].get("topic_entity")
    ids = [int(x) for x in top[i, :15]]; t1 = ids[0]
    qtext = stage_query(q)
    pred = read_answer_from_fact(sl, t1, f, E, T, qtext)
    ok = exact_match(pred, q["answers"])
    gold = [str(a) for a in q["answers"]]; g = len(gold[0])
    tri = (int(S[t1]), int(Rr[t1]), int(O[t1]))
    date1 = T[int(Tt[t1])]
    rec = {"quid": k, "qtype": q["qtype"], "ok": ok, "slot": sl, "gold": "|".join(gold), "gold_len": g,
           "pred": pred, "unit_read": answer_granularity(qtext), "n_gold": len(gold), "time_level": q.get("time_level")}
    if not ok:
        hit = lambda fid: T[int(Tt[fid])][:g] in gold
        occ = by_triple[tri]
        dates = sorted({T[int(Tt[x])][:g] for x in occ})
        tid = eidx.get(topic) if topic else None
        pair = {tri[0], tri[2]}
        same_pair_other_rel = [x for x in by_ent[tri[0]] if {int(S[x]), int(O[x])} == pair and int(Rr[x]) != tri[1] and hit(x)]
        topic_any = [x for x in by_ent[tid] if hit(x)] if tid is not None else []
        if sl != "timestamp":
            cls = "1 slot not timestamp"
        elif date1[:g] in gold:
            cls = "2 right date, unit read wrong"
        elif any(hit(x) for x in occ):
            cls = "3 right event, other occurrence"
        elif same_pair_other_rel:
            cls = "4 right pair, other relation"
        elif tid is not None and tid not in pair:
            cls = "6 top fact lacks the topic entity"
        elif topic_any:
            cls = "5 topic right, other partner or relation"
        else:
            cls = "7 no fact of the topic at the gold date"
        rec.update({"cls": cls, "gold_in_top15": any(hit(x) and tid in (int(S[x]), int(O[x])) for x in ids) if tid is not None else any(hit(x) for x in ids),
                    "n_dates_event": len(dates), "topic": topic, "top1": f"{E[tri[0]]} | {R[tri[1]]} | {E[tri[2]]} | {date1}",
                    "question": q["question"],
                    "alt_rels": "; ".join(sorted({R[int(Rr[x])] for x in same_pair_other_rel})),
                    "alt_rank": min([ids.index(x) for x in ids if x in set(same_pair_other_rel)], default=-1)})
    rows.append(rec)

df = pd.DataFrame(rows)
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("time_err_dev.csv")
df.to_csv(out, index=False)
print("time questions", len(df), "accuracy", round(df.ok.mean(), 4))
print(df.groupby("qtype").ok.agg(["size", "mean"]).round(4).to_string())
bad = df[~df.ok]
print("\nerrors by class (share of all time questions)")
t = bad.groupby(["qtype", "cls"]).size().unstack(0, fill_value=0)
t["all"] = t.sum(1); t["share_of_time_q"] = (t["all"] / len(df)).round(4)
print(t.to_string())
print("\ngold fact (topic + gold date) in top 15, among errors:", bad.gold_in_top15.mean().round(3))
print(bad.groupby("cls").gold_in_top15.mean().round(3).to_string())
print("\nclass 3: distinct dates of the top event at the gold unit:", bad[bad.cls.str.startswith("3")].n_dates_event.describe().round(1).to_dict())
print("unit read vs gold length among errors:\n", pd.crosstab(bad.unit_read, bad.gold_len).to_string())
