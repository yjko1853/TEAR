"""Values of the new rows for the refinement `kgxc_tear_window_date_dr` (relation cues of DR in the date supplement of group
completion; results/prereg_gc_cues.md, registered 2026-12-25 15:38). Same rules as dr_main_row.py (occupancy:
share of top-15 facts whose predicted answer slot holds the topic or anchor entity, questions with a slot and a topic,
timestamp questions count 0; coverage@15: a normalised gold answer string in any element of a top-15 fact; exact LLM-free
Hit@1 of the top-ranked fact), for the main retriever (multitq_orig) and the second one (multitq_bge), with Single and the six
types for the group-completion table. kgx0_tear_window_date_dr is recomputed as a check: on multitq_orig it must give the values
of dr_main_row.csv (0.8467, coverage@15 0.9533, occupancy 0.0503).

Run from the repository root:  .venv/bin/python -I paper/derived/gc_cues_main_row.py
Output: paper/derived/gc_cues_main_row.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from tear.data.multitq import stage_query  # noqa: E402
from tear.evaluation.hits import read_answer_from_fact  # noqa: E402
from tear.text import exact_match, normalize  # noqa: E402

OUT = Path(__file__).resolve().parent
TAG = "rule_v2_ground_exact_anydate"
TYPES = ["equal", "before_after", "first_last", "equal_multi", "after_first", "before_last"]
rows = []
for DS in ("multitq_orig", "multitq_bge"):
    d = Path("cache") / DS
    qs = json.load(open(d / "questions.json")); qby = {str(q["quid"]): q for q in qs}
    order = [str(k) for k in json.load(open(d / "rerank" / "question_order.json"))["question_ids"]]
    slots = json.load(open(d / "slots_rule_v2.json")); anchors = json.load(open(d / "anchors.json"))
    f = np.load(d / "facts.npz"); voc = json.load(open(d / "vocab.json"))
    E, R, T = voc["entities"], voc["relations"], voc["timestamps"]
    El = [e.lower() for e in E]
    En = [normalize(x) for x in E]; Rn = [normalize(x) for x in R]; Tn = [normalize(x) for x in T]
    s_id, r_id, o_id, t_id = f["s_id"], f["r_id"], f["o_id"], f["t_id"]
    mult = np.array([qby[k]["qlabel"] == "Multiple" for k in order])
    ent = np.array([qby[k]["answer_type"] == "entity" for k in order])
    qt = np.array([qby[k]["qtype"] for k in order])

    def contains(fid, golds):
        els = (En[s_id[fid]], Rn[r_id[fid]], En[o_id[fid]], Tn[t_id[fid]])
        return any(g and g in e for g in golds for e in els)

    hits = {}
    for name in ["none", "kgx0_tear_window_date_dr", "kgxc_tear_window_date_dr"]:
        top = np.load(d / "rerank" / f"{name}_{TAG}_top30_ids.npy", mmap_mode="r")
        ok = np.zeros(len(order), bool); cov = np.zeros(len(order), bool); occ = np.full(len(order), np.nan)
        for i, k in enumerate(order):
            q = qby[k]; sl = slots[k]["answer_slot"]; topic = slots[k]["topic_entity"]; ids = [int(x) for x in top[i, :15]]
            ok[i] = exact_match(read_answer_from_fact(sl, ids[0], f, E, T, stage_query(q)), q["answers"])
            golds = [normalize(a) for a in q["answers"]]
            cov[i] = any(contains(x, golds) for x in ids)
            if sl and topic:
                names = {topic.lower()}
                anc = anchors.get(k)
                if anc and anc.get("anchor"):
                    names.add(anc["anchor"].lower())
                if sl in ("subject", "object"):
                    col = s_id if sl == "subject" else o_id
                    occ[i] = np.mean([El[col[x]] in names for x in ids])
                else:
                    occ[i] = 0.0
        hits[name] = ok
        rec = {"pool": DS, "setting": name, "n": len(order), "coverage15": cov.mean(), "coverage15_Multiple": cov[mult].mean(),
               "hit1": ok.mean(), "hit1_Multiple": ok[mult].mean(), "hit1_Single": ok[~mult].mean(), "hit1_entity": ok[ent].mean(),
               "hit1_time": ok[~ent].mean(), "occupancy_top15": float(np.nanmean(occ))}
        for t in TYPES:
            rec[f"hit1_{t}"] = ok[qt == t].mean()
        rows.append(rec)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    dlt = hits["kgxc_tear_window_date_dr"].astype(float) - hits["none"].astype(float)
    rng = np.random.default_rng(0); n = len(dlt)
    boot = np.array([dlt[rng.integers(0, n, n)].mean() for _ in range(10000)])
    rows.append({"pool": DS, "setting": "delta none -> kgxc_tear_window_date_dr", "n": n, "hit1": dlt.mean(),
                 "coverage15": np.percentile(boot, 2.5), "coverage15_Multiple": np.percentile(boot, 97.5)})
    print(DS, "delta none -> kgxc", round(dlt.mean(), 4), round(np.percentile(boot, 2.5), 4), round(np.percentile(boot, 97.5), 4))
res = pd.DataFrame(rows)
chk = res[(res.pool == "multitq_orig") & (res.setting == "kgx0_tear_window_date_dr")].iloc[0]
ref = pd.read_csv(OUT / "dr_main_row.csv").set_index("setting").loc["kgx0_tear_window_date_dr"]
for c in ("coverage15", "coverage15_Multiple", "hit1", "hit1_Multiple", "hit1_entity", "hit1_time", "occupancy_top15"):
    assert abs(chk[c] - ref[c]) < 1e-12, c
print("kgx0_tear_window_date_dr matches dr_main_row.csv")
res.to_csv(OUT / "gc_cues_main_row.csv", index=False)
