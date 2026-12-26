"""Values of the TEAR+GC+DR row of the main results table (written 2026-12-22, review revision).

Run from the repository root:  .venv/bin/python -I paper/derived/dr_main_row.py
Reads the saved top-30 lists of the registered DR run (results/prereg_dirrel.md); no LLM, no pool. The rules are those of
group_completion_stats.py (occupancy: share of top-15 facts whose predicted answer slot holds the topic or anchor entity,
questions with a slot and a topic, timestamp questions count 0) and dirrel_stats.py (coverage@15: a normalised gold
answer string in any element of a top-15 fact). kgx0_tear_window_date (TEAR+GC) is computed as a check: it must give
occupancy 0.0388, coverage@15 0.9464 and Multiple coverage@15 0.8642 (Table tab:main).
Added 2026-12-22 23:35: the two topic-entity subgraph baselines (B1 of results/prereg_review_baselines.md,
scripts/58_entity_subgraph_baseline.py) and hardwindow_date, recomputed here as a check on results/entity_subgraph/.
Added 2026-12-24: the cross-encoder lists of B3 (results/prereg_review3_ce_quant.md, scripts/60_cross_encoder_baseline.py)
when they exist.
Output: paper/derived/dr_main_row.csv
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
d = Path("cache") / "multitq_orig"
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


def contains(fid, golds):
    els = (En[s_id[fid]], Rn[r_id[fid]], En[o_id[fid]], Tn[t_id[fid]])
    return any(g and g in e for g in golds for e in els)


rows, hits = [], {}
B3 = [x for x in ("ce_minilm_none", "ce_minilm_hwdate", "ce_bge_none", "ce_bge_hwdate")
      if (d / "rerank" / f"{x}_{TAG}_top30_ids.npy").exists()]       # B3 of results/prereg_review3_ce_quant.md, when run
for name in ["none", "kgx0_tear_window_date", "kgx0_tear_window_date_dr", "hardwindow_date", "entsub_hardwindow_date",
             "entsub_chrono_date"] + B3:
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
    rows.append({"setting": name, "n": len(order), "coverage15": cov.mean(), "coverage15_Multiple": cov[mult].mean(),
                 "hit1": ok.mean(), "hit1_Multiple": ok[mult].mean(), "hit1_entity": ok[ent].mean(),
                 "hit1_time": ok[~ent].mean(), "occupancy_top15": float(np.nanmean(occ))})
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
dlt = hits["kgx0_tear_window_date_dr"].astype(float) - hits["none"].astype(float)
rng = np.random.default_rng(0); n = len(dlt)
boot = np.array([dlt[rng.integers(0, n, n)].mean() for _ in range(10000)])
rows.append({"setting": "delta none -> kgx0_tear_window_date_dr", "n": n, "hit1": dlt.mean(),
             "coverage15": np.percentile(boot, 2.5), "coverage15_Multiple": np.percentile(boot, 97.5)})
print("delta none -> DR", round(dlt.mean(), 4), "95% interval", round(np.percentile(boot, 2.5), 4), round(np.percentile(boot, 97.5), 4))
pd.DataFrame(rows).to_csv(OUT / "dr_main_row.csv", index=False)
