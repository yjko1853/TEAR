"""Extra statistics for the group-completion rows of the manuscript (written 2026-12-14, final-review session).

Run from the repository root:  .venv/bin/python -I paper/derived/group_completion_stats.py
Reads the saved top-30 lists (cache/<ds>/rerank/<setting>_rule_v2_ground_exact_anydate_top30_ids.npy); no LLM, no pool.
Outputs (paper/derived/):
  group_completion_stats.csv   per dataset and setting: LLM-free Hit@1 (all, Multiple, Single, entity, time), error
                               classes A / B / C as in error_analysis_ground.py, and the share of top-15 facts whose
                               predicted answer slot holds the topic or anchor entity (occupancy, as scripts/05_rerank.py:
                               questions with a slot and a topic; timestamp questions count 0)
  group_completion_pairs.csv   paired differences in LLM-free Hit@1 (bootstrap 10,000 draws, seed 0; exact McNemar)
The occupancy and Hit@1 of the settings that already have a table (none, tear_window, ...) are printed so that this
script can be checked against results/multitq_orig_slot_occupancy_top15_*.csv and *_llmfree_hit1_*.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, ".")
from tear.data.multitq import stage_query  # noqa: E402
from tear.evaluation.hits import read_answer_from_fact  # noqa: E402
from tear.text import exact_match, normalize  # noqa: E402

OUT = Path(__file__).resolve().parent
TAG = "rule_v2_ground_exact_anydate"
SETTINGS = {"multitq_orig": ["none", "timer4", "hardwindow", "tear_window", "hardwindow_date", "tear_window_date",
                             "kg_tear_window_date", "kgp_hardwindow_date", "kgp_tear_window_date",
                             "kgx0_tear_window_date", "kgx_tear_window_date", "kgx0_hardwindow_date"],
            "multitq_bge": ["none", "tear_window", "tear_window_date", "kg_tear_window_date", "kgp_hardwindow_date",
                            "kgp_tear_window_date", "kgx0_tear_window_date", "kgx_tear_window_date", "kgx0_hardwindow_date"]}
# kgx0 = kgp + dated constraint as KG query + first/last over the whole history (results/prereg_kgx.md, rules R2 and R3);
# kgx = kgx0 + listing-order tie rule R1 (a convention of MultiTQ's gold answers). Added 2026-12-14 20:50.
PAIRS = [("none", "kgp_tear_window_date"), ("timer4", "kgp_tear_window_date"), ("tear_window", "kgp_tear_window_date"),
         ("kgp_hardwindow_date", "kgp_tear_window_date"),
         ("none", "kgx0_tear_window_date"), ("timer4", "kgx0_tear_window_date"), ("tear_window", "kgx0_tear_window_date"),
         ("tear_window_date", "kgx0_tear_window_date"), ("kgp_tear_window_date", "kgx0_tear_window_date"),
         ("kgx0_tear_window_date", "kgx_tear_window_date"), ("tear_window_date", "kgx_tear_window_date"),
         ("none", "kgx_tear_window_date"),
         # Hard window with the final group completion (lists of build_kgx_hardwindow.py)
         ("none", "kgx0_hardwindow_date"), ("timer4", "kgx0_hardwindow_date"),
         ("kgx0_hardwindow_date", "kgx0_tear_window_date")]
stat, per = [], {}
for ds, settings in SETTINGS.items():
    d = Path("cache") / ds
    qs = json.load(open(d / "questions.json")); qby = {str(q["quid"]): q for q in qs}
    order = [str(k) for k in json.load(open(d / "rerank" / "question_order.json"))["question_ids"]]
    slots = json.load(open(d / "slots_rule_v2.json")); anchors = json.load(open(d / "anchors.json"))
    f = np.load(d / "facts.npz"); voc = json.load(open(d / "vocab.json"))
    E, R, T = voc["entities"], voc["relations"], voc["timestamps"]
    El = [e.lower() for e in E]
    En = [normalize(x) for x in E]; Rn = [normalize(x) for x in R]; Tn = [normalize(x) for x in T]
    s_id, r_id, o_id, t_id = f["s_id"], f["r_id"], f["o_id"], f["t_id"]

    def contains(fid, golds):
        els = (En[s_id[fid]], Rn[r_id[fid]], En[o_id[fid]], Tn[t_id[fid]])
        return any(g and g in e for g in golds for e in els)

    meta = pd.DataFrame([{"qtype": qby[k]["qtype"], "qlabel": qby[k]["qlabel"], "answer_type": qby[k]["answer_type"]}
                         for k in order])
    for name in settings:
        p = d / "rerank" / f"{name}_{TAG}_top30_ids.npy"
        if not p.exists():
            print("missing", p); continue
        top = np.load(p, mmap_mode="r")
        ok = np.zeros(len(order), bool); err = np.empty(len(order), dtype="U1"); occ = np.full(len(order), np.nan)
        for i, k in enumerate(order):
            q = qby[k]; sl = slots[k]["answer_slot"]; topic = slots[k]["topic_entity"]; ids = [int(x) for x in top[i, :15]]
            ok[i] = exact_match(read_answer_from_fact(sl, ids[0], f, E, T, stage_query(q)), q["answers"])
            if not ok[i]:
                golds = [normalize(a) for a in q["answers"]]
                err[i] = "C" if contains(ids[0], golds) else ("B" if any(contains(x, golds) for x in ids) else "A")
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
        per[(ds, name)] = ok
        row = {"dataset": ds, "setting": name, "n": len(order), "hit1": ok.mean(),
               "hit1_Multiple": ok[(meta.qlabel == "Multiple").values].mean(),
               "hit1_Single": ok[(meta.qlabel == "Single").values].mean(),
               "hit1_entity": ok[(meta.answer_type == "entity").values].mean(),
               "hit1_time": ok[(meta.answer_type == "time").values].mean(),
               "err_A_not_in_top15": (err == "A").mean(), "err_B_in_top15_not_top1": (err == "B").mean(),
               "err_C_in_top1_wrong_slot_or_format": (err == "C").mean(),
               "occupancy_top15": float(np.nanmean(occ)), "n_occupancy": int(np.isfinite(occ).sum())}
        stat.append(row); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
pd.DataFrame(stat).to_csv(OUT / "group_completion_stats.csv", index=False)

rows = []
rng = np.random.default_rng(0)
for ds in SETTINGS:
    for a, b in PAIRS:
        if (ds, a) not in per or (ds, b) not in per:
            continue
        x, y = per[(ds, a)].astype(float), per[(ds, b)].astype(float); dlt = y - x; n = len(dlt)
        boot = np.array([dlt[rng.integers(0, n, n)].mean() for _ in range(10000)])
        g, l = int((dlt > 0).sum()), int((dlt < 0).sum())
        rows.append({"dataset": ds, "baseline": a, "setting": b, "n": n, "base": x.mean(), "var": y.mean(),
                     "diff": dlt.mean(), "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
                     "gains": g, "losses": l, "mcnemar_p": binomtest(g, g + l, 0.5).pvalue if g + l else 1.0})
pp = pd.DataFrame(rows); pp.to_csv(OUT / "group_completion_pairs.csv", index=False)
print(pp.round(4).to_string(index=False))
