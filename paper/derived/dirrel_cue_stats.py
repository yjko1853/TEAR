"""Per-cue counts of the relation-cue rule C (DR) for Supplementary Table S52 (written 2026-12-20, final-review session).

Run from the repository root:  .venv/bin/python -I paper/derived/dirrel_cue_stats.py
For each cue of tear/rerank/dirrel.py (after its drop rules, question_cues), on the MultiTQ design sample (devx, 7,200
development questions) and on the 54,584 test questions (original wording, the stage text the rules read):
  fired_dev, fired_test   questions whose main clause carries the cue
  gold_dev                of the dev questions where it fires and that have a gold fact, the share for which the cue admits
                          the relation of at least one gold fact (gold fact: a KG fact of the topic entity whose other entity is
                          a gold answer, or, for a date answer, whose date matches a gold answer at its granularity)
Direction rule D, dev: among date questions whose gold-dated facts of the topic entity name both clause entities as
participants, the number for which D calls every such fact reversed (gold-inconsistent).
Output: paper/derived/dirrel_cue_stats.csv and dirrel_dir_gold.csv. No ranking list is read; test questions are only counted.
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from tear.rerank.dirrel import CUES, EntityTokens, clause_words, direction_mask, position, question_cues  # noqa: E402

OUT = Path(__file__).resolve().parent
D = Path("cache/multitq_orig")
f = np.load(D / "facts.npz"); voc = json.load(open(D / "vocab.json"))
E, R, T = voc["entities"], voc["relations"], voc["timestamps"]
S, Rr, O, Tt = f["s_id"], f["r_id"], f["o_id"], f["t_id"]
e2i = {e: i for i, e in enumerate(E)}
by_ent = collections.defaultdict(list)
for fid in range(len(S)):
    by_ent[int(S[fid])].append(fid); by_ent[int(O[fid])].append(fid)
pred = {name: p for name, _, p in CUES}
etok = EntityTokens(E)


def field(q):
    return "query" if "query" in q else "rewrite"


def gold_facts(q, topic):
    t = e2i[topic]
    if q["answer_type"] == "time":
        gold = {str(a) for a in q["answers"]}; g = len(next(iter(gold)))
        return [x for x in by_ent[t] if T[int(Tt[x])][:g] in gold]
    gids = {e2i[a] for a in q["answers"] if a in e2i}
    return [x for x in by_ent[t] if (int(S[x]) in gids and int(O[x]) == t) or (int(O[x]) in gids and int(S[x]) == t)]


rows = collections.defaultdict(lambda: {"fired_dev": 0, "gold_n": 0, "gold_ok": 0, "fired_test": 0})
dir_n = dir_bad = 0
for split, qfile, sfile in (("dev", "questions_devx.json", "slots_rule_v2_devx.json"), ("test", "questions.json", "slots_rule_v2.json")):
    qs = json.load(open(D / qfile)); slots = json.load(open(D / sfile))
    for q in qs:
        k = str(q["quid"]); text = q[field(q)]
        cues = question_cues(text)
        for name, _ in cues:
            rows[name][f"fired_{split}"] += 1
        if split != "dev":
            continue
        topic = (slots.get(k) or {}).get("topic_entity")
        if topic not in e2i:
            continue
        gf = gold_facts(q, topic)
        if not gf:
            continue
        for name, p in cues:
            rows[name]["gold_n"] += 1
            rows[name]["gold_ok"] += any(p(R[int(Rr[x])]) for x in gf)
        if (slots.get(k) or {}).get("answer_slot") == "timestamp":
            m = direction_mask(text, S[gf], O[gf], etok)
            # a decision needs both entities of a gold fact as separate participants of the clause
            words, _ = clause_words(text)
            dec = [position(int(S[x]), words, etok) is not None and position(int(O[x]), words, etok) is not None
                   and int(S[x]) != int(O[x]) for x in gf]
            if any(dec):
                dir_n += 1
                dir_bad += bool(all(m[i] for i in range(len(gf)) if dec[i]))
order = [name for name, _, _ in CUES]
df = pd.DataFrame([{"cue": n, **rows[n], "gold_share": rows[n]["gold_ok"] / rows[n]["gold_n"] if rows[n]["gold_n"] else float("nan")}
                   for n in order])
df.to_csv(OUT / "dirrel_cue_stats.csv", index=False)
pd.DataFrame([{"dev_date_questions_with_decision": dir_n, "all_gold_facts_called_reversed": dir_bad}]).to_csv(OUT / "dirrel_dir_gold.csv", index=False)
print(df.round(3).to_string(index=False)); print("direction:", dir_n, dir_bad)
