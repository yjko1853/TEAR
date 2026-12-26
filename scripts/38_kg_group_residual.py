"""Where the remaining errors of the KG lookup are (descriptive, after the registered evaluation; not used for any choice).

For the test questions of the three anchored types on which the main rule's lookup is applicable, the script classifies
the outcome of the lookup's top fact against the gold answers:
  hit, unique         the lookup has one fact at the extreme date and it names a gold answer
  hit, tie            several facts share the extreme date and the most similar one names a gold answer
  miss, tie           several facts share the date; another tied fact names a gold answer / none does
  miss, unique        one fact; the gold answer is in the valid window but not at the extreme date / not in the valid window
                      but in the group / not in the group at all (relation or topic of the reference event not right)
  empty               no valid fact: the list is unchanged
  .venv/bin/python -I scripts/38_kg_group_residual.py [dataset]   ->  results/kg_group/<dataset>_residual.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.data.multitq import stage_query  # noqa: E402
from tear.rerank.kgexec import KGIndex, lookup, question_cue, resolve_inputs  # noqa: E402
from tear.text import normalize  # noqa: E402

FINAL = dict(tie_break="similarity", no_cue_order="nearest", exclude_anchor=True)


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else "multitq_orig"
    D = ROOT / "cache" / ds
    qs = json.load(open(D / "questions.json")); slots = json.load(open(D / "slots_rule_v2.json"))
    anchors = json.load(open(D / "anchors.json")); voc = json.load(open(D / "vocab.json")); ents = voc["entities"]; rels = voc["relations"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    norm = {}
    for i, e in enumerate(ents):
        norm.setdefault(normalize(e), []).append(i)
    F = np.load(D / "facts.npz"); idx = KGIndex(F["s_id"], F["r_id"], F["o_id"], F["t_days"], len(ents), len(rels))
    femb = np.load(D / "fact_emb.npy", mmap_mode="r"); qemb = np.load(D / "q_emb.npy", mmap_mode="r")
    rows = []
    for i, q in enumerate(qs):
        if q["qtype"] not in ("after_first", "before_last", "before_after"):
            continue
        k = str(q["quid"]); inp = resolve_inputs(slots.get(k), anchors.get(k), e2i, r2i)
        if inp is None:
            rows.append({"qtype": q["qtype"], "outcome": "not applicable (no resolved anchor / slot / KG item)"}); continue
        sl, topic, rel, anc, day, op = inp
        gold = {j for a in q["answers"] for j in norm.get(normalize(a), [])}
        sims = lambda f, i=i: (femb[np.asarray(f)] @ np.asarray(qemb[i])) if len(f) else np.zeros(0)
        head = lookup(idx, sl, topic, rel, anc, day, op, question_cue(stage_query(q)), sims=sims, **FINAL)
        if len(head) == 0:
            rows.append({"qtype": q["qtype"], "outcome": "empty: no valid fact (list unchanged)"}); continue
        ent = idx.answer_entity(sl, head)
        top_hit = int(ent[0]) in gold; tie = len(head) > 1
        if top_hit:
            rows.append({"qtype": q["qtype"], "outcome": "hit, tie" if tie else "hit, unique"}); continue
        if tie and any(int(e) in gold for e in ent):
            rows.append({"qtype": q["qtype"], "outcome": "miss: a tied fact names a gold answer (tie order)"}); continue
        g = idx.group(sl, topic, rel); d = idx.td[g]; ge = idx.answer_entity(sl, g)
        valid = (d > day) if op == "after" else (d < day)
        in_valid = any(int(e) in gold for e in ge[valid]); in_group = any(int(e) in gold for e in ge)
        rows.append({"qtype": q["qtype"], "outcome": ("miss: gold in the valid window, not at the extreme date" if in_valid else
                                                     "miss: gold in the group, not in the valid window (anchor date)" if in_group else
                                                     "miss: gold not in the group (relation / topic of the reference event)")})
    df = pd.DataFrame(rows)
    tab = df.groupby(["qtype", "outcome"]).size().rename("n").reset_index()
    tab["share"] = tab.n / tab.groupby("qtype").n.transform("sum")
    tab.to_csv(ROOT / "results" / "kg_group" / f"{ds}_residual.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 80)
    print(tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
