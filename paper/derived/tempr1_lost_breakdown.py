"""Temp-R1 insertion: what happens on the 126 questions answered only without TEAR (memo for review 8; not a project file).
Run from the repository root:  .venv/bin/python -I <this file>
Inputs: results/plugin_strong_system/{per_question.csv, posthoc_anchor_per_question.csv, pred/*.jsonl},
        cache/multitq_orig/{facts.npz, vocab.json, anchors.json, slots_rule_v2.json}
Form of the constraint = scripts/41_temp_r1_posthoc_anchor.py form(). Example rule: first lost question in
pred/question_order.json order of the form, with the reference fact shown without TEAR and not with it (form 1), and
first lost question of 'stated period with first/last' (form 2)."""
import json
from collections import Counter
import numpy as np, pandas as pd

R = "results/plugin_strong_system/"
pq = pd.read_csv(R + "per_question.csv", dtype={"quid": str})
pa = pd.read_csv(R + "posthoc_anchor_per_question.csv", dtype={"quid": str})


def form(r):
    if r["grounded_anchor"] and r["anchor_type"] in ("before", "after"):
        return "reference event, before/after"
    if r["grounded_anchor"]:
        return "reference event, same day/month/year"
    return {"before_after": "stated date, before/after", "equal_multi": "stated period with first/last",
            "equal": "stated date or none (equal)", "first_last": "first/last, no date (first_last)"}.get(r["qtype"], "other")


b = pq[pq.arm == "none"].set_index("quid"); t = pq[pq.arm == "tear_window"].set_index("quid").reindex(b.index)
pb = pa[pa.arm == "none"].set_index("quid").reindex(b.index); pt = pa[pa.arm == "tear_window"].set_index("quid").reindex(b.index)
fm = pb.apply(form, axis=1)
lost = b.index[b.em & ~t.em]; gained = b.index[~b.em & t.em]
print("lost", len(lost), "gained", len(gained))
print(Counter(fm[lost]))
for f in ("reference event, before/after", "stated period with first/last"):
    L = [q for q in lost if fm[q] == f]
    tt = t.loc[L]
    print(f"\n{f}: lost {len(L)}; with TEAR: no answer {int((~tt.answered).sum())}, invalid tags {int((~tt.valid_format).sum())}, "
          f"cap hit {int(tt.cap_hit.sum())}, answered wrong {int((tt.answered & ~tt.em).sum())}, "
          f"gold string shown {int(tt.shown_has_answer.sum())}; without TEAR gold shown {int(b.loc[L].shown_has_answer.sum())}")
    if f.startswith("reference"):
        print("  reference fact shown none/TEAR:", int(pb.loc[L].anchor_shown.sum()), int(pt.loc[L].anchor_shown.sum()))
all_t = t.loc[lost]
print(f"\nall lost {len(lost)}: no answer {int((~all_t.answered).sum())}, cap hit {int(all_t.cap_hit.sum())}, "
      f"answered wrong {int((all_t.answered & ~all_t.em).sum())}")

# examples
F = np.load("cache/multitq_orig/facts.npz"); V = json.load(open("cache/multitq_orig/vocab.json"))
anc = json.load(open("cache/multitq_orig/anchors.json")); slots = json.load(open("cache/multitq_orig/slots_rule_v2.json"))
fact = lambda i: f"{V['entities'][F['s_id'][i]]} | {V['relations'][F['r_id'][i]]} | {V['entities'][F['o_id'][i]]} | {V['timestamps'][F['t_id'][i]]}"
order = json.load(open(R + "pred/question_order.json"))
order = order["quids"] if isinstance(order, dict) else order
order = [str(x) for x in order]
recs = {}
for arm in ("none", "tear_window"):
    recs[arm] = {str(json.loads(l)["quid"]): json.loads(l) for l in open(R + f"pred/{arm}.jsonl")}
picks = []
for q in order:
    if q in lost and fm[q] == "reference event, before/after" and pb.loc[q].anchor_shown and not pt.loc[q].anchor_shown:
        picks.append(q); break
for q in order:
    if q in lost and fm[q] == "stated period with first/last":
        picks.append(q); break
for q in picks:
    print("\n=====", q, fm[q], "| anchors:", anc.get(q), "| slot:", slots.get(q))
    for arm in ("none", "tear_window"):
        r = recs[arm][q]
        print(f"--- {arm}: Q {r['question']!r} gold {r['answers']} pred {r['prediction']!r} turns {[x['action'] for x in r['turns']]} cap {[x['cap'] for x in r['turns']]}")
        for s in r["searches"]:
            print("   query:", s["query"], "| meta:", s.get("meta"))
            print("   shown top5:"); [print("     ", fact(i)) for i in s["ids"][:5]]
        print("   assistant tail:", r["assistant"][-500:].replace("\n", " / "))
