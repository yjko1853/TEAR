"""Review 9 (post hoc, 2026-12-25): how often each answer-slot rule of Supplementary Table S1 decides, per question type,
on the MultiTQ test questions in the original wording. The rule id mirrors tear.labeling.rules.rule_slot_fixes (v2) and
is checked to reproduce rule_slot on every question. Writes results/review9/slot_rule_usage.csv.
  .venv/bin/python -I scripts/65d_review9_slot_rule_usage.py
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.labeling import rules as R  # noqa: E402
from tear.utils.io import load_json  # noqa: E402


def rule_id(q):
    m = R.main_clause(q, "v2")
    if R.TIME_START.match(m) or R.TIME_TELL.match(m):
        return 1, "timestamp"
    if R.SUFFER_V2.search(m) and not R.CAUSATIVE_SUFFER_V2.search(m):
        return 2, "object"
    if R.MODAL_SUBJ.match(m):
        return 3, "subject"
    if R.PASSIVE.match(m):
        return 4, "object"
    if R.REL_CL_PREP_V2.match(m):
        return 5, "object"
    rc = R.REL_CL.match(m)
    if rc:
        rest = rc.group(5)
        if re.match(r'(to|that was|that were|which was|who was)\b', rest, re.I):
            return 6, "subject"
        if re.match(r'((that|which|whom)\s+)?([A-Z]|the\b|his\b|her\b|its\b|their\b)', rest):
            return 7, "object"
    if R.PREP_WH_V2.match(m) or R.OBJ_AUX_V2.match(m):
        return 8, "object"
    return 9, "subject"


qs = load_json(ROOT / "cache" / "multitq_orig" / "questions.json")
rows = []
for q in qs:
    rid, slot = rule_id(q["question"])
    assert slot == R.rule_slot(q["question"], "v2"), q["question"]
    rows.append({"qtype": q.get("qtype"), "answer_type": q.get("answer_type"), "rule": rid, "slot": slot})
d = pd.DataFrame(rows)
t = pd.crosstab(d.rule, d.qtype, margins=True)
t.to_csv(ROOT / "results" / "review9" / "slot_rule_usage.csv")
print(len(d), "questions; rule ids reproduce rule_slot on all of them")
print(t.to_string())
print((pd.crosstab(d.rule, d.qtype, normalize="columns") * 100).round(1).to_string())
