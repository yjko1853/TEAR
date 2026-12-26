"""Post-hoc diagnosis of the registered LLM-parser test (results/prereg_review9_llm_parser.md; not registered).

For the 87 questions TEAR+GC+DR answers with the rules on the original wording but not on the paraphrase, and for the
questions the LLM parse loses on the original wording: which parse fields differ (rule vs LLM, paraphrase), with the
cause classes of paper/derived/paraphrase_gc_breakdown.py for the rule loss.
Run from tear-revision/:  .venv/bin/python -I scripts/67_llm_parser_diag.py
Output: results/llm_parser/test_mtq_diag__q14__p5.csv and a printed summary.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C, OUT = ROOT / "cache", ROOT / "results" / "llm_parser"
M, PV = "q14", "p5"


def load(p):
    return json.load(open(p, encoding="utf-8"))


def key4(slot, anc):
    a = anc or {}
    return (slot.get("answer_slot"), slot.get("topic_entity") or None, a.get("type"),
            a.get("anchor") if a.get("status") == "resolved" else None)


def main():
    rows = pd.read_csv(OUT / f"test_mtq_rows__{M}__{PV}.csv", dtype={"quid": str})
    s0, a0 = load(C / "multitq_orig" / "slots_rule_v2.json"), load(C / "multitq_orig" / "anchors.json")
    sp, ap = load(C / "multitq_para" / "slots_rule_v2.json"), load(C / "multitq_para" / "anchors.json")
    L0 = load(C / "multitq_orig" / f"llmparse_test_orig439__{M}__{PV}_fields.json")
    Lp = load(C / "multitq_para" / f"llmparse_test_para439__{M}__{PV}_fields.json")
    Pp = load(C / "multitq_para" / f"llmparse_test_para439__{M}__{PV}.json")
    P0 = load(C / "multitq_orig" / f"llmparse_test_orig439__{M}__{PV}.json")
    out = []
    for r in rows.itertuples(index=False):
        k = r.quid
        ro, rp = key4(s0[k], a0.get(k)), key4(sp[k], ap.get(k))
        lo, lp = key4(L0[k]["slot"], L0[k]["anchor"]), key4(Lp[k]["slot"], Lp[k]["anchor"])
        names = ("slot", "topic", "anchor_type", "anchor_entity")
        out.append({"quid": k, "lost_by_rules": bool(r.orig_rule and not r.para_rule),
                    "recovered_llm": bool(r.orig_rule and not r.para_rule and r.para_llm),
                    "orig_broken_by_llm": bool(r.orig_rule and not r.orig_llm),
                    "rule_para_eq_rule_orig": rp == ro, "llm_para_eq_rule_orig": lp == ro, "llm_orig_eq_rule_orig": lo == ro,
                    "llm_para_diff": ",".join(n for n, x, y in zip(names, lp, ro) if x != y),
                    "llm_orig_diff": ",".join(n for n, x, y in zip(names, lo, ro) if x != y),
                    "para_raw": Pp[k]["raw"].strip(), "orig_raw": P0[k]["raw"].strip(),
                    "para_text": Pp[k]["text"], "orig_text": P0[k]["text"]})
    df = pd.DataFrame(out)
    df.to_csv(OUT / f"test_mtq_diag__{M}__{PV}.csv", index=False)
    lost = df[df.lost_by_rules]
    print(f"lost by rules {len(lost)}; recovered by LLM {int(lost.recovered_llm.sum())}")
    print("lost: LLM paraphrase parse equals the rule parse of the original:", int(lost.llm_para_eq_rule_orig.sum()))
    print("lost, not recovered, LLM parse field differences:",
          Counter(x or "none" for x in lost[~lost.recovered_llm].llm_para_diff).most_common())
    br = df[df.orig_broken_by_llm]
    print(f"original wording broken by LLM {len(br)}; field differences:", Counter(x or "none" for x in br.llm_orig_diff).most_common())
    print("all 439: parse equals the rule parse of the original: rules on paraphrase",
          round(df.rule_para_eq_rule_orig.mean(), 3), "LLM on paraphrase", round(df.llm_para_eq_rule_orig.mean(), 3),
          "LLM on original", round(df.llm_orig_eq_rule_orig.mean(), 3))


if __name__ == "__main__":
    sys.exit(main())
