"""Review 9 (post hoc): LLM-free exact Hit@1 of the two baselines of Section 4.2 that Table 4 lacked (timer4_sym =
Distance penalty, sym.; chrono = Chronological sort), from the saved top-30 lists, with groups and the paired test
against no reranking; writes results/review9/two_baselines_llmfree.csv. Coverage@15 and occupancy are the saved values
of results/multitq_orig_coverage_main_rule_v2_ground_exact_anydate.csv and ..._slot_occupancy_top15_... ."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from tear.data.multitq import stage_query  # noqa
from tear.evaluation.hits import llmfree_rows  # noqa
from tear.utils.io import load_json  # noqa
import importlib; m65 = importlib.import_module("65_review9_loo_scope")
D = ROOT / "cache" / "multitq_orig"; rdir = D / "rerank"; TAG = m65.TAG
qs = load_json(D / "questions.json"); order = [str(x) for x in load_json(rdir / "question_order.json")["question_ids"]]
def key(q): return str(q.get("quid", q.get("qid")))
qby = {key(q): q for q in qs}; assert set(order) <= set(qby)
slots = load_json(D / "slots_rule_v2.json"); voc = load_json(D / "vocab.json")
Fk = np.load(D / "facts.npz"); ents = voc["entities"]; tss = voc["timestamps"]
rows = []; H = {}
for nm in ("none", "timer4", "timer4_sym", "chrono"):
    L = np.load(rdir / f"{nm}_{TAG}_top30_ids.npy")
    df = pd.DataFrame(llmfree_rows(L[:, 0], order, qby, slots, Fk, ents, tss, nm), columns=["reranker", "qtype", "qlabel", "answer_type", "exact", "lenient"])
    H[nm] = df.exact.values.astype(bool)
    rows.append({"list": nm, "hit1": df.exact.mean(), "Multiple": df[df.qlabel == "Multiple"].exact.mean(),
                 "entity": df[df.answer_type == "entity"].exact.mean(), "time": df[df.answer_type == "time"].exact.mean()})
r = pd.DataFrame(rows)
for nm in ("timer4", "timer4_sym", "chrono"):
    d, lo, hi, p, b01, b10 = m65.sig(H["none"], H[nm]); i = r.index[r.list == nm][0]
    r.loc[i, ["diff", "ci_lo", "ci_hi", "p", "gained", "lost"]] = [d, lo, hi, p, b01, b10]
r.to_csv(ROOT / "results" / "review9" / "two_baselines_llmfree.csv", index=False); print(r.round(4).to_string(index=False))
