"""Review 9 follow-up (post hoc): per-question group-completion branch (gc_case of 65_review9_loo_scope.py) on the saved
TEAR+GC+DR list, with LLM-free hits of the lists with and without group completion; writes
results/review9/gc_case_per_question.csv and prints the branch x question type table. Saved lists only; numpy only."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from tear.data.candidates import CandidatePool  # noqa: E402
from tear.data.multitq import stage_query  # noqa: E402
from tear.evaluation.hits import llmfree_rows  # noqa: E402
from tear.rerank.kgx import KGIndexX  # noqa: E402
from tear.utils.io import load_json  # noqa: E402
import importlib
m65 = importlib.import_module("65_review9_loo_scope")
TAG = m65.TAG; DS = m65.DS
D = ROOT / "cache" / DS; rdir = D / "rerank"
slots = load_json(D / "slots_rule_v2.json"); anchors = load_json(D / "anchors.json")
pool = CandidatePool(DS, 1000, questions_file="questions.json", suffix="")
order = [str(x) for x in load_json(rdir / "question_order.json")["question_ids"]]
qby = {pool.key(q): q for q in pool.qs}
voc = load_json(D / "vocab.json"); ents = voc["entities"]; rels = voc.get("relations") or voc["predicates"]; tss = voc["timestamps"]
e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
Fk = np.load(D / "facts.npz"); idx = KGIndexX(Fk["s_id"], Fk["r_id"], Fk["o_id"], Fk["t_days"], len(ents), len(rels))
femb = np.load(D / "fact_emb.npy", mmap_mode="r"); qemb = np.load(D / "q_emb.npy", mmap_mode="r")
pre = np.load(rdir / f"tear_window_date_dr_{TAG}_top30_ids.npy"); full = np.load(rdir / f"kgx0_tear_window_date_dr_{TAG}_top30_ids.npy")
cases = []
for i, q in enumerate(pool.qs):
    L, c = m65.gc_case(pre[i], i, stage_query(q), slots.get(pool.key(q)), anchors.get(pool.key(q)), idx, femb, qemb, e2i, r2i, Fk)
    assert (L == full[i]).all()
    cases.append(c)
def hits(L, nm):
    r = llmfree_rows(L[:, 0], order, qby, slots, Fk, ents, tss, nm)
    return pd.DataFrame(r, columns=["reranker", "qtype", "qlabel", "answer_type", "exact", "lenient"]).exact.values.astype(bool)
df = pd.DataFrame({"quid": order, "qtype": [q["qtype"] for q in pool.qs], "answer_type": [q["answer_type"] for q in pool.qs],
                   "case": cases, "hit_gc": hits(full, "gc"), "hit_nogc": hits(pre, "nogc"), "top1_changed": full[:, 0] != pre[:, 0]})
out = ROOT / "results" / "review9"; df.to_csv(out / "gc_case_per_question.csv", index=False)
t = df.groupby(["case", "qtype"]).agg(n=("quid", "size"), changed=("top1_changed", "sum"), hit_gc=("hit_gc", "mean"),
                                      hit_nogc=("hit_nogc", "mean"), gained=("hit_gc", lambda s: 0)).reset_index()
t["gained"] = [int(((df.case == c) & (df.qtype == qt) & df.hit_gc & ~df.hit_nogc).sum()) for c, qt in zip(t.case, t.qtype)]
t["lost"] = [int(((df.case == c) & (df.qtype == qt) & ~df.hit_gc & df.hit_nogc).sum()) for c, qt in zip(t.case, t.qtype)]
print(t.round(4).to_string(index=False))
