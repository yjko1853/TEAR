"""Post hoc (review 11, 2026-12-26; descriptive, not registered): slot-blind ranking metrics for every row of Table 4.

The paper's main metric (LLM-free Hit@1) reads the answer off the top-ranked fact with the predicted answer slot, which
favours ATC by construction. This script adds, for each saved top-30 list of Table 4, metrics that ignore the slot:
  cov1    coverage@1: a gold answer is anywhere in the top-ranked fact (subject, relation, object or timestamp; the upper
          bound of any reader that reads one fact)
  mrr15   mean reciprocal rank of the first fact that contains a gold answer in any slot, 0 beyond rank 15
  cov15   coverage@15 (same rule; equals the Coverage@15 column of Table 4 for the pool lists)
  hit1    LLM-free exact Hit@1 (the paper's metric; a check against Table 4)
Rows: the saved lists of cache/multitq_orig/rerank (tag rule_v2_ground_exact_anydate) and the released top-15 lists of
TimeR4's fine-tuned retriever (as in scripts/30_tear_on_timer4_lists.py: unmapped ids filled with the last mapped fact).
Answer matching: tear.evaluation.coverage.AnswerMasks, as in scripts/65_review9_loo_scope.py section 3.
numpy only; saved lists are read, never written.

  .venv/bin/python -I scripts/76_slot_blind_all_rows.py   -> results/review11/slot_blind_all_rows.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.data.candidates import CandidatePool  # noqa: E402
from tear.evaluation.coverage import AnswerMasks  # noqa: E402
from tear.evaluation.hits import llmfree_rows  # noqa: E402
from tear.utils.io import load_json  # noqa: E402

TAG = "rule_v2_ground_exact_anydate"
ROWS = ["none", "timer4", "timer4_sym", "chrono", "hardwindow", "atc", "tr", "tear", "tear_window", "hardwindow_date",
        "tear_window_date", "kgx0_hardwindow_date", "kgx0_tear_window_date", "kgxc_tear_window_date_dr",
        "kgx0_tear_window_date_dr", "entsub_hardwindow_date", "entsub_chrono_date", "ce_minilm_none", "ce_minilm_hwdate",
        "ce_bge_none", "ce_bge_hwdate"]


def main():
    pool = CandidatePool("multitq_orig", 1000)
    d = pool.d
    order = [str(x) for x in load_json(d / "rerank" / "question_order.json")["question_ids"]]
    qby = {pool.key(q): q for q in pool.qs}
    slots = load_json(d / "slots_rule_v2.json")
    F = dict(np.load(d / "facts.npz")); voc = load_json(d / "vocab.json")   # dict: an NpzFile re-reads an array on every access
    ents, rels, tss = voc["entities"], voc["relations"], voc["timestamps"]
    lists = {s: np.load(d / "rerank" / f"{s}_{TAG}_top30_ids.npy") for s in ROWS}
    # released top-15 lists of TimeR4's fine-tuned retriever, in the pool's question order
    t4 = np.array([q["timer4_top15_ids"] for q in pool.qs], np.int64)
    for row in t4:
        bad = row < 0
        if bad.any():
            good = row[~bad]; row[bad] = good[-1] if len(good) else 0
    pos = {pool.key(q): i for i, q in enumerate(pool.qs)}
    lists["timer4_finetuned_top15"] = t4[[pos[k] for k in order]].astype(np.int32)
    sm = AnswerMasks(ents, rels, tss); sizes = (len(ents), len(rels), len(tss))
    first = {s: np.full(len(order), 99, np.int32) for s in lists}
    for i, k in enumerate(order):
        q = qby[k]
        em, rm, tm = sm.union(q["answers"] if "answers" in q else [q["answer"]], sizes)
        for s, L in lists.items():
            c = L[i]
            h = em[F["s_id"][c]] | em[F["o_id"][c]] | rm[F["r_id"][c]] | tm[F["t_id"][c]]
            first[s][i] = int(np.argmax(h)) if h.any() else 99
    rows = []
    for s, L in lists.items():
        f = first[s]
        r = llmfree_rows(L[:, 0], order, qby, slots, F, ents, tss, s)
        ex = pd.DataFrame(r, columns=["reranker", "qtype", "qlabel", "answer_type", "exact", "lenient"]).exact.values.astype(bool)
        rows.append({"list": s, "n": len(order), "cov1": float((f < 1).mean()),
                     "mrr15": float(np.where(f < 15, 1.0 / (f + 1), 0.0).mean()), "cov15": float((f < 15).mean()),
                     "hit1": float(ex.mean()), "cov1_minus_hit1": float((f < 1).mean() - ex.mean())})
    out = ROOT / "results" / "review11"; out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows); df.to_csv(out / "slot_blind_all_rows.csv", index=False)
    print(df.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
