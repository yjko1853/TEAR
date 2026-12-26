"""Post hoc (review 11, 2026-12-26; measurement only): wall-clock cost of DR and group completion per question, to complete
Supplementary Table S19, which timed the rules, grounding and reranking of the main setting (about 3 ms per question).

Timed on the 54,584 MultiTQ test questions (original wording, anchors grounded), one process, numpy only, after loading:
  dr_masks     tear.rerank.dirrel.dirrel_masks over the top-1000 pool (direction and relation-cue masks)
  scoring      the TEAR+GC+DR pool scores (ATC, TR, DR, window, stated period; scripts/70 scores()) and the top-30 sort
  gc           tear.rerank.kgxc.kgxc_list for every question (group completion with the relation cues)
The final lists are rebuilt and compared with the saved array (a check that the timed code is the method).
Output: results/review11/time_gc_dr.csv.  Run from the repository root:  OMP_NUM_THREADS=1 .venv/bin/python -I scripts/80_time_gc_dr.py
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.data.candidates import CandidatePool  # noqa: E402
from tear.data.multitq import stage_query  # noqa: E402
from tear.rerank.dirrel import dirrel_masks  # noqa: E402
from tear.rerank.features import build_features  # noqa: E402
from tear.rerank.kgx import KGIndexX  # noqa: E402
from tear.rerank.kgxc import kgxc_list  # noqa: E402
from tear.utils.io import load_json  # noqa: E402

TAG = "rule_v2_ground_exact_anydate"
DS = "multitq_orig"
FIN = "kgxc_tear_window_date_dr"


def main():
    spec = importlib.util.spec_from_file_location("s70", ROOT / "scripts" / "70_final_list_analyses.py")
    s70 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s70)
    D = ROOT / "cache" / DS; rdir = D / "rerank"
    slots = load_json(D / "slots_rule_v2.json"); anchors = load_json(D / "anchors.json")
    pool = CandidatePool(DS, 1000, questions_file="questions.json", suffix="")
    order = [str(x) for x in load_json(rdir / "question_order.json")["question_ids"]]
    voc = load_json(D / "vocab.json"); ents = voc["entities"]; rels = voc.get("relations") or voc["predicates"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    Fk = dict(np.load(D / "facts.npz")); idx = KGIndexX(Fk["s_id"], Fk["r_id"], Fk["o_id"], Fk["t_days"], len(ents), len(rels))
    femb = np.load(D / "fact_emb.npy"); qemb = np.load(D / "q_emb.npy")          # in memory, as a deployed system would hold them
    texts = [stage_query(q) for q in pool.qs]
    F = build_features(pool, slots, None, "any", "exact", "v2", anchors, True, True)
    n = len(order); rows = []

    t0 = time.perf_counter(); dirm, relm = dirrel_masks(pool, slots); t1 = time.perf_counter()
    rows.append({"stage": "DR masks (direction, relation cues) on the top-1000 pool", "total_s": t1 - t0, "per_question_ms": 1000 * (t1 - t0) / n})
    t0 = time.perf_counter()
    sc = s70.scores(pool.sims, F, dirm, relm)
    pre = np.take_along_axis(pool.ids, np.argsort(-sc, axis=1, kind="stable")[:, :30], axis=1).astype(np.int32)
    t1 = time.perf_counter()
    rows.append({"stage": "TEAR+GC+DR pool scores and top-30 sort", "total_s": t1 - t0, "per_question_ms": 1000 * (t1 - t0) / n})
    t0 = time.perf_counter()
    L = np.stack([kgxc_list(pre[i], i, texts[i], slots.get(order[i]), anchors.get(order[i]), idx, femb, qemb, e2i, r2i, Fk, rels)
                  for i in range(n)]).astype(np.int32)
    t1 = time.perf_counter()
    rows.append({"stage": "group completion with relation cues (KG lookups)", "total_s": t1 - t0, "per_question_ms": 1000 * (t1 - t0) / n})
    saved = np.load(rdir / f"{FIN}_{TAG}_top30_ids.npy")
    assert (L == saved).all(), "final lists not reproduced"
    out = ROOT / "results" / "review11"; out.mkdir(parents=True, exist_ok=True)
    R = pd.DataFrame(rows); R["n"] = n; R.to_csv(out / "time_gc_dr.csv", index=False)
    print(R.round(3).to_string(index=False)); print("final lists reproduced")


if __name__ == "__main__":
    main()
