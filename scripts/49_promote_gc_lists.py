"""TR-promote under group completion: the lists of results/prereg_promote_gc_reader.md (registered before this script
was run on the test questions). No accuracy is computed here.

New arrays only (cache/<ds>/rerank/, tag rule_v2_ground_exact_anydate):
  tear_window_promote_date        ATC (lambda1 0.8) + promote_scores over tr_rep_date + the window with the stated period
                                  (tear_window_date with TR's down-weighting replaced by the promote form)
  kgp_tear_window_promote_date    the first-stage lookup on top of it (tear.rerank.kgx.kgx_list with every flag off)
  kgx0_tear_window_promote_date   the final lookup on top of it (kgx_list(ties=False): follow-up rules, no tie rule R1)
Checks that are part of the run (the script stops when one fails):
  1. the features and the reranker reproduce the saved tear_window_date and tear_window_promote arrays exactly;
  2. tr_rep_date equals tr_rep on every question without a stated period;
  3. kgx_list on the saved tear_window_date reproduces the saved kgp_tear_window_date and kgx0_tear_window_date exactly.
An existing array with another content is never replaced.
Output: results/promote_gc/changed_<ds>.csv (how many top-15 lists and first facts differ from the list without promote,
by type, for the test set and the reader samples) and results/promote_gc/copy_plan_<ds>.csv (how many of the sampled
questions have a top-15 list identical to a list a reader has already read).

  .venv/bin/python -I scripts/49_promote_gc_lists.py [--dataset multitq_orig]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.data.candidates import CandidatePool  # noqa: E402
from tear.data.multitq import stage_query  # noqa: E402
from tear.rerank.core import rerank  # noqa: E402
from tear.rerank.features import build_features  # noqa: E402
from tear.rerank.kgx import KGIndexX, kgx_list  # noqa: E402

TAG = "rule_v2_ground_exact_anydate"
BASE_NEW = "tear_window_promote_date"
TOPK = 30
# lists the 7B reader has read on the 6,000 sample (prediction directory, list); the copy tool tries them in this order
READ_7B = [("results/kg_reader/pred", "kgx0_tear_window_date"), ("results/kg_reader/pred", "kgp_tear_window_date"),
           ("results/kg_reader/pred", "kgx_tear_window_date"), ("results/kg_reader/pred", "kgx0_hardwindow_date"),
           ("results/kg_reader/pred", "kgp_hardwindow_date"), ("results/qwen_ground_date", "tear_window_date"),
           ("results/qwen_ground_date", "hardwindow_date"), ("results/qwen_ground_promote", "tear_window_promote"),
           ("results/qwen_ground_promote", "tr_promote"), ("results/qwen_ground", "tear_window"),
           ("results/qwen_ground", "hardwindow"), ("results/qwen_ground", "none")]
READ_14B = [("results/kg_reader/pred", "kgx0_tear_window_date"), ("results/kg_reader/pred", "kgp_tear_window_date"),
            ("results/stronger_reader_date/pred", "tear_window_date"), ("results/stronger_reader_date/pred", "hardwindow_date"),
            ("results/stronger_reader/pred", "tear_window"), ("results/stronger_reader/pred", "hardwindow"),
            ("results/stronger_reader/pred", "none")]
MODEL = {"7B": "Qwen2.5-7B-Instruct-4bit", "14B": "Qwen2.5-14B-Instruct-4bit"}


def save_new(path, arr):
    if path.exists():
        assert np.array_equal(np.load(path), arr), f"{path} exists with other content"
        print("unchanged", path.name, flush=True)
    else:
        np.save(path, arr); print("saved", path.name, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="multitq_orig")
    a = ap.parse_args()
    ds = a.dataset; D = ROOT / "cache" / ds; rdir = D / "rerank"
    out = ROOT / "results" / "promote_gc"; out.mkdir(parents=True, exist_ok=True)
    pool = CandidatePool(ds, 1000)
    slots = json.load(open(D / "slots_rule_v2.json")); anchors = json.load(open(D / "anchors.json"))
    # the features of the saved lists (logs/run_date_window.sh): exact ATC match, any date granularity, parser v2, grounded
    # anchors, same-period window, stated-period window
    Fe = build_features(pool, slots, None, "any", "exact", "v2", anchors, True, True)
    order = [str(x) for x in json.load(open(rdir / "question_order.json"))["question_ids"]]
    assert [str(q["quid"]) for q in pool.qs] == order, "question order differs from the rerank arrays"

    def top(name):
        return np.take_along_axis(pool.ids, rerank(name, pool.sims, Fe)[:, :TOPK], axis=1).astype(np.int32)

    saved = lambda s: np.load(rdir / f"{s}_{TAG}_top30_ids.npy")
    # ---- check 1: saved lists reproduced
    for s in ("tear_window_date", "tear_window_promote"):
        assert np.array_equal(top(s), saved(s)), f"{s} is not reproduced"
        print(f"check 1: saved {s} reproduced exactly", flush=True)
    # ---- check 2: tr_rep_date differs from tr_rep only where a period is stated
    stated = Fe["meta"]["has_stated_period"].values.astype(bool)
    assert np.array_equal(Fe["tr_rep_date"][~stated], Fe["tr_rep"][~stated])
    rows_diff = int((Fe["tr_rep_date"] != Fe["tr_rep"]).any(1).sum())
    print(f"check 2: tr_rep_date equals tr_rep without a stated period; differs on {rows_diff} of {int(stated.sum())} "
          "questions with one", flush=True)
    base_old = saved("tear_window_date"); base_new = top(BASE_NEW)

    # ---- lookup on top (the code of scripts/41_kgx_eval.py)
    voc = json.load(open(D / "vocab.json")); ents = voc["entities"]; rels = voc.get("relations") or voc["predicates"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    F = np.load(D / "facts.npz"); idx = KGIndexX(F["s_id"], F["r_id"], F["o_id"], F["t_days"], len(ents), len(rels))
    femb = np.load(D / "fact_emb.npy", mmap_mode="r"); qemb = np.load(D / "q_emb.npy", mmap_mode="r")
    qs = pool.qs

    def build(base, **flags):
        return np.stack([kgx_list(base[i], i, stage_query(q), slots.get(str(q["quid"])), anchors.get(str(q["quid"])), idx, femb,
                                  qemb, e2i, r2i, F, **flags) for i, q in enumerate(qs)]).astype(np.int32)

    off = dict(ties=False, e1=False, e2=False, f1=False)
    # ---- check 3: the lookup code reproduces the saved lists on the saved base
    assert np.array_equal(build(base_old, **off), saved("kgp_tear_window_date")), "kgp_tear_window_date is not reproduced"
    assert np.array_equal(build(base_old, ties=False), saved("kgx0_tear_window_date")), "kgx0_tear_window_date is not reproduced"
    print("check 3: saved kgp_tear_window_date and kgx0_tear_window_date reproduced exactly", flush=True)
    new = {BASE_NEW: base_new, "kgp_" + BASE_NEW: build(base_new, **off), "kgx0_" + BASE_NEW: build(base_new, ties=False)}
    for s, arr in new.items():
        save_new(rdir / f"{s}_{TAG}_top30_ids.npy", arr)

    # ---- counts (no accuracy): changed lists by type, and what can be copied
    qtype = np.array([q["qtype"] for q in qs]); pos = {k: i for i, k in enumerate(order)}
    samples = {"all questions": np.ones(len(qs), bool)}
    for fname, label in (("sample_6000.json", "reader sample (6,000)"), ("sample_stronger_reader.json", "stronger-reader sample (1,200)")):
        m = np.zeros(len(qs), bool)
        for x in json.load(open(D / fname))["quids"]:
            m[pos[str(x)]] = True
        samples[label] = m
    ch = []
    for label, m in samples.items():
        for s, ref in ((BASE_NEW, "tear_window_date"), ("kgp_" + BASE_NEW, "kgp_tear_window_date"),
                       ("kgx0_" + BASE_NEW, "kgx0_tear_window_date"), ("kgx0_" + BASE_NEW, "kgx0_hardwindow_date")):
            r_ = saved(ref)
            d15 = (new[s][:, :15] != r_[:, :15]).any(1); d1 = new[s][:, 0] != r_[:, 0]
            set15 = np.array([set(x) != set(y) for x, y in zip(new[s][:, :15], r_[:, :15])])
            r = {"dataset": ds, "sample": label, "setting": s, "against": ref, "n": int(m.sum()),
                 "top-15 list differs": int((d15 & m).sum()), "top-15 set differs": int((set15 & m).sum()),
                 "first fact differs": int((d1 & m).sum())}
            for t in sorted(set(qtype)):
                r[f"differs: {t}"] = int((d15 & m & (qtype == t)).sum())
            ch.append(r)
    CH = pd.DataFrame(ch); CH.to_csv(out / f"changed_{ds}.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(CH.to_string(index=False), flush=True)

    plan = []
    for reader, label, srcs in (("7B", "reader sample (6,000)", READ_7B), ("14B", "stronger-reader sample (1,200)", READ_14B)):
        m = samples[label]; tgt = new["kgx0_" + BASE_NEW]
        left = m.copy(); by = {}
        for pdir, s in srcs:
            p = ROOT / pdir / f"{s}_{TAG}__{MODEL[reader]}__k15__p-v3.jsonl"
            if not p.exists():
                continue
            have = np.zeros(len(qs), bool)
            for line in open(p):
                if line.strip():
                    k = str(json.loads(line)["quid"])
                    if k in pos:
                        have[pos[k]] = True
            same = (tgt[:, :15] == saved(s)[:, :15]).all(1) & have & left
            by[s] = int(same.sum()); left &= ~same
        row = {"reader": reader, "sample": label, "n": int(m.sum()), "to read": int(left.sum())}
        for t in sorted(set(qtype)):
            row[f"to read: {t}"] = int((left & (qtype == t)).sum())
        row["copies by source"] = json.dumps({k: v for k, v in by.items() if v})
        plan.append(row)
    PL = pd.DataFrame(plan); PL.to_csv(out / f"copy_plan_{ds}.csv", index=False)
    print(PL.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
