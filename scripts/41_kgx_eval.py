"""Follow-up rules for the KG lookup: lists, LLM-free Hit@1, coverage@k and paired tests against `kgp`
(results/prereg_kgx.md, registered before the first test run). New names only: lists `kgx_` / `kgx0_` + `tear_window_date`
(cache/<ds>/rerank/), result files `results/kg_group/kgx_<dataset>_*.csv`; `kg_*`, `kgp_*` and their results are read, never
written. The check that `kgx_list` with every flag off reproduces the saved `kgp_tear_window_date` is part of the run.

  .venv/bin/python -I scripts/41_kgx_eval.py <dataset>   (multitq_orig, multitq_bge, icews18, multitq_para)
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.data.multitq import stage_query  # noqa: E402
from tear.evaluation.coverage import AnswerMasks  # noqa: E402
from tear.evaluation.hits import llmfree_rows  # noqa: E402
from tear.rerank.kgx import KGIndexX, kgx_list  # noqa: E402

TAG = "rule_v2_ground_exact_anydate"
KS = [1, 5, 10, 15, 20, 30]
SETTINGS = ["tear_window_date", "kgp_tear_window_date", "kgx0_tear_window_date", "kgx_tear_window_date"]


def sig(a, b):
    a = np.asarray(a, bool); b = np.asarray(b, bool); rng = np.random.default_rng(0)
    b01 = int((~a & b).sum()); b10 = int((a & ~b).sum())
    p = math.erfc(math.sqrt(((abs(b01 - b10) - 1) ** 2 / max(1, b01 + b10)) / 2)) if b01 + b10 else 1.0
    d = b.astype(float) - a.astype(float)
    bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1) if len(d) else np.zeros(1)
    return d.mean() if len(d) else float("nan"), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, b01, b10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--no_coverage", action="store_true")
    args = ap.parse_args()
    ds = args.dataset; D = ROOT / "cache" / ds; rdir = D / "rerank"
    out = ROOT / "results" / "kg_group"
    qs = json.load(open(D / "questions.json")); slots = json.load(open(D / "slots_rule_v2.json")); anchors = json.load(open(D / "anchors.json"))
    voc = json.load(open(D / "vocab.json")); ents = voc["entities"]; rels = voc.get("relations") or voc["predicates"]; tss = voc["timestamps"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    F = np.load(D / "facts.npz"); idx = KGIndexX(F["s_id"], F["r_id"], F["o_id"], F["t_days"], len(ents), len(rels))
    femb = np.load(D / "fact_emb.npy", mmap_mode="r"); qemb = np.load(D / "q_emb.npy", mmap_mode="r")
    order = [str(x) for x in json.load(open(rdir / "question_order.json"))["question_ids"]]
    qby = {str(q["quid"]): q for q in qs}
    assert [str(q["quid"]) for q in qs] == order
    base = np.load(rdir / f"tear_window_date_{TAG}_top30_ids.npy"); kgp = np.load(rdir / f"kgp_tear_window_date_{TAG}_top30_ids.npy")

    def build(**flags):
        return np.stack([kgx_list(base[i], i, stage_query(q), slots.get(str(q["quid"])), anchors.get(str(q["quid"])), idx, femb, qemb,
                                  e2i, r2i, F, **flags) for i, q in enumerate(qs)]).astype(np.int32)

    off = build(ties=False, e1=False, e2=False, f1=False)
    assert np.array_equal(off, kgp), "kgx_list with every flag off does not reproduce the saved kgp list"
    print(ds, "kgx_list with every flag off reproduces kgp_tear_window_date exactly", flush=True)
    lists = {"tear_window_date": base, "kgp_tear_window_date": kgp, "kgx0_tear_window_date": build(ties=False),
             "kgx_tear_window_date": build()}
    for nm in ("kgx0_tear_window_date", "kgx_tear_window_date"):
        dst = rdir / f"{nm}_{TAG}_top30_ids.npy"
        assert not dst.exists() or np.array_equal(np.load(dst), lists[nm]), f"{dst} exists with other content"
        np.save(dst, lists[nm])

    hit = {}
    for s in SETTINGS:
        rows = llmfree_rows(lists[s][:, 0], order, qby, slots, F, ents, tss, s)
        hit[s] = np.array([r[4] for r in rows], bool)
    qtype = np.array([qby[k]["qtype"] for k in order]); qlabel = np.array([qby[k]["qlabel"] for k in order])
    atype = np.array([qby[k]["answer_type"] for k in order])
    changed15 = {s: np.array([not np.array_equal(lists[s][i, :15], kgp[i, :15]) for i in range(len(qs))]) for s in SETTINGS[2:]}
    groups = [("all", np.ones(len(qs), bool))] + [(t, qtype == t) for t in sorted(set(qtype))] + \
             [(f"{t} / {a}", (qtype == t) & (atype == a)) for t in sorted(set(qtype)) for a in sorted(set(atype[qtype == t]))] + \
             [(g, qlabel == g) for g in sorted(set(qlabel))] + [(g, atype == g) for g in sorted(set(atype))] + \
             [("list differs from kgp (kgx)", changed15["kgx_tear_window_date"])]
    if "paraphrase_valid" in qs[0]:
        valid = np.array([bool(qby[k]["paraphrase_valid"]) for k in order]); found = np.array([k in anchors for k in order])
        groups += [("valid paraphrases", valid), ("valid, anchor phrase found", valid & found), ("valid, no anchor phrase", valid & ~found)]
    ll = [{"dataset": ds, "setting": s, "group": g, "n": int(m.sum()), "llmfree_hit1": hit[s][m].mean() if m.any() else np.nan}
          for s in SETTINGS for g, m in groups]
    pd.DataFrame(ll).to_csv(out / f"kgx_{ds}_llmfree.csv", index=False)
    pr = []
    for b, v in [("kgp_tear_window_date", "kgx_tear_window_date"), ("kgp_tear_window_date", "kgx0_tear_window_date"),
                 ("kgx0_tear_window_date", "kgx_tear_window_date"), ("tear_window_date", "kgx_tear_window_date")]:
        for g, m in groups:
            if not m.any():
                continue
            d, lo, hi, p, gn, ls = sig(hit[b][m], hit[v][m])
            pr.append({"dataset": ds, "baseline": b, "setting": v, "group": g, "n": int(m.sum()), "base": hit[b][m].mean(),
                       "var": hit[v][m].mean(), "diff": d, "ci_low": lo, "ci_high": hi, "mcnemar_p": p, "gains": gn, "losses": ls})
    pd.DataFrame(pr).to_csv(out / f"kgx_{ds}_pairs.csv", index=False)

    pos = {k: i for i, k in enumerate(order)}
    samples = {"all questions": np.ones(len(qs), bool)}
    for fname, label in (("sample_6000.json", "reader sample (6,000)"), ("sample_stronger_reader.json", "stronger-reader sample (1,200)")):
        if (D / fname).exists():
            m = np.zeros(len(qs), bool)
            for x in json.load(open(D / fname))["quids"]:
                m[pos[str(x)]] = True
            samples[label] = m
    if ds == "icews18":
        sample = [str(x) for x in json.load(open(D / "sample_6000.json"))["quids"]]
        random.Random(2026).shuffle(sample)
        m = np.zeros(len(qs), bool)
        for x in sample[:2000]:
            m[pos[x]] = True
        samples["reader slice (first 2,000 of the shuffle)"] = m
    ch = []
    for label, m in samples.items():
        for s in SETTINGS[2:]:
            r = {"dataset": ds, "sample": label, "setting": s, "n": int(m.sum()), "top-15 list differs from kgp": int((changed15[s] & m).sum()),
                 "top-1 fact differs from kgp": int((lists[s][:, 0] != kgp[:, 0])[m].sum())}
            for t in sorted(set(qtype)):
                r[f"differs: {t}"] = int((changed15[s] & m & (qtype == t)).sum())
            ch.append(r)
    pd.DataFrame(ch).to_csv(out / f"kgx_{ds}_changed.csv", index=False)

    if not args.no_coverage:
        sm = AnswerMasks(ents, rels, tss); sizes = (len(ents), len(rels), len(tss))
        first = {s: np.full(len(qs), 99, np.int32) for s in SETTINGS}
        for i, k in enumerate(order):
            em, rm, tm = sm.union(qby[k]["answers"] if "answers" in qby[k] else [qby[k]["answer"]], sizes)
            for s in SETTINGS:
                c = lists[s][i]
                h = em[F["s_id"][c]] | em[F["o_id"][c]] | rm[F["r_id"][c]] | tm[F["t_id"][c]]
                first[s][i] = int(np.argmax(h)) if h.any() else 99
        cv = [{"dataset": ds, "setting": s, "k": kk, "group": g, "n": int(m.sum()), "coverage": float((first[s][m] < kk).mean())}
              for s in SETTINGS for kk in KS for g, m in groups]
        pd.DataFrame(cv).to_csv(out / f"kgx_{ds}_coverage.csv", index=False)
    print(pd.DataFrame(ll).query("group in ['all','after_first','before_last','before_after','equal','equal_multi','first_last','Multiple','Single','entity','time']")
          .pivot(index="group", columns="setting", values="llmfree_hit1").round(4).to_string())
    print(pd.DataFrame(ch).to_string(index=False))


if __name__ == "__main__":
    main()
