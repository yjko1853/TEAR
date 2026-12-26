"""Role-direction and relation-cue penalties (tear/rerank/dirrel.py; results/prereg_dirrel.md): lists, LLM-free exact Hit@1 and
paired tests against the registered lists. New names only: `tear_window_date_dr`, `kgx0_tear_window_date_dr` (group completion on
the new list, the TEAR+GC counterpart) and `kgx_tear_window_date_dr` (with the KG-order tie rule R1). Saved lists are read, never
written. Each run first checks that the features reproduce the saved `tear_window_date` list (and, on the test split, that group
completion reproduces the saved `kgx0_tear_window_date`), and stops otherwise. numpy only (no torch, no faiss).

  .venv/bin/python -I scripts/56_dirrel_eval.py <dataset> [--split test|devx|devy|dev]
  dataset: multitq_orig, multitq_bge, icews18, multitq_para; dev splits write nothing to cache/<ds>/rerank/
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.data.candidates import CandidatePool  # noqa: E402
from tear.data.multitq import stage_query  # noqa: E402
from tear.evaluation.hits import llmfree_rows  # noqa: E402
from tear.rerank.core import rerank  # noqa: E402
from tear.rerank.dirrel import dirrel_masks, dirrel_scores  # noqa: E402
from tear.rerank.features import build_features  # noqa: E402
from tear.rerank.kgx import KGIndexX, kgx_list  # noqa: E402
from tear.utils.io import load_json  # noqa: E402

TAG = "rule_v2_ground_exact_anydate"
SPLITS = {"test": ("questions.json", "", "slots_rule_v2.json", "anchors.json", "rerank", "q_emb.npy"),
          "devx": ("questions_devx.json", "_devx", "slots_rule_v2_devx.json", "anchors_devx.json", "rerank_devx", "q_emb_devx.npy"),
          "devy": ("questions_devy.json", "_devy", "slots_rule_v2_devy.json", "anchors_devy.json", "rerank_devy", "q_emb_devy.npy"),
          "dev": ("questions_dev.json", "_dev", "slots_rule_v2_dev.json", "anchors_dev.json", "rerank_dev", "q_emb_dev.npy")}


def sig(a, b):
    """Paired difference b - a: mean, bootstrap 95% CI (10,000 resamples, seed 0), McNemar p (continuity corrected), b01, b10."""
    a = np.asarray(a, bool); b = np.asarray(b, bool); rng = np.random.default_rng(0)
    b01 = int((~a & b).sum()); b10 = int((a & ~b).sum())
    p = math.erfc(math.sqrt(((abs(b01 - b10) - 1) ** 2 / max(1, b01 + b10)) / 2)) if b01 + b10 else 1.0
    d = b.astype(float) - a.astype(float)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, b01, b10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--split", default="test", choices=list(SPLITS))
    args = ap.parse_args()
    ds, split = args.dataset, args.split
    qfile, suffix, sfile, afile, rdir_name, qefile = SPLITS[split]
    D = ROOT / "cache" / ds; rdir = D / rdir_name
    out = ROOT / "results" / "dirrel"; out.mkdir(parents=True, exist_ok=True)
    name = f"{ds}_{split}"
    slots = load_json(D / sfile); anchors = load_json(D / afile)
    pool = CandidatePool(ds, 1000, questions_file=qfile, suffix=suffix)
    order = [str(x) for x in load_json(rdir / "question_order.json")["question_ids"]]
    assert [pool.key(q) for q in pool.qs] == order, "question order differs from the saved lists"

    F = build_features(pool, slots, None, "any", "exact", "v2", anchors, True, True)
    rep = np.take_along_axis(pool.ids, rerank("tear_window_date", pool.sims, F)[:, :30], axis=1).astype(np.int32)
    bp = rdir / f"tear_window_date_{TAG}_top30_ids.npy"
    if bp.exists():
        base = np.load(bp)
        if not (rep == base).all():
            raise SystemExit(f"features do not reproduce the saved tear_window_date list ({(rep != base).any(1).sum()} rows differ)")
        print("tear_window_date reproduced", flush=True)
    elif split != "test":       # a dev pool built before the stated-period extension (icews18 dev): computed here, not saved
        base = rep
        print("no saved tear_window_date list for this dev split; computed with the registered arguments", flush=True)
    else:
        raise SystemExit(f"missing {bp}")

    dirm, relm = dirrel_masks(pool, slots)
    sc = dirrel_scores(pool.sims, F, dirm, relm)
    dr = np.take_along_axis(pool.ids, np.argsort(-sc, axis=1, kind="stable")[:, :30], axis=1).astype(np.int32)

    voc = load_json(D / "vocab.json"); ents = voc["entities"]; rels = voc.get("relations") or voc["predicates"]; tss = voc["timestamps"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    Fk = np.load(D / "facts.npz"); idx = KGIndexX(Fk["s_id"], Fk["r_id"], Fk["o_id"], Fk["t_days"], len(ents), len(rels))
    femb = np.load(D / "fact_emb.npy", mmap_mode="r"); qemb = np.load(D / qefile, mmap_mode="r")

    def gc(lst, ties):
        return np.stack([kgx_list(lst[i], i, stage_query(q), slots.get(pool.key(q)), anchors.get(pool.key(q)), idx, femb, qemb,
                                  e2i, r2i, Fk, ties=ties) for i, q in enumerate(pool.qs)]).astype(np.int32)

    lists = {"tear_window_date": base, "tear_window_date_dr": dr}
    lists["kgx0_tear_window_date"] = gc(base, False)
    lists["kgx0_tear_window_date_dr"] = gc(dr, False)
    lists["kgx_tear_window_date"] = gc(base, True)
    lists["kgx_tear_window_date_dr"] = gc(dr, True)
    for nm in ("kgx0_tear_window_date", "kgx_tear_window_date"):
        p = rdir / f"{nm}_{TAG}_top30_ids.npy"
        if p.exists() and not (np.load(p) == lists[nm]).all():
            raise SystemExit(f"group completion does not reproduce the saved {nm}")
    print("group completion reproduced (where saved)", flush=True)
    if split == "test":
        for nm in ("tear_window_date_dr", "kgx0_tear_window_date_dr", "kgx_tear_window_date_dr"):
            p = rdir / f"{nm}_{TAG}_top30_ids.npy"
            if p.exists():
                if not (np.load(p) == lists[nm]).all():
                    raise SystemExit(f"{p} exists with other content; not overwritten")
            else:
                np.save(p, lists[nm])

    qby = {pool.key(q): q for q in pool.qs}
    hits = {}
    rows = []
    for nm, lst in lists.items():
        r = llmfree_rows(lst[:, 0], order, qby, slots, Fk, ents, tss, nm)
        df = pd.DataFrame(r, columns=["reranker", "qtype", "qlabel", "answer_type", "exact", "lenient"])
        hits[nm] = df.exact.values.astype(bool)
        rec = {"list": nm, "n": len(df), "hit1": df.exact.mean()}
        for col in ("answer_type", "qtype", "qlabel"):
            for v, g in df.groupby(col):
                rec[f"{col}={v}"] = g.exact.mean()
        for (qt, at), g in df.groupby(["qtype", "answer_type"]):
            rec[f"{qt}/{at}"] = g.exact.mean()
        rows.append(rec)
    res = pd.DataFrame(rows); res.to_csv(out / f"{name}_llmfree.csv", index=False)
    print(res.T.round(4).to_string(), flush=True)

    meta = pd.DataFrame([{"qtype": q["qtype"], "answer_type": q["answer_type"]} for q in pool.qs])
    prs = []
    for a, b in [("kgx0_tear_window_date", "kgx0_tear_window_date_dr"), ("tear_window_date", "tear_window_date_dr"),
                 ("kgx_tear_window_date", "kgx_tear_window_date_dr"), ("kgx0_tear_window_date", "kgx_tear_window_date_dr")]:
        for grp, m in [("all", np.ones(len(meta), bool)), ("time", (meta.answer_type == "time").values),
                       ("entity", (meta.answer_type == "entity").values)]:
            d, lo, hi, p, b01, b10 = sig(hits[a][m], hits[b][m])
            prs.append({"base": a, "variant": b, "group": grp, "n": int(m.sum()), "base_hit1": hits[a][m].mean(),
                        "variant_hit1": hits[b][m].mean(), "diff": d, "ci_lo": lo, "ci_hi": hi, "mcnemar_p": p,
                        "gained": b01, "lost": b10})
    pr = pd.DataFrame(prs); pr.to_csv(out / f"{name}_pairs.csv", index=False)
    print(pr.round(4).to_string(index=False), flush=True)

    ch = []
    for i, k in enumerate(order):
        if lists["kgx0_tear_window_date"][i, 0] != lists["kgx0_tear_window_date_dr"][i, 0]:
            ch.append({"quid": k, "qtype": meta.qtype[i], "answer_type": meta.answer_type[i],
                       "base_top1": int(lists["kgx0_tear_window_date"][i, 0]), "dr_top1": int(lists["kgx0_tear_window_date_dr"][i, 0]),
                       "base_ok": bool(hits["kgx0_tear_window_date"][i]), "dr_ok": bool(hits["kgx0_tear_window_date_dr"][i])})
    pd.DataFrame(ch).to_csv(out / f"{name}_changed.csv", index=False)
    st = pd.DataFrame({"answer_type": meta.answer_type, "dir_any": dirm.any(1), "rel_any": relm.any(1),
                       "dir_top15": np.take_along_axis(dirm, np.argsort(-sc, 1, kind="stable")[:, :15], 1).any(1)})
    st.groupby("answer_type").mean().to_csv(out / f"{name}_mask_rates.csv")
    print("changed top-1 (GC lists):", len(ch), flush=True)


if __name__ == "__main__":
    main()
