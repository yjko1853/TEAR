"""TR-promote under group completion: first-fact (LLM-free) Hit@1 and coverage@k on all test questions
(results/prereg_promote_gc_reader.md, run 3 and decision (L)). The functions are those of scripts/41_kgx_eval.py.

Reads the arrays written by scripts/49_promote_gc_lists.py and the saved lists without promote; writes
results/promote_gc/llmfree_<ds>.csv, pairs_<ds>.csv, coverage_<ds>.csv and prints decision (L).

  .venv/bin/python -I scripts/50_promote_gc_llmfree.py [--dataset multitq_orig]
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
from tear.evaluation.coverage import AnswerMasks  # noqa: E402
from tear.evaluation.hits import llmfree_rows  # noqa: E402

TAG = "rule_v2_ground_exact_anydate"
KS = [1, 5, 10, 15, 20, 30]
SETTINGS = ["tear_window_date", "tear_window_promote_date", "kgp_tear_window_date", "kgp_tear_window_promote_date",
            "kgx0_tear_window_date", "kgx0_tear_window_promote_date", "kgx0_hardwindow_date"]
PAIRS = [("tear_window_date", "tear_window_promote_date"), ("kgp_tear_window_date", "kgp_tear_window_promote_date"),
         ("kgx0_tear_window_date", "kgx0_tear_window_promote_date"), ("kgx0_hardwindow_date", "kgx0_tear_window_promote_date"),
         ("kgx0_hardwindow_date", "kgx0_tear_window_date")]
OLD, NEW = "kgx0_tear_window_date", "kgx0_tear_window_promote_date"


def sig(a, b):
    """b - a: mean difference, 95% bootstrap interval (10,000 draws, seed 0, in chunks), McNemar p, gains, losses."""
    a = np.asarray(a, bool); b = np.asarray(b, bool); rng = np.random.default_rng(0)
    b01 = int((~a & b).sum()); b10 = int((a & ~b).sum())
    p = math.erfc(math.sqrt(((abs(b01 - b10) - 1) ** 2 / max(1, b01 + b10)) / 2)) if b01 + b10 else 1.0
    d = b.astype(np.float32) - a.astype(np.float32); n = len(d)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), p, b01, b10
    bs = np.empty(10000); step = max(1, min(10000, 20_000_000 // n))
    for i in range(0, 10000, step):
        m = min(step, 10000 - i)
        bs[i:i + m] = d[rng.integers(0, n, (m, n))].mean(1)
    return float(d.mean()), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, b01, b10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="multitq_orig")
    a = ap.parse_args()
    ds = a.dataset; D = ROOT / "cache" / ds; rdir = D / "rerank"
    out = ROOT / "results" / "promote_gc"; out.mkdir(parents=True, exist_ok=True)
    qs = json.load(open(D / "questions.json")); slots = json.load(open(D / "slots_rule_v2.json"))
    voc = json.load(open(D / "vocab.json")); ents = voc["entities"]; rels = voc.get("relations") or voc["predicates"]; tss = voc["timestamps"]
    F = np.load(D / "facts.npz")
    order = [str(x) for x in json.load(open(rdir / "question_order.json"))["question_ids"]]
    qby = {str(q["quid"]): q for q in qs}
    assert [str(q["quid"]) for q in qs] == order
    lists = {s: np.load(rdir / f"{s}_{TAG}_top30_ids.npy") for s in SETTINGS}
    hit = {s: np.array([r[4] for r in llmfree_rows(lists[s][:, 0], order, qby, slots, F, ents, tss, s)], bool) for s in SETTINGS}
    qtype = np.array([qby[k]["qtype"] for k in order]); qlabel = np.array([qby[k]["qlabel"] for k in order])
    atype = np.array([qby[k]["answer_type"] for k in order]); pos = {k: i for i, k in enumerate(order)}
    changed = (lists[NEW][:, :15] != lists[OLD][:, :15]).any(1)
    groups = [("all", np.ones(len(qs), bool))] + [(t, qtype == t) for t in sorted(set(qtype))] + \
             [(g, qlabel == g) for g in sorted(set(qlabel))] + [(g, atype == g) for g in sorted(set(atype))] + \
             [(f"{t} / {x}", (qtype == t) & (atype == x)) for t in sorted(set(qtype)) for x in sorted(set(atype[qtype == t]))] + \
             [("top-15 list differs from the list without promote", changed)]
    for fname, label in (("sample_6000.json", "reader sample (6,000)"), ("sample_stronger_reader.json", "stronger-reader sample (1,200)")):
        m = np.zeros(len(qs), bool)
        for x in json.load(open(D / fname))["quids"]:
            m[pos[str(x)]] = True
        groups += [(label, m)] + [(f"{label}: {t}", m & (qtype == t)) for t in sorted(set(qtype))]
    ll = [{"dataset": ds, "setting": s, "group": g, "n": int(m.sum()), "llmfree_hit1": hit[s][m].mean() if m.any() else np.nan}
          for s in SETTINGS for g, m in groups]
    LL = pd.DataFrame(ll); LL.to_csv(out / f"llmfree_{ds}.csv", index=False)
    pr = []
    for b, v in PAIRS:
        for g, m in groups:
            if not m.any():
                continue
            d, lo, hi, p, gn, ls = sig(hit[b][m], hit[v][m])
            pr.append({"dataset": ds, "baseline": b, "setting": v, "group": g, "n": int(m.sum()), "base": hit[b][m].mean(),
                       "var": hit[v][m].mean(), "diff": d, "ci_low": lo, "ci_high": hi, "mcnemar_p": p, "gains": gn, "losses": ls})
    PR = pd.DataFrame(pr); PR.to_csv(out / f"pairs_{ds}.csv", index=False)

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
    pd.DataFrame(cv).to_csv(out / f"coverage_{ds}.csv", index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    main_groups = ["all"] + sorted(set(qtype)) + sorted(set(qlabel)) + sorted(set(atype))
    print(LL[LL.group.isin(main_groups)].pivot(index="group", columns="setting", values="llmfree_hit1")[SETTINGS].round(4).to_string())
    x = PR[(PR.baseline == OLD) & (PR.setting == NEW) & PR.group.isin(main_groups)]
    print(x[["group", "n", "base", "var", "diff", "ci_low", "ci_high", "mcnemar_p", "gains", "losses"]].round(4).to_string(index=False))
    need = x[x.group.isin(["all", "first_last", "after_first", "before_last"])]
    low = need[need["diff"] < -0.01]
    print("(L) first fact, %d test questions, %s - %s: %+.4f [%.4f, %.4f] -> %s" % (
        len(qs), NEW, OLD, float(x[x.group == "all"]["diff"].iloc[0]), float(x[x.group == "all"].ci_low.iloc[0]),
        float(x[x.group == "all"].ci_high.iloc[0]),
        "kept" if len(low) == 0 else "not kept (" + ", ".join(low.group) + ")"))


if __name__ == "__main__":
    main()
