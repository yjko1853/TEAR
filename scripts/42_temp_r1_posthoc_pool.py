"""Post hoc diagnostic for the Temp-R1 insertion experiment (NOT preregistered; written after the results were seen).

For the first search call of every question in the `tear_window` arm (the query text is logged) it recomputes the
retriever's top 1,000 and TEAR's features and writes, per question:

  sim_1, sim_30, sim_1000    e5 similarity of the retriever's rank 1, 30 and 1,000
  n_atc, n_tr, n_out_window  candidates of the pool penalised by ATC, by TR (not a group representative), outside the window
  n_clean                    candidates with no penalty at all
  shown_median_rank          median retriever rank (1-based) of the 30 facts TEAR's order puts first
  shown_in_top30/100         share of those 30 that the retriever ranks within its top 30 / 100
  reproduces_log             the recomputed top 30 equals the list logged during the run (sanity check)
and, for questions that write one four-digit year and have no grounded anchor ("stated year"):
  gy_pool                    pool facts dated in that year whose subject or object is a gold answer ("gold-year facts")
  gy_base30, gy_tear30       gold-year facts in the retriever's top 30 / in TEAR's top 30
  gy_tr, gy_atc              gold-year facts penalised by TR / by ATC

Output: `<out_dir>/posthoc_pool_first_call.csv` and `<out_dir>/posthoc_pool_summary.csv`.
Run: .venv/bin/python -I scripts/42_temp_r1_posthoc_pool.py   (torch; no MLX job at the same time)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = sys.stdout
spec = importlib.util.spec_from_file_location("srv", ROOT / "scripts" / "35_temp_r1_retrieval_server.py")
srv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(srv)          # redirects sys.stdout to stderr; OUT keeps the real one
sys.stdout = OUT

from tear.rerank.core import rerank  # noqa: E402
from tear.rerank.features import build_features  # noqa: E402


def norm(s: str) -> str:
    return s.replace("_", " ").strip().lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="results/plugin_strong_system/pred/tear_window.jsonl")
    ap.add_argument("--out_dir", default="results/plugin_strong_system")
    args = ap.parse_args()
    S = srv.Service()
    T = S.table
    rows = []
    for line in open(ROOT / args.pred):
        r = json.loads(line)
        if not r["searches"]:
            continue
        c = r["searches"][0]
        ids, sims = S.top(c["query"], srv.POOL_N)
        q = T.qby[str(r["quid"])]
        F = build_features(T.view(q, ids), S.slots, anchors=S.anchors, **srv.MAIN)
        perm = rerank("tear_window", sims[None, :], F, srv.LAM, srv.LAM)[0]
        top = perm[:30]
        m = F["meta"].iloc[0]
        atc, tr = F["atc"][0], (F["tr"][0] if m["tr_fired"] else np.zeros(len(ids), bool))
        outw = ~F["window"][0] if m["has_window"] else np.zeros(len(ids), bool)
        row = {"quid": r["quid"], "qtype": r["qtype"], "n_pool": len(ids),
               "sim_1": float(sims[0]), "sim_30": float(sims[29]), "sim_1000": float(sims[-1]),
               "tr_fired": bool(m["tr_fired"]), "has_window": bool(m["has_window"]),
               "n_atc": int(atc.sum()), "n_tr": int(tr.sum()), "n_out_window": int(outw.sum()),
               "n_clean": int((~atc & ~tr & ~outw).sum()),
               "shown_median_rank": float(np.median(top) + 1), "shown_in_top30": float((top < 30).mean()),
               "shown_in_top100": float((top < 100).mean()),
               "reproduces_log": [int(i) for i in ids[top]] == c["ids"]}
        an = S.anchors.get(str(r["quid"]))
        grounded = bool(an and an.get("status") == "resolved" and an.get("date") and an.get("anchor"))
        years = re.findall(r"\b(?:19|20)\d\d\b", r["question"])
        if not grounded and len(years) == 1:
            gold = {norm(a) for a in r["answers"]}
            is_gy = np.array([S.contents[int(i)].rstrip()[-10:-6] == years[0]
                              and (norm(T.ents[T.s[int(i)]]) in gold or norm(T.ents[T.o[int(i)]]) in gold) for i in ids])
            row.update(stated_year=years[0], gy_pool=int(is_gy.sum()), gy_base30=int(is_gy[:30].sum()),
                       gy_tear30=int(is_gy[top].sum()), gy_tr=int((is_gy & tr).sum()), gy_atc=int((is_gy & atc).sum()))
        rows.append(row)
    df = pd.DataFrame(rows)
    out_dir = ROOT / args.out_dir
    df.to_csv(out_dir / "posthoc_pool_first_call.csv", index=False)

    def summ(g: pd.DataFrame) -> dict:
        d = {"n": len(g), "sim_1": g.sim_1.mean(), "sim_30": g.sim_30.mean(), "sim_1000": g.sim_1000.mean(),
             "n_atc": g.n_atc.mean(), "n_tr": g.n_tr.mean(), "n_out_window": g.n_out_window.mean(),
             "n_clean": g.n_clean.mean(), "shown_median_rank": g.shown_median_rank.median(),
             "shown_in_top30": g.shown_in_top30.mean(), "shown_in_top100": g.shown_in_top100.mean(),
             "reproduces_log": g.reproduces_log.mean()}
        y = g[g.get("gy_pool").notna()] if "gy_pool" in g else g.iloc[:0]
        d.update(n_stated_year=len(y),
                 q_gy_in_base30=int((y.gy_base30 > 0).sum()) if len(y) else 0,
                 q_gy_in_tear30=int((y.gy_tear30 > 0).sum()) if len(y) else 0,
                 q_gy_all_tr=int(((y.gy_pool > 0) & (y.gy_tr == y.gy_pool)).sum()) if len(y) else 0,
                 q_gy_any_tr=int((y.gy_tr > 0).sum()) if len(y) else 0,
                 q_gy_any_atc=int((y.gy_atc > 0).sum()) if len(y) else 0)
        return d
    out = [dict(group="all", **summ(df))] + [dict(group=t, **summ(g)) for t, g in df.groupby("qtype")]
    sm = pd.DataFrame(out).round(4)
    sm.to_csv(out_dir / "posthoc_pool_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(sm.to_string(index=False))


if __name__ == "__main__":
    main()
