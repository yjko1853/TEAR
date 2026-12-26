"""Topic-entity subgraph baseline B1 (results/prereg_review_baselines.md, registered 2026-12-22 23:05 before this script
was written). Symbolic and LLM-free; numpy only (no torch, no faiss, no GPU).

Settings (cache/multitq_orig/rerank/<setting>_rule_v2_ground_exact_anydate_top30_ids.npy, rows in question_order.json):
  entsub_hardwindow_date  candidates = every KG fact with the topic entity as subject or object (the topic entity of the
                          rule labels, slots_rule_v2.json, resolved against the KG vocabulary as in
                          tear.rerank.kgexec.resolve_inputs; no gold annotation), ordered by the cosine of q_emb and
                          fact_emb (both unit-norm, so the inner product), with the validity window of `hardwindow_date`
                          (before/after dates of the text or the grounded anchor, same-period window, stated period) applied
                          by tear.rerank.baselines.hardwindow_scores: violating facts behind the valid ones.
  entsub_chrono_date      the same list; for a question with a first / last cue (chrono_direction) the 30 most similar
                          valid facts (fewer when fewer are valid) are sorted by date with chrono_perm (ascending for
                          first, descending for last; stable, so similarity order within a date).
Questions without a resolved topic entity keep the `hardwindow_date` list. A topic with fewer than 30 facts leaves the
rest of the 30 slots to the `hardwindow_date` list (its facts not yet placed, in order); the report also gives
coverage@15 counting the subgraph facts only.

Checks that are part of `build` (the run stops when one fails):
  1. the window and the cue direction computed here equal build_features' window_date and chrono_dir on every pool
     candidate of every question (features of logs/run_date_window.sh: exact ATC, any granularity, parser v2, grounded
     anchors, same-period window, stated-period window);
  2. hardwindow_scores with that window on the pool reproduces the saved hardwindow_date list exactly.
`report` first reproduces the stored LLM-free Hit@1 / coverage@15 of hardwindow_date, kgx0_hardwindow_date and
kgx0_tear_window_date_dr from the saved lists (scripts/41_kgx_eval.py / 50_promote_gc_llmfree.py evaluator) and stops
otherwise. Paired statistics: tear.evaluation.significance (bootstrap 10,000 resamples, seed 0; McNemar).

  .venv/bin/python -I scripts/58_entity_subgraph_baseline.py build
  .venv/bin/python -I scripts/58_entity_subgraph_baseline.py report
      -> cache/multitq_orig/rerank/entsub_{hardwindow,chrono}_date_<TAG>_top30_ids.npy,
         results/entity_subgraph/{build_stats.json, build_per_question.csv, summary.csv, paired.csv, per_question.csv}
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.data.candidates import CandidatePool  # noqa: E402
from tear.evaluation.coverage import AnswerMasks  # noqa: E402
from tear.evaluation.hits import llmfree_rows  # noqa: E402
from tear.evaluation.significance import mcnemar, paired_bootstrap  # noqa: E402
from tear.rerank.baselines import chrono_direction, chrono_perm, hardwindow_scores  # noqa: E402
from tear.rerank.core import rerank  # noqa: E402
from tear.rerank.features import build_features  # noqa: E402
from tear.rerank.tr import before_after_validity, period_validity  # noqa: E402
from tear.temporal import (date_to_days, explicit_period, explicit_same_period, extract_temporal_cue,  # noqa: E402
                           period_bounds, target_days)

DS = "multitq_orig"
TAG = "rule_v2_ground_exact_anydate"
D = ROOT / "cache" / DS
RDIR = D / "rerank"
OUT = ROOT / "results" / "entity_subgraph"
K = 30
P_CHRONO = 30
NEW = ["entsub_hardwindow_date", "entsub_chrono_date"]
COMPARE = ["hardwindow_date", "kgx0_hardwindow_date", "kgx0_tear_window_date_dr"]
REFERENCE = ["chrono"]          # the Chronological sort baseline on the pool, for context (summary only)
CHECK_CHUNK = 4000              # questions per build_features chunk in check 1
Q_CHUNK = 256                   # questions per matrix product within one topic


def lst_path(s):
    return RDIR / f"{s}_{TAG}_top30_ids.npy"


# ---------------------------------------------------------------- window and cue (mirror of build_features, MultiTQ)
def window_spec(text, anc):
    """(before/after constraints, same-period bounds, stated-period bounds) exactly as build_features reads them with
    date_granularity 'any', parser v2, anchors, equal_window=True, date_window=True."""
    tdays = target_days(text, "any", "v2")
    anc_days = date_to_days(anc["date"]) if anc and anc.get("date") else None
    if anc_days is not None and not tdays and anc["type"] in ("before", "after"):
        tdays = [(anc["type"], anc_days)]
    sp = explicit_same_period(text)
    if sp is None and anc_days is not None and anc["type"] in ("day", "month", "year"):
        sp = (anc["type"], anc_days)
    period = period_bounds(sp[1], sp[0]) if sp is not None else None
    st = explicit_period(text)
    stated = period_bounds(st[1], st[0]) if st is not None else None
    return tdays, period, stated


def window_mask(spec, dates):
    """window_date of build_features for facts with these dates (MultiTQ: point dates, no intervals)."""
    tdays, period, stated = spec
    valid = before_after_validity(tdays, dates, dates, dates, False)
    if period is not None:
        valid &= period_validity(period, dates)
    if stated is not None:
        valid &= period_validity(stated, dates)
    return valid


def top_k_stable(sc, k):
    """The first k indices of np.argsort(-sc, kind='stable') without sorting the whole array."""
    n = len(sc)
    neg = -sc
    if n <= k:
        return np.argsort(neg, kind="stable")
    kth = np.partition(neg, k - 1)[k - 1]
    cand = np.flatnonzero(neg <= kth)          # ascending index order, so the stable sort breaks ties as the full one
    return cand[np.argsort(neg[cand], kind="stable")][:k]


# ---------------------------------------------------------------- build
def build(_args):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    pool = CandidatePool(DS, 1000)
    slots = json.load(open(D / "slots_rule_v2.json")); anchors = json.load(open(D / "anchors.json"))
    order = [str(x) for x in json.load(open(RDIR / "question_order.json"))["question_ids"]]
    assert [pool.key(q) for q in pool.qs] == order, "question order differs from the saved lists"
    Q = len(order)
    texts = [q[pool.cue_field] for q in pool.qs]
    specs = [window_spec(texts[i], anchors.get(order[i])) for i in range(Q)]
    cdir = np.array([chrono_direction(extract_temporal_cue(t)) for t in texts], np.int8)
    hw_saved = np.load(lst_path("hardwindow_date"))

    # ---- checks 1 and 2 on the pool, in chunks of questions (bounded memory)
    for lo in range(0, Q, CHECK_CHUNK):
        hi = min(Q, lo + CHECK_CHUNK)
        sub = copy.copy(pool)
        sub.qs, sub.ids, sub.sims = pool.qs[lo:hi], pool.ids[lo:hi], pool.sims[lo:hi]
        Fe = build_features(sub, slots, None, "any", "exact", "v2", anchors, True, True)
        mine = np.stack([window_mask(specs[i], pool.date[pool.ids[i]]) for i in range(lo, hi)])
        if not np.array_equal(mine, Fe["window_date"]):
            bad = np.flatnonzero((mine != Fe["window_date"]).any(1)) + lo
            raise SystemExit(f"check 1 failed: window differs from build_features on {len(bad)} questions, e.g. {order[bad[0]]}")
        if not np.array_equal(cdir[lo:hi], Fe["chrono_dir"]):
            raise SystemExit("check 1 failed: cue direction differs from build_features")
        rep = np.take_along_axis(sub.ids, rerank("hardwindow_date", sub.sims, Fe)[:, :K], axis=1).astype(np.int32)
        mine_l = np.take_along_axis(sub.ids, np.argsort(-hardwindow_scores(sub.sims, mine), axis=1, kind="stable")[:, :K],
                                    axis=1).astype(np.int32)
        if not (np.array_equal(rep, hw_saved[lo:hi]) and np.array_equal(mine_l, hw_saved[lo:hi])):
            raise SystemExit(f"check 2 failed: hardwindow_date not reproduced in rows {lo}-{hi}")
        del Fe, sub
        print(f"checks 1-2 passed for questions {lo}-{hi}  ({time.time() - t0:.0f}s)", flush=True)
    print("check 1: window_date and chrono_dir equal build_features on every pool candidate", flush=True)
    print("check 2: hardwindow_date reproduced exactly from that window", flush=True)
    del pool
    t_check = time.time() - t0

    # ---- topic entity and its subgraph
    voc = json.load(open(D / "vocab.json")); ents = voc["entities"]; e2i = {e: i for i, e in enumerate(ents)}
    F = np.load(D / "facts.npz"); s_id, o_id = F["s_id"], F["o_id"]; tdays = F["t_days"].astype(np.int64)
    ord_s = np.argsort(s_id, kind="stable"); s_sorted = s_id[ord_s]
    ord_o = np.argsort(o_id, kind="stable"); o_sorted = o_id[ord_o]

    def subgraph(e):
        a = ord_s[np.searchsorted(s_sorted, e, "left"):np.searchsorted(s_sorted, e, "right")]
        b = ord_o[np.searchsorted(o_sorted, e, "left"):np.searchsorted(o_sorted, e, "right")]
        return np.union1d(a, b)                # sorted, a fact with the topic on both sides counted once

    topic = np.full(Q, -1, np.int64)
    for i, k in enumerate(order):
        t = (slots.get(k) or {}).get("topic_entity")
        if t in e2i:                           # as tear.rerank.kgexec.resolve_inputs: the rule label, in the KG vocabulary
            topic[i] = e2i[t]
    femb = np.load(D / "fact_emb.npy", mmap_mode="r"); qemb = np.load(D / "q_emb.npy", mmap_mode="r")

    out_hw = hw_saved.copy(); out_ch = hw_saved.copy()   # fallback rows stay the hardwindow_date list
    stats = {"subgraph_size": np.zeros(Q, np.int64), "n_valid": np.zeros(Q, np.int64),
             "n_sorted": np.zeros(Q, np.int64), "n_padded": np.zeros(Q, np.int64)}
    by_topic = {}
    for i in np.flatnonzero(topic >= 0):
        by_topic.setdefault(int(topic[i]), []).append(int(i))
    done = 0
    for t, qis in sorted(by_topic.items()):
        G = subgraph(t); dates = tdays[G]
        Emb = np.asarray(femb[G], dtype=np.float32)
        for c0 in range(0, len(qis), Q_CHUNK):
            chunk = qis[c0:c0 + Q_CHUNK]
            S = np.asarray(qemb[chunk], dtype=np.float32) @ Emb.T        # cosine (unit-norm embeddings), (chunk, |G|)
            for j, qi in enumerate(chunk):
                valid = window_mask(specs[qi], dates)
                sc = hardwindow_scores(S[j], valid)
                top = top_k_stable(sc, K)
                head = G[top].astype(np.int32)
                nv = int(valid.sum())
                stats["subgraph_size"][qi] = len(G); stats["n_valid"][qi] = nv
                psort = 0
                ch = head
                if cdir[qi] != 0:
                    psort = min(P_CHRONO, nv, len(head))
                    perm = chrono_perm(cdir[qi:qi + 1], dates[top][None, :], 1, len(head), psort)[0]
                    ch = head[perm]
                stats["n_sorted"][qi] = psort
                if len(head) < K:              # small subgraph: the rest of the slots from the hardwindow_date list
                    seen = set(head.tolist())
                    pad = [int(x) for x in hw_saved[qi] if int(x) not in seen][:K - len(head)]
                    stats["n_padded"][qi] = len(pad)
                    head = np.concatenate([head, np.asarray(pad, np.int32)])
                    ch = np.concatenate([ch, np.asarray(pad, np.int32)])
                out_hw[qi] = head; out_ch[qi] = ch
            done += len(chunk)
        if len(G) > 20000 or done % 5000 < len(qis):
            print(f"  topic {ents[t]!r}: {len(G)} facts, {len(qis)} questions; {done}/{int((topic >= 0).sum())} done "
                  f"({time.time() - t0:.0f}s)", flush=True)
    assert (out_hw >= 0).all() and (out_ch >= 0).all()
    for i in range(Q):
        assert len(set(out_hw[i].tolist())) == K and set(out_hw[i].tolist()) == set(out_ch[i].tolist())

    for s, arr in (("entsub_hardwindow_date", out_hw), ("entsub_chrono_date", out_ch)):
        p = lst_path(s)
        if p.exists():
            if not np.array_equal(np.load(p), arr):
                raise SystemExit(f"{p} exists with other content; not overwritten")
            print("unchanged", p.name, flush=True)
        else:
            np.save(p, arr.astype(np.int32)); print("saved", p.name, flush=True)

    fb = topic < 0
    qby = {str(q["quid"]): q for q in json.load(open(D / "questions.json"))}
    per = pd.DataFrame({"quid": order, "qtype": [qby[k]["qtype"] for k in order], "qlabel": [qby[k]["qlabel"] for k in order],
                        "answer_type": [qby[k]["answer_type"] for k in order],
                        "topic_entity": [ents[t] if t >= 0 else "" for t in topic], "fallback_hardwindow_date": fb,
                        "chrono_dir": cdir, **stats})
    per.to_csv(OUT / "build_per_question.csv", index=False)
    res = ~fb
    st = {"questions": Q, "topic_resolved": int(res.sum()), "fallback_unresolved_topic": int(fb.sum()),
          "fallback_quids": [order[i] for i in np.flatnonzero(fb)],
          "unique_topics": len(by_topic),
          "subgraph_size_mean": float(stats["subgraph_size"][res].mean()),
          "subgraph_size_median": float(np.median(stats["subgraph_size"][res])),
          "subgraph_size_max": int(stats["subgraph_size"][res].max()),
          "subgraph_lt30": int((res & (stats["subgraph_size"] < 30)).sum()),
          "subgraph_lt15": int((res & (stats["subgraph_size"] < 15)).sum()),
          "padded_questions": int((stats["n_padded"] > 0).sum()),
          "no_valid_fact": int((res & (stats["n_valid"] == 0)).sum()),
          "with_window": int(np.array([bool(sp[0]) or sp[1] is not None or sp[2] is not None for sp in specs])[res].sum()),
          "chrono_cue": int((res & (cdir != 0)).sum()), "chrono_cue_first": int((res & (cdir > 0)).sum()),
          "chrono_cue_last": int((res & (cdir < 0)).sum()),
          "chrono_sorted_fewer_than_30": int((res & (cdir != 0) & (stats["n_sorted"] < P_CHRONO)).sum()),
          "chrono_sorted_none": int((res & (cdir != 0) & (stats["n_sorted"] == 0)).sum()),
          "top1_differs_between_B1_settings": int((out_hw[:, 0] != out_ch[:, 0]).sum()),
          "seconds_checks": round(t_check, 1), "seconds_total": round(time.time() - t0, 1)}
    json.dump(st, open(OUT / "build_stats.json", "w"), indent=1)
    print(json.dumps(st, indent=1), flush=True)


# ---------------------------------------------------------------- report
def report(_args):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    qs = json.load(open(D / "questions.json")); slots = json.load(open(D / "slots_rule_v2.json"))
    voc = json.load(open(D / "vocab.json")); ents = voc["entities"]; rels = voc["relations"]; tss = voc["timestamps"]
    F = dict(np.load(D / "facts.npz"))     # arrays in memory (an NpzFile re-reads the array at every F[key])
    order = [str(x) for x in json.load(open(RDIR / "question_order.json"))["question_ids"]]
    qby = {str(q["quid"]): q for q in qs}
    assert [str(q["quid"]) for q in qs] == order
    Q = len(order)
    settings = NEW + COMPARE + REFERENCE
    lists = {s: np.load(lst_path(s)) for s in settings}
    for s, a in lists.items():
        assert a.shape == (Q, K), (s, a.shape)
    bstat = pd.read_csv(OUT / "build_per_question.csv", dtype={"quid": str})
    assert list(bstat.quid) == order
    size = bstat.subgraph_size.values

    # LLM-free Hit@1 (scripts/41_kgx_eval.py) and the rank of the first answer-bearing fact (coverage@k of 41 / 50)
    hit = {s: np.array([r[4] for r in llmfree_rows(lists[s][:, 0], order, qby, slots, F, ents, tss, s)], bool) for s in settings}
    sm = AnswerMasks(ents, rels, tss); sizes = (len(ents), len(rels), len(tss))
    first = {s: np.full(Q, 99, np.int32) for s in settings}
    for i, k in enumerate(order):
        em, rm, tm = sm.union(qby[k]["answers"] if "answers" in qby[k] else [qby[k]["answer"]], sizes)
        for s in settings:
            c = lists[s][i]
            h = em[F["s_id"][c]] | em[F["o_id"][c]] | rm[F["r_id"][c]] | tm[F["t_id"][c]]
            first[s][i] = int(np.argmax(h)) if h.any() else 99
    cov = {s: first[s] < 15 for s in settings}
    # coverage@15 counting the subgraph facts only (padding from hardwindow_date not counted; fallback rows count as is)
    fb = bstat.fallback_hardwindow_date.values.astype(bool)
    sub_only = {s: (first[s] < np.where(fb, 15, np.minimum(15, size))) for s in NEW}
    print(f"evaluated {len(settings)} lists ({time.time() - t0:.0f}s)", flush=True)

    # ---- sanity: the stored numbers of the comparison lists are reproduced
    dr = pd.read_csv(ROOT / "results" / "dirrel" / "multitq_orig_test_llmfree.csv").set_index("list")
    dw = pd.read_csv(ROOT / "results" / "date_window" / "date_window_coverage.csv")
    dw = dw[(dw.dataset == DS) & (dw.setting == "hardwindow_date") & (dw.group == "all")].iloc[0]
    pl = pd.read_csv(ROOT / "results" / "promote_gc" / "llmfree_multitq_orig.csv")
    pc = pd.read_csv(ROOT / "results" / "promote_gc" / "coverage_multitq_orig.csv")
    qlabel = np.array([qby[k]["qlabel"] for k in order])
    checks = [("kgx0_tear_window_date_dr LLM-free Hit@1 (results/dirrel)", hit["kgx0_tear_window_date_dr"].mean(),
               dr.loc["kgx0_tear_window_date_dr", "hit1"]),
              ("kgx0_tear_window_date_dr Hit@1 Multiple", hit["kgx0_tear_window_date_dr"][qlabel == "Multiple"].mean(),
               dr.loc["kgx0_tear_window_date_dr", "qlabel=Multiple"]),
              ("hardwindow_date LLM-free Hit@1 (results/date_window)", hit["hardwindow_date"].mean(), dw.llmfree_hit1),
              ("hardwindow_date coverage@15 (results/date_window)", cov["hardwindow_date"].mean(), dw.coverage15),
              ("kgx0_hardwindow_date LLM-free Hit@1 (results/promote_gc)", hit["kgx0_hardwindow_date"].mean(),
               pl[(pl.setting == "kgx0_hardwindow_date") & (pl.group == "all")].llmfree_hit1.iloc[0]),
              ("kgx0_hardwindow_date coverage@15 (results/promote_gc)", cov["kgx0_hardwindow_date"].mean(),
               pc[(pc.setting == "kgx0_hardwindow_date") & (pc.group == "all") & (pc.k == 15)].coverage.iloc[0])]
    for name, got, want in checks:
        print(f"sanity {name}: computed {got:.6f}, stored {want:.6f}", flush=True)
        if abs(got - want) > 1e-9:
            raise SystemExit(f"sanity check failed: {name}")

    qtype = np.array([qby[k]["qtype"] for k in order]); atype = np.array([qby[k]["answer_type"] for k in order])
    groups = [("overall", "all", np.ones(Q, bool))] + [("qlabel", g, qlabel == g) for g in ("Single", "Multiple")] + \
             [("qtype", t, qtype == t) for t in sorted(set(qtype))] + [("answer_type", a, atype == a) for a in sorted(set(atype))]
    rows = []
    for s in settings:
        for gt, g, m in groups:
            r = {"setting": s, "group_type": gt, "group": g, "n": int(m.sum()), "coverage15": cov[s][m].mean(),
                 "llmfree_hit1": hit[s][m].mean()}
            if s in NEW:
                r["coverage15_subgraph_only"] = sub_only[s][m].mean()
            rows.append(r)
    SU = pd.DataFrame(rows); SU.to_csv(OUT / "summary.csv", index=False)

    prs = []
    for v in NEW:
        for b in COMPARE:
            for metric, vec in (("llmfree_hit1", hit), ("coverage15", cov)):
                for gt, g, m in groups:
                    a_, b_ = vec[b][m], vec[v][m]
                    bs = paired_bootstrap(a_, b_, n_boot=10000, seed=0)
                    mc = mcnemar(a_, b_)
                    prs.append({"setting": v, "baseline": b, "metric": metric, "group_type": gt, "group": g, "n": int(m.sum()),
                                "base": a_.mean(), "var": b_.mean(), "diff": bs["diff"], "ci_low": bs["ci_low"],
                                "ci_high": bs["ci_high"], "mcnemar_p": mc["p_value"], "mcnemar_method": mc["method"],
                                "gains": mc["n01"], "losses": mc["n10"]})
            print(f"paired {v} vs {b} done ({time.time() - t0:.0f}s)", flush=True)
    PR = pd.DataFrame(prs); PR.to_csv(OUT / "paired.csv", index=False)

    per = pd.DataFrame({"quid": order, "qtype": qtype, "qlabel": qlabel, "answer_type": atype,
                        **{f"hit1_{s}": hit[s] for s in settings}, **{f"first_hit_rank_{s}": first[s] for s in settings}})
    per.to_csv(OUT / "per_question.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(SU[SU.group_type.isin(["overall", "qlabel"])].round(4).to_string(index=False))
    print(PR[PR.group.isin(["all", "Multiple", "Single"])].round(4).to_string(index=False))
    print(f"report done in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "report"])
    a = ap.parse_args()
    build(a) if a.cmd == "build" else report(a)


if __name__ == "__main__":
    main()
