"""KG lookup of event-anchored before/after constraints: lists, LLM-free Hit@1, coverage@k and paired tests
(post-hoc extension, registered in results/prereg_kg_group.md before the first test run).

For one question set (a pool with its grounding, labels and the lists of the main setting with the stated-period
extension) the script builds the lookup head of tear.rerank.kgexec with the rule fixed on the dev sample
(scripts/35_kg_group_dev_design.py), puts it on top of the lists `tear_window_date` and `hardwindow_date`, saves the new
top-30 arrays (`kg_` and `kgp_` + `tear_window_date` / `hardwindow_date`, new files in cache/<ds>/rerank/) and evaluates them next to
the unextended lists: LLM-free Hit@1 and coverage@k by type, Single / Multiple and entity / time, paired McNemar and
bootstrap (10,000 draws, generator seeded 0 per comparison), and the number of questions whose top-15 list changes,
overall and in the reader samples.

  .venv/bin/python -I scripts/36_kg_group_eval.py <dataset> [--dev]   (dataset: multitq_orig, multitq_bge, icews18, multitq_para)
      -> results/kg_group/<dataset>_{llmfree,coverage,pairs,changed}.csv, cache/<dataset>/rerank/kg_*_top30_ids.npy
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
from tear.rerank.kgexec import (KGIndex, apply_lookup, lookup, lookup_window, question_cue, resolve_inputs,  # noqa: E402
                                resolve_period_anchor, resolve_stated_period)

TAG = "rule_v2_ground_exact_anydate"
# the rule fixed on the dev sample (results/kg_group/dev_design.csv, results/prereg_kg_group.md)
FINAL = dict(tie_break="similarity", no_cue_order="nearest", exclude_anchor=True)
BASES = ["hardwindow_date", "tear_window_date"]
# kg_*  : the main rule (anchored after / before questions); kgp_*: kg_* plus the two period variants fixed on the dev
#         sample (same-period anchors with the anchor's relation, stated periods with a first/last cue with the relation of
#         the top-1 fact of the list the lookup is put on)
KS = [1, 5, 10, 15, 20, 30]


def sig(a, b):
    """b - a: mean difference, 95% bootstrap interval, McNemar p (continuity corrected), gains, losses."""
    a = np.asarray(a, bool); b = np.asarray(b, bool); rng = np.random.default_rng(0)
    b01 = int((~a & b).sum()); b10 = int((a & ~b).sum())
    p = math.erfc(math.sqrt(((abs(b01 - b10) - 1) ** 2 / max(1, b01 + b10)) / 2)) if b01 + b10 else 1.0
    d = b.astype(float) - a.astype(float)
    bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1) if len(d) else np.zeros(1)
    return d.mean() if len(d) else float("nan"), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, b01, b10


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--dev", action="store_true", help="the dev sample (questions_dev.json, *_dev files, rerank_dev)")
    ap.add_argument("--out", default=None, help="output directory (default results/kg_group)")
    ap.add_argument("--no_coverage", action="store_true")
    args = ap.parse_args()
    ds = args.dataset; D = ROOT / "cache" / ds
    sfx = "_dev" if args.dev else ""
    rdir = D / ("rerank_dev" if args.dev else "rerank")
    out_dir = Path(args.out) if args.out else ROOT / "results" / "kg_group"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = ds + ("_dev" if args.dev else "")

    qs = json.load(open(D / f"questions{sfx}.json"))
    slots = json.load(open(D / f"slots_rule_v2{sfx}.json")); anchors = json.load(open(D / f"anchors{sfx}.json"))
    voc = json.load(open(D / "vocab.json")); ents = voc["entities"]; rels = voc.get("relations") or voc["predicates"]
    tss = voc["timestamps"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    F = np.load(D / "facts.npz")
    idx = KGIndex(F["s_id"], F["r_id"], F["o_id"], F["t_days"], len(ents), len(rels))
    femb = np.load(D / "fact_emb.npy", mmap_mode="r"); qemb = np.load(D / f"q_emb{sfx}.npy", mmap_mode="r")
    order = [str(x) for x in json.load(open(rdir / "question_order.json"))["question_ids"]]
    qby = {str(q["quid"]): q for q in qs}
    assert [str(q["quid"]) for q in qs] == order, "question order differs from the rerank arrays"
    base = {b: np.load(rdir / f"{b}_{TAG}_top30_ids.npy") for b in BASES}

    # ---- the lookup heads (main rule and the two period variants)
    heads, applicable = {}, np.zeros(len(qs), bool)
    s1, s2_inputs = {}, {}
    for i, q in enumerate(qs):
        k = str(q["quid"]); text = stage_query(q)
        sims = lambda f, i=i: (femb[np.asarray(f)] @ np.asarray(qemb[i])) if len(f) else np.zeros(0)
        inp = resolve_inputs(slots.get(k), anchors.get(k), e2i, r2i)
        if inp is not None:
            applicable[i] = True
            sl, topic, rel, anc, day, op = inp
            h = lookup(idx, sl, topic, rel, anc, day, op, question_cue(text), sims=sims, **FINAL)
            if len(h):
                heads[i] = h
        pa = resolve_period_anchor(slots.get(k), anchors.get(k), e2i, r2i)
        if pa is not None:
            sl, topic, rel, anc, lo, hi = pa
            h = lookup_window(idx, sl, topic, rel, lo, hi, question_cue(text), anchor=anc, sims=sims)
            if len(h):
                s1[i] = h
        st = resolve_stated_period(slots.get(k), anchors.get(k), text, e2i)
        if st is not None:
            s2_inputs[i] = st
    print(f"{name}: {len(qs)} questions, main lookup applicable {int(applicable.sum())}, non-empty head {len(heads)}; "
          f"same-period anchors {len(s1)}, stated periods {len(s2_inputs)}", flush=True)

    lists = dict(base)
    for b in BASES:
        arr = base[b].copy(); arr_p = base[b].copy()
        for i, h in heads.items():
            arr[i] = apply_lookup(base[b][i], h, k=arr.shape[1]); arr_p[i] = arr[i]
        for i, h in s1.items():
            arr_p[i] = apply_lookup(base[b][i], h, k=arr.shape[1])
        for i, (sl, topic, lo, hi, cue) in s2_inputs.items():
            sims = lambda f, i=i: (femb[np.asarray(f)] @ np.asarray(qemb[i])) if len(f) else np.zeros(0)
            h = lookup_window(idx, sl, topic, int(F["r_id"][base[b][i, 0]]), lo, hi, cue, sims=sims)
            if len(h):
                arr_p[i] = apply_lookup(base[b][i], h, k=arr.shape[1])
        lists["kg_" + b] = arr; lists["kgp_" + b] = arr_p
        if not args.dev:
            for nm, a_ in (("kg_", arr), ("kgp_", arr_p)):
                dst = rdir / f"{nm}{b}_{TAG}_top30_ids.npy"
                assert not dst.exists() or np.array_equal(np.load(dst), a_), f"{dst} exists with other content"
                np.save(dst, a_.astype(np.int32))
    settings = ["hardwindow_date", "kg_hardwindow_date", "kgp_hardwindow_date", "tear_window_date", "kg_tear_window_date",
                "kgp_tear_window_date"]

    # ---- LLM-free Hit@1 per question and setting
    hit = {}
    for s in settings:
        rows = llmfree_rows(lists[s][:, 0], order, qby, slots, F, ents, tss, s)
        hit[s] = np.array([r[4] for r in rows], bool)
    qtype = np.array([qby[k]["qtype"] for k in order]); qlabel = np.array([qby[k]["qlabel"] for k in order])
    atype = np.array([qby[k]["answer_type"] for k in order])
    def basename(s):
        return s.replace("kgp_", "").replace("kg_", "")
    changed15 = {s: np.array([not np.array_equal(lists[s][i, :15], lists[basename(s)][i, :15]) for i in range(len(qs))])
                 for s in settings if s.startswith("kg")}
    groups = [("all", np.ones(len(qs), bool))] + [(t, qtype == t) for t in sorted(set(qtype))] + \
             [(g, qlabel == g) for g in sorted(set(qlabel))] + [(g, atype == g) for g in sorted(set(atype))] + \
             [("main lookup: list changed", changed15["kg_tear_window_date"]),
              ("period variants: list changed", changed15["kgp_tear_window_date"] & ~changed15["kg_tear_window_date"]),
              ("main lookup applicable", applicable)]
    if "paraphrase_valid" in qs[0]:      # the paraphrase experiment: valid paraphrases, with and without an anchor phrase found
        valid = np.array([bool(qby[k]["paraphrase_valid"]) for k in order]); found = np.array([k in anchors for k in order])
        groups += [("valid paraphrases", valid), ("valid, anchor phrase found", valid & found), ("valid, no anchor phrase", valid & ~found)]
    ll = [{"dataset": name, "setting": s, "group": g, "n": int(m.sum()), "llmfree_hit1": hit[s][m].mean() if m.any() else np.nan}
          for s in settings for g, m in groups]
    pd.DataFrame(ll).to_csv(out_dir / f"{name}_llmfree.csv", index=False)

    # ---- paired tests
    pairs = [("tear_window_date", "kg_tear_window_date"), ("hardwindow_date", "kg_hardwindow_date"),
             ("tear_window_date", "kgp_tear_window_date"), ("hardwindow_date", "kgp_hardwindow_date"),
             ("kg_tear_window_date", "kgp_tear_window_date"), ("kg_hardwindow_date", "kg_tear_window_date"),
             ("kgp_hardwindow_date", "kgp_tear_window_date"), ("tear_window_date", "kg_hardwindow_date"),
             ("tear_window_date", "kgp_hardwindow_date"), ("hardwindow_date", "tear_window_date")]
    pr = []
    for b, v in pairs:
        for g, m in groups:
            if not m.any():
                continue
            d, lo, hi, p, gn, ls = sig(hit[b][m], hit[v][m])
            pr.append({"dataset": name, "baseline": b, "setting": v, "group": g, "n": int(m.sum()), "base": hit[b][m].mean(),
                       "var": hit[v][m].mean(), "diff": d, "ci_low": lo, "ci_high": hi, "mcnemar_p": p, "gains": gn, "losses": ls})
    pd.DataFrame(pr).to_csv(out_dir / f"{name}_pairs.csv", index=False)

    # ---- changed top-15 lists, overall and in the reader samples
    ch = []
    samples = {"all questions": np.ones(len(qs), bool)}
    pos = {k: i for i, k in enumerate(order)}
    for fname, label in (("sample_6000.json", "reader sample (6,000)"), ("sample_stronger_reader.json", "stronger-reader sample (1,200)")):
        if (D / fname).exists() and not args.dev:
            m = np.zeros(len(qs), bool)
            for x in json.load(open(D / fname))["quids"]:
                m[pos[str(x)]] = True
            samples[label] = m
    if ds == "icews18" and not args.dev:
        sample = [str(x) for x in json.load(open(D / "sample_6000.json"))["quids"]]
        random.Random(2026).shuffle(sample)
        m = np.zeros(len(qs), bool)
        for x in sample[:2000]:
            m[pos[x]] = True
        samples["reader slice (first 2,000 of the shuffle)"] = m
    for label, m in samples.items():
        for s in ("kg_hardwindow_date", "kg_tear_window_date", "kgp_hardwindow_date", "kgp_tear_window_date"):
            r = {"dataset": name, "sample": label, "setting": s, "n": int(m.sum()), "main lookup applicable": int((applicable & m).sum()),
                 "top-15 list changed": int((changed15[s] & m).sum()), "top-1 fact changed": int((lists[s][:, 0] != lists[basename(s)][:, 0])[m].sum())}
            for t in sorted(set(qtype)):
                r[f"changed {t}"] = int((changed15[s] & m & (qtype == t)).sum())
            ch.append(r)
    pd.DataFrame(ch).to_csv(out_dir / f"{name}_changed.csv", index=False)

    # ---- coverage@k from the top-30 lists (a gold answer contained in a fact element, TEAR's match rule)
    if not args.no_coverage:
        sm = AnswerMasks(ents, rels, tss); sizes = (len(ents), len(rels), len(tss))
        t_id = F["t_id"] if "t_id" in F.files else None
        first = {s: np.full(len(qs), 99, np.int32) for s in settings}
        for i, k in enumerate(order):
            em, rm, tm = sm.union(qby[k]["answers"] if "answers" in qby[k] else [qby[k]["answer"]], sizes)
            for s in settings:
                c = lists[s][i]
                h = em[F["s_id"][c]] | em[F["o_id"][c]] | rm[F["r_id"][c]] | tm[t_id[c]]
                first[s][i] = int(np.argmax(h)) if h.any() else 99
        cv = [{"dataset": name, "setting": s, "k": kk, "group": g, "n": int(m.sum()), "coverage": float((first[s][m] < kk).mean())}
              for s in settings for kk in KS for g, m in groups]
        pd.DataFrame(cv).to_csv(out_dir / f"{name}_coverage.csv", index=False)
    print(pd.DataFrame(ll).query("group in ['all','after_first','before_last','before_after','equal_multi','Multiple','Single']")
          .pivot(index="group", columns="setting", values="llmfree_hit1").round(4).to_string())
    print(pd.DataFrame(ch).to_string(index=False))


if __name__ == "__main__":
    main()
