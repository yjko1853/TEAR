"""Stronger-reader experiment (results/prereg_stronger_reader.md): scores and paired tests.

Qwen2.5-14B-Instruct-4bit next to the manuscript's 7B reader on the questions of
cache/multitq_orig/sample_stronger_reader.json, settings none / tear_window / hardwindow, prompt v3, k = 15.
Scoring and statistics follow scripts/29_second_reader_report.py (exact Hit@1 of the first answer; reader+date = time
answers cut to the asked granularity; direct = LLM-free answer of the first fact; McNemar with continuity correction;
paired bootstrap, 10,000 draws, generator seeded 0 per comparison). The primary pair (none, tear_window) is analysed on
the questions the 14B reader has answered in both; comparisons with hardwindow on the questions answered in all three.

Outputs (results/stronger_reader/):
  per_question.csv      reader x setting x question: the three measures, whether the output holds a bracketed list
  summary.csv           reader x setting x group (all, question type, entity/time, Single/Multiple, re-weighted)
  paired.csv            per reader and group: tear_window - none, hardwindow - none, tear_window - hardwindow
  between_readers.csv   14B - 7B per setting, and the difference of gains (14B gain - 7B gain) per comparison
  summary.md            the same tables in Markdown
Run: .venv/bin/python -I scripts/40_stronger_reader_report.py
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.reader.parse import parse_list  # noqa: E402
from tear.text import normalize  # noqa: E402

TAG = "rule_v2_ground_exact_anydate"
SETTINGS = ["none", "tear_window", "hardwindow"]
PAIRS = [("none", "tear_window"), ("none", "hardwindow"), ("hardwindow", "tear_window")]
MEASURES = ["reader_date", "reader", "direct"]


def gran(q):
    ql = q.lower()
    return 4 if re.search(r"\byear\b", ql) else (7 if re.search(r"\bmonth\b", ql) else 10)


def cut_date(p, q):
    m = re.search(r"(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?", p)
    if not m:
        return p
    s = m.group(1) + ("-" + m.group(2) if m.group(2) else "") + ("-" + m.group(3) if m.group(3) else "")
    g = gran(q)
    return s[:g] if len(s) >= g else p


def ok(pred, q):
    return any(normalize(pred) == normalize(a) for a in q["answers"])


def sig(a, b):
    """scripts/29 sig: difference b - a, bootstrap 95% interval, McNemar p (continuity correction), gains, losses."""
    a = np.asarray(a, bool); b = np.asarray(b, bool); rng = np.random.default_rng(0)
    b01 = int((~a & b).sum()); b10 = int((a & ~b).sum())
    p = math.erfc(math.sqrt(((abs(b01 - b10) - 1) ** 2 / max(1, b01 + b10)) / 2)) if b01 + b10 else 1.0
    d = b.astype(float) - a.astype(float); bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, b01, b10


def boot_mean(d):
    """Mean of a per-question quantity with a bootstrap 95% interval over questions (10,000 draws, seed 0)."""
    d = np.asarray(d, float); rng = np.random.default_rng(0)
    bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), float(min(1.0, 2 * min((bs <= 0).mean(),
                                                                                             (bs >= 0).mean())))


def weighted(sub, col, share):
    g = sub.groupby("qtype")[col].mean()
    return float(sum(g[t] * share[t] for t in g.index) / sum(share[t] for t in g.index))


def weighted_boot(types, d, share):
    """Stratified bootstrap of a re-weighted mean of the per-question quantity d (resampling within type)."""
    rng = np.random.default_rng(0); tot = np.zeros(10000); point = 0.0; wsum = 0.0
    for t in sorted(set(types)):
        x = np.asarray(d, float)[np.asarray(types) == t]
        tot += share[t] * x[rng.integers(0, len(x), (10000, len(x)))].mean(1); point += share[t] * x.mean()
        wsum += share[t]
    tot /= wsum
    return point / wsum, np.percentile(tot, 2.5), np.percentile(tot, 97.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred_dir", default="results/stronger_reader/pred")
    ap.add_argument("--model", default="Qwen2.5-14B-Instruct-4bit")
    ap.add_argument("--sample", default="sample_stronger_reader.json")
    ap.add_argument("--out_dir", default="results/stronger_reader")
    a = ap.parse_args()
    D = ROOT / "cache" / "multitq_orig"
    Q = {str(q["quid"]): q for q in json.load(open(D / "questions.json"))}
    share = pd.Series([q["qtype"] for q in Q.values()]).value_counts().to_dict()
    S = json.load(open(D / "slots_rule_v2.json"))
    order = [str(x) for x in json.load(open(D / "rerank" / "question_order.json"))["question_ids"]]
    pos = {k: i for i, k in enumerate(order)}
    F = np.load(D / "facts.npz"); V = json.load(open(D / "vocab.json")); E, T = V["entities"], V["timestamps"]
    subset = [str(x) for x in json.load(open(D / a.sample))["quids"]]
    readers = {"7B": ("results/qwen_ground", "Qwen2.5-7B-Instruct-4bit"), "14B": (a.pred_dir, a.model)}
    preds = {}
    for rd, (pdir, model) in readers.items():
        for s in SETTINGS:
            p = ROOT / pdir / f"{s}_{TAG}__{model}__k15__p-v3.jsonl"
            preds[(rd, s)] = {json.loads(l)["quid"]: json.loads(l) for l in open(p) if l.strip()} if p.exists() else {}
    have = {s: [k for k in subset if all(k in preds[(rd, s)] for rd in readers)] for s in SETTINGS}
    k_pair = [k for k in subset if k in set(have["none"]) and k in set(have["tear_window"])]
    k_all = [k for k in k_pair if k in set(have["hardwindow"])]
    if not k_pair:
        print("no question answered in both settings of the primary pair yet"); return
    keys_of = {"none": k_pair, "tear_window": k_pair, "hardwindow": k_all}
    rows = []
    for s in SETTINGS:
        if not keys_of[s]:
            continue
        top = np.load(D / "rerank" / f"{s}_{TAG}_top30_ids.npy", mmap_mode="r")[:, 0]
        for rd in readers:
            for k in keys_of[s]:
                q = Q[k]; rec = preds[(rd, s)][k]; pred = rec["prediction"]
                lst = parse_list(pred); first = lst[0] if lst else ""
                fd = cut_date(first, q["question"]) if q["answer_type"] == "time" else first
                sl = S[k]["answer_slot"]; fid = int(top[pos[k]])
                d = (T[int(F["t_id"][fid])][:gran(q["question"])] if sl == "timestamp"
                     else (E[int(F["o_id"][fid])] if sl == "object" else E[int(F["s_id"][fid])]))
                rows.append({"reader": rd, "setting": s, "quid": k, "qtype": q["qtype"], "qlabel": q["qlabel"],
                             "answer_type": q["answer_type"], "reader_date": ok(fd, q), "exact": ok(first, q),
                             "direct": ok(d, q), "has_list": bool(re.search(r"\[.*\]", pred, re.S)),
                             "starts_with_list": pred.lstrip().startswith("["), "copied": "copied_from" in rec,
                             "first_answer": first})
    df = pd.DataFrame(rows)
    out = ROOT / a.out_dir; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_question.csv", index=False)
    meas = {"reader_date": "reader_date", "reader": "exact", "direct": "direct"}
    # summary.csv column of each measure (the measure 'reader' must not overwrite the column of the reader's name)
    col_of = {"reader_date": "reader_date", "reader": "reader_exact", "direct": "direct"}
    groups = [("all", None)] + [("qtype", t) for t in sorted(df.qtype.unique())] + \
             [("answer_type", t) for t in sorted(df.answer_type.unique())] + \
             [("qlabel", t) for t in sorted(df.qlabel.unique())]
    summ, paired, between = [], [], []
    for rd in readers:
        for s in SETTINGS:
            sub = df[(df.reader == rd) & (df.setting == s)]
            if not len(sub):
                continue
            for gt, gv in groups:
                g = sub if gv is None else sub[sub[gt] == gv]
                summ.append({"reader": rd, "setting": s, "group_type": gt, "group": gv or "all", "n": len(g),
                             **{col_of[m]: g[c].mean() for m, c in meas.items()}, "has_list": g.has_list.mean(),
                             "starts_with_list": g.starts_with_list.mean(), "copied": int(g.copied.sum())})
            if sub.qtype.nunique() == len(share):
                summ.append({"reader": rd, "setting": s, "group_type": "reweighted", "group": "test distribution",
                             "n": len(sub), **{col_of[m]: weighted(sub, c, share) for m, c in meas.items()},
                             "has_list": np.nan, "starts_with_list": np.nan, "copied": np.nan})

    def col(rd, s, keys, c):
        return df[(df.reader == rd) & (df.setting == s)].set_index("quid")[c].loc[keys]

    for base, s in PAIRS:
        keys = k_pair if (base, s) == ("none", "tear_window") else k_all
        if not keys:
            continue
        types = np.array([Q[k]["qtype"] for k in keys])
        for rd in readers:
            for m, c in meas.items():
                if m == "direct" and rd != "7B":
                    continue                      # the LLM-free answer does not depend on the reader
                x, y = col(rd, base, keys, c), col(rd, s, keys, c)
                meta = df[(df.reader == rd) & (df.setting == base)].set_index("quid").loc[keys]
                for gt, gv in groups:
                    msk = np.ones(len(keys), bool) if gv is None else (meta[gt] == gv).values
                    if not msk.any():
                        continue
                    d, lo, hi, p, g01, g10 = sig(x.values[msk], y.values[msk])
                    paired.append({"reader": "LLM-free" if m == "direct" else rd, "measure": m, "baseline": base,
                                   "setting": s, "group_type": gt, "group": gv or "all", "n": int(msk.sum()),
                                   "base": x.values[msk].mean(), "with_setting": y.values[msk].mean(), "diff": d,
                                   "ci_low": lo, "ci_high": hi, "mcnemar_p": p, "gains": g01, "losses": g10})
                if len(set(types)) == len(share):
                    d, lo, hi = weighted_boot(types, y.values.astype(float) - x.values.astype(float), share)
                    paired.append({"reader": "LLM-free" if m == "direct" else rd, "measure": m, "baseline": base,
                                   "setting": s, "group_type": "reweighted", "group": "test distribution",
                                   "n": len(keys), "base": np.nan, "with_setting": np.nan, "diff": d, "ci_low": lo,
                                   "ci_high": hi, "mcnemar_p": np.nan, "gains": np.nan, "losses": np.nan})
        for m in ("reader_date", "reader"):       # difference of gains: (14B gain) - (7B gain)
            c = meas[m]
            g14 = col("14B", s, keys, c).values.astype(float) - col("14B", base, keys, c).values.astype(float)
            g7 = col("7B", s, keys, c).values.astype(float) - col("7B", base, keys, c).values.astype(float)
            for gt, gv in groups[:1] + [g for g in groups if g[0] in ("qtype", "answer_type")]:
                msk = np.ones(len(keys), bool) if gv is None else np.array([Q[k][gt] == gv for k in keys])
                d, lo, hi, p = boot_mean((g14 - g7)[msk])
                between.append({"kind": "difference of gains (14B - 7B)", "measure": m, "baseline": base, "setting": s,
                                "group_type": gt, "group": gv or "all", "n": int(msk.sum()), "gain_7B": g7[msk].mean(),
                                "gain_14B": g14[msk].mean(), "diff": d, "ci_low": lo, "ci_high": hi, "bootstrap_p": p,
                                "mcnemar_p": np.nan, "gains": np.nan, "losses": np.nan})
            if len(set(types)) == len(share):     # added 2026-12-14 after the result was seen; descriptive
                d, lo, hi = weighted_boot(types, g14 - g7, share)
                w7 = weighted_boot(types, g7, share)[0]; w14 = weighted_boot(types, g14, share)[0]
                between.append({"kind": "difference of gains (14B - 7B)", "measure": m, "baseline": base, "setting": s,
                                "group_type": "reweighted", "group": "test distribution", "n": len(keys),
                                "gain_7B": w7, "gain_14B": w14, "diff": d, "ci_low": lo, "ci_high": hi,
                                "bootstrap_p": np.nan, "mcnemar_p": np.nan, "gains": np.nan, "losses": np.nan})
    for s in SETTINGS:
        keys = keys_of[s]
        if not keys:
            continue
        for m in ("reader_date", "reader"):
            c = meas[m]
            x, y = col("7B", s, keys, c), col("14B", s, keys, c)
            d, lo, hi, p, g01, g10 = sig(x.values, y.values)
            between.append({"kind": "14B - 7B on the same lists", "measure": m, "baseline": s, "setting": s,
                            "group_type": "all", "group": "all", "n": len(keys), "gain_7B": x.mean(),
                            "gain_14B": y.mean(), "diff": d, "ci_low": lo, "ci_high": hi, "bootstrap_p": np.nan,
                            "mcnemar_p": p, "gains": g01, "losses": g10})
    SM, PA, BE = pd.DataFrame(summ), pd.DataFrame(paired), pd.DataFrame(between)
    SM.to_csv(out / "summary.csv", index=False); PA.to_csv(out / "paired.csv", index=False)
    BE.to_csv(out / "between_readers.csv", index=False)
    fmt = dict(index=False, floatfmt=".4f")
    md = ["# A stronger reader on the same lists: " + a.model + " next to Qwen2.5-7B-Instruct-4bit", "",
          "Generated by `scripts/40_stronger_reader_report.py` (pre-registration: `results/prereg_stronger_reader.md`). "
          f"Subset `{a.sample}`: {len(subset)} questions; answered by the 14B reader in the primary pair: {len(k_pair)}; "
          f"in all three settings: {len(k_all)}. Prompt v3, k = 15, exact Hit@1 of the first answer.", "",
          "## Accuracy", "", SM.to_markdown(**fmt), "", "## Paired comparisons within a reader", "",
          PA.to_markdown(**fmt), "", "## Between the readers", "",
          "In the rows '14B - 7B on the same lists' the columns gain_7B and gain_14B hold the two readers' accuracies.",
          "", BE.to_markdown(**fmt), ""]
    (out / "summary.md").write_text("\n".join(md))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(SM[SM.group_type.isin(["all", "reweighted"])].round(4).to_string(index=False))
    print(PA[(PA.group_type == "all") | (PA.group_type == "reweighted")].round(4).to_string(index=False))
    print(BE[BE.group_type.isin(["all", "reweighted"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
