"""14B reader on the stated-period lists, and the same-question comparison with TimeR4's released predictions
(pre-registration: results/prereg_stronger_reader_date.md).

Questions: cache/multitq_orig/sample_stronger_reader.json (1,200, 200 per type). Systems and settings:
  7B   none / hardwindow / tear_window (results/qwen_ground), hardwindow_date / tear_window_date (results/qwen_ground_date)
  14B  none / hardwindow / tear_window (results/stronger_reader/pred), the two _date settings (results/stronger_reader_date/pred)
  TimeR4  the authors' released predictions (external/TimeR4_results/.../finetuned_llama2/predictions.jsonl, rows in the
          order of cache/multitq/questions.json; question text and gold answers of every row are checked)
Measures:
  strict  reader+date: exact match of the first answer of the first bracketed list, time answers cut to the asked
          granularity (as scripts/40_stronger_reader_report.py)
  list    TimeR4's repository rule: some gold answer is a substring of the joined answer list
          (tear.evaluation.hits.score_reader_record, hit_any_lenient)
  direct  LLM-free answer of the first fact of the list (our settings only)
Statistics: McNemar with continuity correction; paired bootstrap over questions for sample means; bootstrap with
resampling within question type for values re-weighted to the test set's type distribution; 10,000 draws, seed 0.

Outputs (results/stronger_reader_date/): per_question.csv, summary.csv, paired.csv, vs_timer4.csv, summary.md
Run: .venv/bin/python -I scripts/45_stronger_reader_date_report.py
     --known_only leaves out the 14B _date settings (values known before the run; used to check the code against the
     requesting session's numbers) and must be given another --out_dir.
The script refuses to score the 14B _date settings while a prediction is missing.
"""
import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.evaluation.hits import score_reader_record  # noqa: E402
from tear.reader.parse import parse_list  # noqa: E402
from tear.text import normalize  # noqa: E402

TAG = "rule_v2_ground_exact_anydate"
SETTINGS = ["none", "hardwindow", "tear_window", "hardwindow_date", "tear_window_date"]
PAIRS = [("tear_window", "tear_window_date"), ("hardwindow_date", "tear_window_date"), ("none", "tear_window_date"),
         ("hardwindow", "hardwindow_date"), ("none", "hardwindow_date")]
READERS = {"7B": ("Qwen2.5-7B-Instruct-4bit", "results/qwen_ground", "results/qwen_ground_date"),
           "14B": ("Qwen2.5-14B-Instruct-4bit", "results/stronger_reader/pred", "results/stronger_reader_date/pred")}
TIMER4 = "external/TimeR4_results/unzipped/results/MultiTQ/finetuned_llama2/predictions.jsonl"
MEAS = ["strict", "list"]
N_BOOT = 10000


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


def score(pred, q):
    lst = parse_list(pred); first = lst[0] if lst else ""
    fd = cut_date(first, q["question"]) if q["answer_type"] == "time" else first
    return ok(fd, q), bool(score_reader_record({"prediction": pred, "answers": q["answers"]})["hit_any_lenient"])


def mcnemar(a, b):
    """Difference b - a on the sample: mean, bootstrap 95% interval, McNemar p, only-b, only-a."""
    a = np.asarray(a, bool); b = np.asarray(b, bool); rng = np.random.default_rng(0)
    b01 = int((~a & b).sum()); b10 = int((a & ~b).sum())
    p = math.erfc(math.sqrt(((abs(b01 - b10) - 1) ** 2 / max(1, b01 + b10)) / 2)) if b01 + b10 else 1.0
    d = b.astype(float) - a.astype(float); bs = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, b01, b10


def boot(d):
    d = np.asarray(d, float); rng = np.random.default_rng(0)
    bs = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def wboot(types, d, share):
    """Value of the per-question quantity d re-weighted to the type shares, bootstrap with resampling within type."""
    types = np.asarray(types); d = np.asarray(d, float); rng = np.random.default_rng(0)
    tot = np.zeros(N_BOOT); point = 0.0; wsum = 0.0
    for t in sorted(set(types)):
        x = d[types == t]
        tot += share[t] * x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1); point += share[t] * x.mean()
        wsum += share[t]
    tot /= wsum
    return point / wsum, np.percentile(tot, 2.5), np.percentile(tot, 97.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", default="sample_stronger_reader.json")
    ap.add_argument("--out_dir", default="results/stronger_reader_date")
    ap.add_argument("--known_only", action="store_true")
    a = ap.parse_args()
    if a.known_only and a.out_dir == "results/stronger_reader_date":
        sys.exit("--known_only needs another --out_dir")
    D = ROOT / "cache" / "multitq_orig"
    Q = {str(q["quid"]): q for q in json.load(open(D / "questions.json"))}
    share = pd.Series([q["qtype"] for q in Q.values()]).value_counts(normalize=True).to_dict()
    S = json.load(open(D / "slots_rule_v2.json"))
    order = [str(x) for x in json.load(open(D / "rerank" / "question_order.json"))["question_ids"]]
    pos = {k: i for i, k in enumerate(order)}
    F = np.load(D / "facts.npz"); V = json.load(open(D / "vocab.json")); E, T = V["entities"], V["timestamps"]
    keys = [str(x) for x in json.load(open(D / a.sample))["quids"]]

    # TimeR4's released predictions: row i belongs to question i of cache/multitq/questions.json
    q0 = json.load(open(ROOT / "cache" / "multitq" / "questions.json"))
    tp = [json.loads(l) for l in open(ROOT / TIMER4) if l.strip()]
    if len(q0) != len(tp):
        sys.exit("TimeR4 predictions and question file differ in length")
    bad_q = sum(p["question"] != q["question"] for p, q in zip(tp, q0))
    bad_a = 0
    for p, q in zip(tp, q0):
        try:
            g = ast.literal_eval(p["ground_truth"])
        except Exception:
            g = None
        bad_a += not (isinstance(g, (list, tuple)) and sorted(map(str, g)) == sorted(map(str, q["answers"])))
    timer4 = {str(q["quid"]): p["prediction"] for q, p in zip(q0, tp)}
    bad_s = sum(Q[k]["question"] != q["question"] or sorted(Q[k]["answers"]) != sorted(q["answers"])
                for k, q in ((str(q["quid"]), q) for q in q0) if k in set(keys))
    align = (f"TimeR4 alignment: {len(tp)} rows; question text differs in {bad_q}, gold answers differ in {bad_a}; "
             f"of the {len(keys)} sampled questions {bad_s} differ between cache/multitq and cache/multitq_orig")
    print(align)
    if bad_q or bad_s:
        sys.exit("TimeR4 rows are not aligned with the question file")

    preds = {}
    for rd, (model, d_main, d_date) in READERS.items():
        for s in SETTINGS:
            p = ROOT / (d_date if s.endswith("_date") else d_main) / f"{s}_{TAG}__{model}__k15__p-v3.jsonl"
            preds[(rd, s)] = {json.loads(l)["quid"]: json.loads(l) for l in open(p) if l.strip()} if p.exists() else {}
    use = [(rd, s) for rd in READERS for s in SETTINGS if not (a.known_only and rd == "14B" and s.endswith("_date"))]
    for rd, s in use:
        miss = [k for k in keys if k not in preds[(rd, s)]]
        if miss:
            sys.exit(f"{rd} {s}: {len(miss)} of {len(keys)} predictions missing; nothing is scored")

    rows = []
    for rd, s in use:
        top = np.load(D / "rerank" / f"{s}_{TAG}_top30_ids.npy", mmap_mode="r")[:, 0]
        for k in keys:
            q = Q[k]; rec = preds[(rd, s)][k]; st, li = score(rec["prediction"], q)
            sl = S[k]["answer_slot"]; fid = int(top[pos[k]])
            d = (T[int(F["t_id"][fid])][:gran(q["question"])] if sl == "timestamp"
                 else (E[int(F["o_id"][fid])] if sl == "object" else E[int(F["s_id"][fid])]))
            rows.append({"system": rd, "setting": s, "quid": k, "qtype": q["qtype"], "qlabel": q["qlabel"],
                         "answer_type": q["answer_type"], "strict": st, "list": li, "direct": ok(d, q),
                         "has_list": bool(re.search(r"\[.*\]", rec["prediction"], re.S)),
                         "copied": "copied_from" in rec})
    for k in keys:
        q = Q[k]; st, li = score(timer4[k], q)
        rows.append({"system": "TimeR4", "setting": "released", "quid": k, "qtype": q["qtype"], "qlabel": q["qlabel"],
                     "answer_type": q["answer_type"], "strict": st, "list": li, "direct": np.nan,
                     "has_list": bool(re.search(r"\[.*\]", timer4[k], re.S)), "copied": False})
    df = pd.DataFrame(rows)
    out = ROOT / a.out_dir; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_question.csv", index=False)
    meta = df[(df.system == "TimeR4")].set_index("quid").loc[keys]
    types = meta.qtype.values
    groups = [("all", "all", np.ones(len(keys), bool))]
    groups += [("qtype", t, types == t) for t in sorted(set(types))]
    groups += [("qlabel", t, meta.qlabel.values == t) for t in sorted(set(meta.qlabel))]
    groups += [("answer_type", t, meta.answer_type.values == t) for t in sorted(set(meta.answer_type))]
    rw_groups = [("reweighted", "test distribution", np.ones(len(keys), bool))]
    rw_groups += [("reweighted", t, meta.qlabel.values == t) for t in sorted(set(meta.qlabel))]

    def col(sys_, s, c):
        return df[(df.system == sys_) & (df.setting == s)].set_index("quid")[c].loc[keys].values

    systems = use + [("TimeR4", "released")]
    summ = []
    for sy, s in systems:
        for gt, gv, m in groups + rw_groups:
            rec = {"system": sy, "setting": s, "group_type": gt, "group": gv, "n": int(m.sum())}
            for c in MEAS:
                x = col(sy, s, c).astype(float)
                v, lo, hi = boot(x[m]) if gt != "reweighted" else wboot(types[m], x[m], share)
                rec[c] = v; rec[c + "_ci_low"] = lo; rec[c + "_ci_high"] = hi
            if sy != "TimeR4":
                x = col(sy, s, "direct").astype(float)
                rec["direct"] = x[m].mean() if gt != "reweighted" else wboot(types[m], x[m], share)[0]
                rec["has_list"] = col(sy, s, "has_list")[m].mean(); rec["copied"] = int(col(sy, s, "copied")[m].sum())
            else:
                rec["direct"] = np.nan; rec["has_list"] = col(sy, s, "has_list")[m].mean(); rec["copied"] = 0
            summ.append(rec)
    SM = pd.DataFrame(summ); SM.to_csv(out / "summary.csv", index=False)

    paired = []
    have = set(use)
    for base, s in PAIRS:
        for rd in READERS:
            if (rd, base) not in have or (rd, s) not in have:
                continue
            for c in MEAS + (["direct"] if rd == "7B" else []):
                x, y = col(rd, base, c).astype(bool), col(rd, s, c).astype(bool)
                name = "LLM-free" if c == "direct" else rd
                for gt, gv, m in groups:
                    d, lo, hi, p, up, down = mcnemar(x[m], y[m])
                    paired.append({"reader": name, "measure": c, "baseline": base, "setting": s, "group_type": gt,
                                   "group": gv, "n": int(m.sum()), "base": x[m].mean(), "with_setting": y[m].mean(),
                                   "diff": d, "ci_low": lo, "ci_high": hi, "mcnemar_p": p, "gains": up, "losses": down})
                for gt, gv, m in rw_groups:
                    d, lo, hi = wboot(types[m], y[m].astype(float) - x[m].astype(float), share)
                    paired.append({"reader": name, "measure": c, "baseline": base, "setting": s, "group_type": gt,
                                   "group": gv, "n": int(m.sum()), "base": wboot(types[m], x[m], share)[0],
                                   "with_setting": wboot(types[m], y[m], share)[0], "diff": d, "ci_low": lo,
                                   "ci_high": hi, "mcnemar_p": np.nan, "gains": np.nan, "losses": np.nan})
        if all((rd, x) in have for rd in READERS for x in (base, s)):
            for c in MEAS:                          # difference of gains: (14B gain) - (7B gain)
                g14 = col("14B", s, c).astype(float) - col("14B", base, c).astype(float)
                g7 = col("7B", s, c).astype(float) - col("7B", base, c).astype(float)
                for gt, gv, m in groups + rw_groups:
                    if gt == "reweighted":
                        d, lo, hi = wboot(types[m], (g14 - g7)[m], share)
                        b7, b14 = wboot(types[m], g7[m], share)[0], wboot(types[m], g14[m], share)[0]
                    else:
                        d, lo, hi = boot((g14 - g7)[m]); b7, b14 = g7[m].mean(), g14[m].mean()
                    paired.append({"reader": "14B - 7B (difference of gains)", "measure": c, "baseline": base,
                                   "setting": s, "group_type": gt, "group": gv, "n": int(m.sum()), "base": b7,
                                   "with_setting": b14, "diff": d, "ci_low": lo, "ci_high": hi, "mcnemar_p": np.nan,
                                   "gains": np.nan, "losses": np.nan})
    PA = pd.DataFrame(paired); PA.to_csv(out / "paired.csv", index=False)

    vs = []
    for sy, s in use:
        for c in MEAS:
            x, y = col("TimeR4", "released", c).astype(bool), col(sy, s, c).astype(bool)
            for gt, gv, m in groups:
                d, lo, hi, p, up, down = mcnemar(x[m], y[m])
                vs.append({"system": sy, "setting": s, "measure": c, "group_type": gt, "group": gv, "n": int(m.sum()),
                           "ours": y[m].mean(), "timer4": x[m].mean(), "diff": d, "ci_low": lo, "ci_high": hi,
                           "mcnemar_p": p, "ours_only": up, "timer4_only": down})
            for gt, gv, m in rw_groups:
                d, lo, hi = wboot(types[m], y[m].astype(float) - x[m].astype(float), share)
                vs.append({"system": sy, "setting": s, "measure": c, "group_type": gt, "group": gv, "n": int(m.sum()),
                           "ours": wboot(types[m], y[m], share)[0], "timer4": wboot(types[m], x[m], share)[0],
                           "diff": d, "ci_low": lo, "ci_high": hi, "mcnemar_p": np.nan, "ours_only": np.nan,
                           "timer4_only": np.nan})
    VS = pd.DataFrame(vs); VS.to_csv(out / "vs_timer4.csv", index=False)

    def verdict(lo, hi, above, zero, below):
        return above if lo > 0 else (below if hi < 0 else zero)

    lines = []
    if not a.known_only:
        def row(base, s, c="strict"):
            return PA[(PA.reader == "14B") & (PA.measure == c) & (PA.baseline == base) & (PA.setting == s)
                      & (PA.group_type == "all")].iloc[0]
        r = row("tear_window", "tear_window_date")
        lines.append("(a) 14B, tear_window_date - tear_window, strict: %+.4f [%.4f, %.4f] -> %s" % (
            r["diff"], r.ci_low, r.ci_high, verdict(r.ci_low, r.ci_high, "the stated period raises the 14B reader's "
                                                     "accuracy", "no change detected", "it lowers the accuracy")))
        r = row("hardwindow_date", "tear_window_date")
        lines.append("(a) 14B, tear_window_date - hardwindow_date, strict: %+.4f [%.4f, %.4f] -> %s" % (
            r["diff"], r.ci_low, r.ci_high, verdict(r.ci_low, r.ci_high, "ATC and TR add to the hard window with the "
                                                     "stated period for this reader", "no addition detected",
                                                     "they lower the accuracy")))
        r = row("none", "tear_window_date")
        lines.append("(a) 14B, tear_window_date - none, strict: %+.4f [%.4f, %.4f]" % (r["diff"], r.ci_low, r.ci_high))
        for c in MEAS:
            r = VS[(VS.system == "14B") & (VS.setting == "tear_window_date") & (VS.measure == c)
                   & (VS.group_type == "reweighted") & (VS.group == "test distribution")].iloc[0]
            lines.append("(c) 14B tear_window_date - TimeR4, %s, re-weighted: %.4f against %.4f, %+.4f [%.4f, %.4f] "
                         "-> %s" % (c, r.ours, r.timer4, r["diff"], r.ci_low, r.ci_high,
                                    verdict(r.ci_low, r.ci_high, "higher than TimeR4",
                                            "not distinguishable from TimeR4 at this sample size",
                                            "lower than TimeR4")))
    fmt = dict(index=False, floatfmt=".4f")
    head = SM[SM.group_type.isin(["all", "reweighted"])]
    md = ["# The 14B reader on the stated-period lists, next to TimeR4's released predictions", "",
          "Generated by `scripts/45_stronger_reader_date_report.py` (pre-registration: "
          "`results/prereg_stronger_reader_date.md`). " + f"Sample `{a.sample}`: {len(keys)} questions. " + align + ".",
          "", "strict = reader+date (first answer, exact match, date cut); list = TimeR4's repository rule (a gold "
          "answer is a substring of the joined answer list). TimeR4 = the authors' released predictions: retriever "
          "fine-tuned on MultiTQ, question rewriting with GPT-3.5, fine-tuned Llama-2 reader. Our settings are "
          "untrained: off-the-shelf retriever, rule-based reranking, off-the-shelf 4-bit reader.", "",
          "## Registered decisions", ""] + ["- " + x for x in lines] + [
          "", "## Accuracy (sample mean and re-weighted to the test distribution)", "", head.to_markdown(**fmt), "",
          "## Accuracy per group", "", SM[~SM.group_type.isin(["all", "reweighted"])].to_markdown(**fmt), "",
          "## Paired comparisons within a reader", "", PA.to_markdown(**fmt), "",
          "## Against TimeR4's released predictions on the same questions (diff = ours - TimeR4)", "",
          VS.to_markdown(**fmt), ""]
    (out / "summary.md").write_text("\n".join(md))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
    print(head[["system", "setting", "group_type", "group", "n", "strict", "strict_ci_low", "strict_ci_high", "list",
                "list_ci_low", "list_ci_high", "direct"]].round(4).to_string(index=False))
    print(VS[VS.group_type.isin(["all", "reweighted"])].round(4).to_string(index=False))
    for x in lines:
        print(x)


if __name__ == "__main__":
    main()
