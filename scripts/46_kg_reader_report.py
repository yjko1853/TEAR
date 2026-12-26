"""Readers on the KG-lookup list (pre-registration: results/prereg_kg_reader.md).

Panels (questions; systems):
  6000  cache/multitq_orig/sample_6000.json (1,000 per type): the 7B reader, the first fact of each list, TimeR4
  1200  cache/multitq_orig/sample_stronger_reader.json (200 per type, a subset of the 6,000): the 7B and the 14B reader,
        the first fact of each list, TimeR4
Lists: none, hardwindow, tear_window, hardwindow_date, tear_window_date, kgp_tear_window_date, and the lists of the
addition of 2026-12-14: kgx0_tear_window_date (the manuscript's final setting) and kgx_tear_window_date (with the tie
rule R1); kgp_hardwindow_date when a reader has read it. The first fact of every list is always scored: it needs no
reader.
Reader predictions: 7B results/qwen_ground, results/qwen_ground_date, results/kg_reader/pred; 14B
results/stronger_reader/pred, results/stronger_reader_date/pred, results/kg_reader/pred. TimeR4: the authors' released
predictions (rows in the order of cache/multitq/questions.json; question text and gold answers are checked).

Measures:
  strict      reader+date: exact match of the first answer of the first bracketed list, time answers cut to the asked
              granularity. For the system "first fact": the answer slot of the first fact of the list, exact match
              with the date cut (the manuscript's LLM-free Hit@1).
  list        TimeR4's repository rule: some gold answer is a substring of the joined answer list
              (tear.evaluation.hits.score_reader_record, hit_any_lenient). Not defined for "first fact".
Statistics: McNemar with continuity correction; paired bootstrap over questions for sample means; bootstrap with
resampling within question type for values re-weighted to the test set's type distribution; 10,000 draws, seed 0.

Outputs (results/kg_reader/): per_question_{6000,1200}.csv, summary.csv, paired.csv, between_readers.csv,
vs_first_fact.csv, vs_timer4.csv, summary.md
Run: .venv/bin/python -I scripts/46_kg_reader_report.py
     --known_only leaves out every reader output on a lookup list (values known before the run only; used to check the
     code against known numbers) and must be given another --out_dir.
A reader's predictions on a lookup list are scored only when its file is complete (7B: the 6,000 questions, 14B: the
1,200), and those on kgx0_tear_window_date only when both readers' files are complete; otherwise the setting is left
out and a note is printed.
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
BASE = ["none", "hardwindow", "tear_window", "hardwindow_date", "tear_window_date"]
KG = ["kgp_tear_window_date", "kgp_hardwindow_date", "kgx0_tear_window_date", "kgx_tear_window_date",
      "kgx0_hardwindow_date"]
LISTS = BASE + KG
MAIN = "kgp_tear_window_date"
FINAL = "kgx0_tear_window_date"
WITH_R1 = "kgx_tear_window_date"
FINAL_HW = "kgx0_hardwindow_date"
PAIRS = [("tear_window_date", MAIN), ("tear_window", MAIN), ("none", MAIN), ("hardwindow_date", MAIN),
         ("kgp_hardwindow_date", MAIN), ("hardwindow_date", "kgp_hardwindow_date"), ("tear_window", "tear_window_date"),
         (MAIN, FINAL), ("tear_window_date", FINAL), ("tear_window", FINAL), ("none", FINAL), (FINAL, WITH_R1),
         ("tear_window_date", WITH_R1), (FINAL_HW, FINAL), ("hardwindow_date", FINAL_HW),
         ("kgp_hardwindow_date", FINAL_HW)]
MODEL = {"7B": "Qwen2.5-7B-Instruct-4bit", "14B": "Qwen2.5-14B-Instruct-4bit"}
PANELS = {"6000": ("sample_6000.json", ["7B"]), "1200": ("sample_stronger_reader.json", ["7B", "14B"])}
TIMER4 = "external/TimeR4_results/unzipped/results/MultiTQ/finetuned_llama2/predictions.jsonl"
FACT = "first fact"
N_BOOT = 10000


def pred_dir(reader, s):
    if s.startswith("kg"):
        return "results/kg_reader/pred"
    if reader == "7B":
        return "results/qwen_ground_date" if s.endswith("_date") else "results/qwen_ground"
    return "results/stronger_reader_date/pred" if s.endswith("_date") else "results/stronger_reader/pred"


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


def bs_means(d):
    """Bootstrap means of d (10,000 draws, seed 0); in chunks for long vectors to keep memory low."""
    d = np.asarray(d, float); rng = np.random.default_rng(0); n = len(d)
    if n <= 2000:
        return d[rng.integers(0, n, (N_BOOT, n))].mean(1)
    out = np.empty(N_BOOT); step = 500
    for i in range(0, N_BOOT, step):
        out[i:i + step] = d[rng.integers(0, n, (step, n))].mean(1)
    return out


def mcnemar(a, b):
    """Difference b - a on the sample: mean, bootstrap 95% interval, McNemar p, only-b, only-a."""
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    b01 = int((~a & b).sum()); b10 = int((a & ~b).sum())
    p = math.erfc(math.sqrt(((abs(b01 - b10) - 1) ** 2 / max(1, b01 + b10)) / 2)) if b01 + b10 else 1.0
    d = b.astype(float) - a.astype(float); bs = bs_means(d)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, b01, b10


def boot(d):
    d = np.asarray(d, float); bs = bs_means(d)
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


def verdict(lo, hi, above, zero, below):
    return above if lo > 0 else (below if hi < 0 else zero)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default="results/kg_reader")
    ap.add_argument("--known_only", action="store_true")
    a = ap.parse_args()
    if a.known_only and a.out_dir == "results/kg_reader":
        sys.exit("--known_only needs another --out_dir")
    D = ROOT / "cache" / "multitq_orig"
    Q = {str(q["quid"]): q for q in json.load(open(D / "questions.json"))}
    share = pd.Series([q["qtype"] for q in Q.values()]).value_counts(normalize=True).to_dict()
    S = json.load(open(D / "slots_rule_v2.json"))
    order = [str(x) for x in json.load(open(D / "rerank" / "question_order.json"))["question_ids"]]
    pos = {k: i for i, k in enumerate(order)}
    F = np.load(D / "facts.npz"); V = json.load(open(D / "vocab.json")); E, T = V["entities"], V["timestamps"]
    tops = {s: np.asarray(np.load(D / "rerank" / f"{s}_{TAG}_top30_ids.npy", mmap_mode="r")[:, 0]) for s in LISTS}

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
    q0d = {str(q["quid"]): q for q in q0}
    notes = [f"TimeR4 alignment: {len(tp)} rows; question text differs in {bad_q}, gold answers differ in {bad_a}"]
    if bad_q:
        sys.exit("TimeR4 rows are not aligned with the question file")

    cache = {}

    def load(reader, s):
        if (reader, s) not in cache:
            p = ROOT / pred_dir(reader, s) / f"{s}_{TAG}__{MODEL[reader]}__k15__p-v3.jsonl"
            cache[(reader, s)] = ({json.loads(l)["quid"]: json.loads(l) for l in open(p) if l.strip()}
                                  if p.exists() else {})
        return cache[(reader, s)]

    full = {rd: [str(x) for x in json.load(open(D / PANELS[pn][0]))["quids"]] for rd, pn in (("7B", "6000"), ("14B", "1200"))}
    count = {(rd, s): sum(k in load(rd, s) for k in full[rd]) for rd in full for s in KG}
    ready = {(rd, s): (not a.known_only) and count[(rd, s)] == len(full[rd]) for rd in full for s in KG}
    if not (ready[("7B", FINAL)] and ready[("14B", FINAL)]):
        ready[("7B", FINAL)] = ready[("14B", FINAL)] = False
    if not a.known_only:
        for (rd, s), v in ready.items():
            if not v:
                notes.append(f"{rd} {s}: {count[(rd, s)]} of {len(full[rd])} predictions; not scored")

    out = ROOT / a.out_dir; out.mkdir(parents=True, exist_ok=True)
    SUM, PAI, BET, VFF, VT4, lines = [], [], [], [], [], []
    for panel, (sample, readers) in PANELS.items():
        keys = [str(x) for x in json.load(open(D / sample))["quids"]]
        bad_s = sum(Q[k]["question"] != q0d[k]["question"] or sorted(Q[k]["answers"]) != sorted(q0d[k]["answers"])
                    for k in keys)
        notes.append(f"panel {panel}: {len(keys)} questions; {bad_s} differ between cache/multitq and "
                     "cache/multitq_orig")
        if bad_s:
            sys.exit("sampled questions differ between the two question files")
        use = []
        for rd in readers:
            for s in LISTS:
                if s in KG:
                    if ready[(rd, s)]:
                        use.append((rd, s))
                    continue
                have = sum(k in load(rd, s) for k in keys)
                if have != len(keys):
                    sys.exit(f"panel {panel}: {rd} {s}: {len(keys) - have} predictions missing")
                use.append((rd, s))
        rows = []
        for rd, s in use:
            P = load(rd, s)
            for k in keys:
                q = Q[k]; rec = P[k]; st, li = score(rec["prediction"], q)
                rows.append({"system": rd, "setting": s, "quid": k, "qtype": q["qtype"], "qlabel": q["qlabel"],
                             "answer_type": q["answer_type"], "strict": st, "list": li,
                             "has_list": bool(re.search(r"\[.*\]", rec["prediction"], re.S)),
                             "copied": "copied_from" in rec})
        for s in LISTS:
            for k in keys:
                q = Q[k]; sl = S[k]["answer_slot"]; fid = int(tops[s][pos[k]])
                d = (T[int(F["t_id"][fid])][:gran(q["question"])] if sl == "timestamp"
                     else (E[int(F["o_id"][fid])] if sl == "object" else E[int(F["s_id"][fid])]))
                rows.append({"system": FACT, "setting": s, "quid": k, "qtype": q["qtype"], "qlabel": q["qlabel"],
                             "answer_type": q["answer_type"], "strict": ok(d, q), "list": np.nan, "has_list": np.nan,
                             "copied": False})
        for k in keys:
            q = Q[k]; st, li = score(timer4[k], q)
            rows.append({"system": "TimeR4", "setting": "released", "quid": k, "qtype": q["qtype"],
                         "qlabel": q["qlabel"], "answer_type": q["answer_type"], "strict": st, "list": li,
                         "has_list": bool(re.search(r"\[.*\]", timer4[k], re.S)), "copied": False})
        df = pd.DataFrame(rows)
        df.to_csv(out / f"per_question_{panel}.csv", index=False)
        table = {(sy, s): g.set_index("quid").loc[keys] for (sy, s), g in df.groupby(["system", "setting"])}
        meta = table[("TimeR4", "released")]
        types = meta.qtype.values
        groups = [("all", "all", np.ones(len(keys), bool))]
        groups += [("qtype", t, types == t) for t in sorted(set(types))]
        groups += [("qlabel", t, meta.qlabel.values == t) for t in sorted(set(meta.qlabel))]
        groups += [("answer_type", t, meta.answer_type.values == t) for t in sorted(set(meta.answer_type))]
        rw_groups = [("reweighted", "test distribution", np.ones(len(keys), bool))]
        rw_groups += [("reweighted", t, meta.qlabel.values == t) for t in sorted(set(meta.qlabel))]
        allg = groups + rw_groups

        def col(sy, s, c):
            return table[(sy, s)][c].values

        def level(x, gt, m):
            return boot(x[m]) if gt != "reweighted" else wboot(types[m], x[m], share)

        def compare(x, y, gt, m):
            """y - x on a group: value of x, value of y, difference, interval, McNemar p, only-y, only-x."""
            if gt == "reweighted":
                d, lo, hi = wboot(types[m], y[m].astype(float) - x[m].astype(float), share)
                return (wboot(types[m], x[m], share)[0], wboot(types[m], y[m], share)[0], d, lo, hi, np.nan, np.nan,
                        np.nan)
            d, lo, hi, p, up, down = mcnemar(x[m], y[m])
            return x[m].mean(), y[m].mean(), d, lo, hi, p, up, down

        systems = use + [(FACT, s) for s in LISTS] + [("TimeR4", "released")]
        for sy, s in systems:
            for gt, gv, m in allg:
                rec = {"panel": panel, "system": sy, "setting": s, "group_type": gt, "group": gv, "n": int(m.sum())}
                for c in ["strict", "list"]:
                    if sy == FACT and c == "list":
                        rec[c] = rec[c + "_ci_low"] = rec[c + "_ci_high"] = np.nan
                        continue
                    rec[c], rec[c + "_ci_low"], rec[c + "_ci_high"] = level(col(sy, s, c).astype(float), gt, m)
                rec["has_list"] = np.nan if sy == FACT else col(sy, s, "has_list").astype(float)[m].mean()
                rec["copied"] = int(col(sy, s, "copied")[m].sum())
                SUM.append(rec)

        have = set(systems)
        for base, s in PAIRS:
            for sy in readers + [FACT]:
                if (sy, base) not in have or (sy, s) not in have:
                    continue
                for c in (["strict"] if sy == FACT else ["strict", "list"]):
                    x, y = col(sy, base, c).astype(bool), col(sy, s, c).astype(bool)
                    for gt, gv, m in allg:
                        bx, by, d, lo, hi, p, up, down = compare(x, y, gt, m)
                        PAI.append({"panel": panel, "reader": sy, "measure": c, "baseline": base, "setting": s,
                                    "group_type": gt, "group": gv, "n": int(m.sum()), "base": bx, "with_setting": by,
                                    "diff": d, "ci_low": lo, "ci_high": hi, "mcnemar_p": p, "gains": up,
                                    "losses": down})
            if panel == "1200" and all((rd, z) in have for rd in ("7B", "14B") for z in (base, s)):
                for c in ["strict", "list"]:                # difference of gains: (14B gain) - (7B gain)
                    g14 = col("14B", s, c).astype(float) - col("14B", base, c).astype(float)
                    g7 = col("7B", s, c).astype(float) - col("7B", base, c).astype(float)
                    for gt, gv, m in allg:
                        if gt == "reweighted":
                            d, lo, hi = wboot(types[m], (g14 - g7)[m], share)
                            b7, b14 = wboot(types[m], g7[m], share)[0], wboot(types[m], g14[m], share)[0]
                        else:
                            d, lo, hi = boot((g14 - g7)[m]); b7, b14 = g7[m].mean(), g14[m].mean()
                        PAI.append({"panel": panel, "reader": "14B - 7B (difference of gains)", "measure": c,
                                    "baseline": base, "setting": s, "group_type": gt, "group": gv, "n": int(m.sum()),
                                    "base": b7, "with_setting": b14, "diff": d, "ci_low": lo, "ci_high": hi,
                                    "mcnemar_p": np.nan, "gains": np.nan, "losses": np.nan})

        if panel == "1200":                                 # 14B against 7B on the same list
            for s in LISTS:
                if ("7B", s) not in have or ("14B", s) not in have:
                    continue
                for c in ["strict", "list"]:
                    x, y = col("7B", s, c).astype(bool), col("14B", s, c).astype(bool)
                    for gt, gv, m in allg:
                        bx, by, d, lo, hi, p, up, down = compare(x, y, gt, m)
                        BET.append({"panel": panel, "setting": s, "measure": c, "group_type": gt, "group": gv,
                                    "n": int(m.sum()), "r7b": bx, "r14b": by, "diff": d, "ci_low": lo, "ci_high": hi,
                                    "mcnemar_p": p, "only_14b": up, "only_7b": down})

        for rd, s in use:                                   # reader against the first fact (reader - first fact)
            for fs in dict.fromkeys([s] + ([MAIN, FINAL] if s == "tear_window_date" else [])):
                for c in ["strict", "list"]:
                    x, y = col(FACT, fs, "strict").astype(bool), col(rd, s, c).astype(bool)
                    for gt, gv, m in allg:
                        bx, by, d, lo, hi, p, up, down = compare(x, y, gt, m)
                        VFF.append({"panel": panel, "reader": rd, "reader_setting": s, "fact_setting": fs,
                                    "measure": c, "group_type": gt, "group": gv, "n": int(m.sum()), "first_fact": bx,
                                    "reader_value": by, "diff": d, "ci_low": lo, "ci_high": hi, "mcnemar_p": p,
                                    "reader_only": up, "fact_only": down})

        for sy, s in use + [(FACT, z) for z in LISTS]:      # against TimeR4 (ours - TimeR4)
            for c in ["strict", "list"]:
                x = col("TimeR4", "released", c).astype(bool)
                y = col(sy, s, "strict" if sy == FACT else c).astype(bool)
                name = c if sy != FACT else ("exact_vs_strict" if c == "strict" else "exact_vs_list")
                for gt, gv, m in allg:
                    bx, by, d, lo, hi, p, up, down = compare(x, y, gt, m)
                    VT4.append({"panel": panel, "system": sy, "setting": s, "measure": name, "group_type": gt,
                                "group": gv, "n": int(m.sum()), "ours": by, "timer4": bx, "diff": d, "ci_low": lo,
                                "ci_high": hi, "mcnemar_p": p, "ours_only": up, "timer4_only": down})

        # registered decisions of this panel
        pa = pd.DataFrame(PAI); vf = pd.DataFrame(VFF); vt = pd.DataFrame(VT4)
        for rd in readers:
            if (rd, MAIN) not in have or (panel == "1200" and rd == "7B"):
                continue
            tag = f"{rd}, {len(keys)} questions"
            r = pa[(pa.panel == panel) & (pa.reader == rd) & (pa.measure == "strict") & (pa.setting == MAIN)]
            x = r[(r.baseline == "tear_window_date") & (r.group_type == "all")].iloc[0]
            w = r[(r.baseline == "tear_window_date") & (r.group == "test distribution")].iloc[0]
            lines.append("(a) %s, kgp_tear_window_date - tear_window_date, strict: %+.4f [%.4f, %.4f] -> %s "
                         "(re-weighted %+.4f [%.4f, %.4f])" % (
                             tag, x["diff"], x.ci_low, x.ci_high,
                             verdict(x.ci_low, x.ci_high, "the lookup list raises the reader's accuracy",
                                     "no change detected", "the lookup list lowers the reader's accuracy"),
                             w["diff"], w.ci_low, w.ci_high))
            for b in ("tear_window", "none"):
                x = r[(r.baseline == b) & (r.group_type == "all")].iloc[0]
                lines.append("(a) %s, kgp_tear_window_date - %s, strict: %+.4f [%.4f, %.4f]" % (
                    tag, b, x["diff"], x.ci_low, x.ci_high))
            x = vf[(vf.panel == panel) & (vf.reader == rd) & (vf.reader_setting == MAIN) & (vf.fact_setting == MAIN)
                   & (vf.measure == "strict") & (vf.group == "test distribution")].iloc[0]
            lines.append("(b) %s, reader - first fact of kgp_tear_window_date, strict, re-weighted: %.4f against "
                         "%.4f, %+.4f [%.4f, %.4f] -> %s" % (
                             tag, x.reader_value, x.first_fact, x["diff"], x.ci_low, x.ci_high,
                             verdict(x.ci_low, x.ci_high,
                                     "the reader answers more questions than the first fact of the lookup list",
                                     "not distinguishable at this sample size",
                                     "the reader answers fewer questions than the first fact of the lookup list")))
            for c in ["strict", "list"]:
                x = vt[(vt.panel == panel) & (vt.system == rd) & (vt.setting == MAIN) & (vt.measure == c)
                       & (vt.group == "test distribution")].iloc[0]
                lines.append("(c) %s, kgp_tear_window_date - TimeR4, %s, re-weighted: %.4f against %.4f, %+.4f "
                             "[%.4f, %.4f] -> %s" % (
                                 tag, c, x.ours, x.timer4, x["diff"], x.ci_low, x.ci_high,
                                 verdict(x.ci_low, x.ci_high, "higher than TimeR4",
                                         "not distinguishable from TimeR4 at this sample size", "lower than TimeR4")))
            if (rd, "kgp_hardwindow_date") in have:
                x = r[(r.baseline == "kgp_hardwindow_date") & (r.group_type == "all")].iloc[0]
                lines.append("(f) %s, kgp_tear_window_date - kgp_hardwindow_date, strict: %+.4f [%.4f, %.4f] -> %s" % (
                    tag, x["diff"], x.ci_low, x.ci_high,
                    verdict(x.ci_low, x.ci_high, "ATC and TR add to the lookup with the hard window for the 7B reader",
                            "no addition detected", "ATC and TR lower the accuracy")))

            if (rd, FINAL) not in have:
                continue
            r = pa[(pa.panel == panel) & (pa.reader == rd) & (pa.measure == "strict") & (pa.setting == FINAL)]
            for b, name, w3 in ((MAIN, "(g)", ("the follow-up rules raise the reader's accuracy", "no change detected",
                                              "the follow-up rules lower the reader's accuracy")),
                                ("tear_window_date", "(h)", ("the final lookup list raises the reader's accuracy",
                                                             "no change detected",
                                                             "the final lookup list lowers the reader's accuracy"))):
                x = r[(r.baseline == b) & (r.group_type == "all")].iloc[0]
                w = r[(r.baseline == b) & (r.group == "test distribution")].iloc[0]
                lines.append("%s %s, kgx0_tear_window_date - %s, strict: %+.4f [%.4f, %.4f] -> %s (re-weighted %+.4f "
                             "[%.4f, %.4f])" % (name, tag, b, x["diff"], x.ci_low, x.ci_high,
                                                verdict(x.ci_low, x.ci_high, *w3), w["diff"], w.ci_low, w.ci_high))
            for b in ("tear_window", "none"):
                x = r[(r.baseline == b) & (r.group_type == "all")].iloc[0]
                lines.append("(h) %s, kgx0_tear_window_date - %s, strict: %+.4f [%.4f, %.4f]" % (
                    tag, b, x["diff"], x.ci_low, x.ci_high))
            x = vf[(vf.panel == panel) & (vf.reader == rd) & (vf.reader_setting == FINAL) & (vf.fact_setting == FINAL)
                   & (vf.measure == "strict") & (vf.group == "test distribution")].iloc[0]
            lines.append("(i) %s, reader - first fact of kgx0_tear_window_date, strict, re-weighted: %.4f against "
                         "%.4f, %+.4f [%.4f, %.4f] -> %s" % (
                             tag, x.reader_value, x.first_fact, x["diff"], x.ci_low, x.ci_high,
                             verdict(x.ci_low, x.ci_high,
                                     "the reader answers more questions than the first fact of the lookup list",
                                     "not distinguishable at this sample size",
                                     "the reader answers fewer questions than the first fact of the lookup list")))
            for c in ["strict", "list"]:
                x = vt[(vt.panel == panel) & (vt.system == rd) & (vt.setting == FINAL) & (vt.measure == c)
                       & (vt.group == "test distribution")].iloc[0]
                lines.append("(j) %s, kgx0_tear_window_date - TimeR4, %s, re-weighted: %.4f against %.4f, %+.4f "
                             "[%.4f, %.4f] -> %s" % (
                                 tag, c, x.ours, x.timer4, x["diff"], x.ci_low, x.ci_high,
                                 verdict(x.ci_low, x.ci_high, "higher than TimeR4",
                                         "not distinguishable from TimeR4 at this sample size", "lower than TimeR4")))
            if (rd, WITH_R1) in have:
                r1 = pa[(pa.panel == panel) & (pa.reader == rd) & (pa.measure == "strict") & (pa.setting == WITH_R1)
                        & (pa.baseline == FINAL) & (pa.group_type == "all")].iloc[0]
                lines.append("(l) %s, kgx_tear_window_date - kgx0_tear_window_date, strict: %+.4f [%.4f, %.4f] -> %s" % (
                    tag, r1["diff"], r1.ci_low, r1.ci_high,
                    verdict(r1.ci_low, r1.ci_high, "the listing-order tie rule raises the 7B reader's accuracy",
                            "no change detected", "it lowers the accuracy")))
            if (rd, FINAL_HW) in have:
                r2 = pa[(pa.panel == panel) & (pa.reader == rd) & (pa.measure == "strict") & (pa.setting == FINAL)
                        & (pa.baseline == FINAL_HW) & (pa.group_type == "all")].iloc[0]
                lines.append("(m) %s, kgx0_tear_window_date - kgx0_hardwindow_date, strict: %+.4f [%.4f, %.4f] -> %s" % (
                    tag, r2["diff"], r2.ci_low, r2.ci_high,
                    verdict(r2.ci_low, r2.ci_high,
                            "ATC and TR add to the final lookup list with the hard window for the 7B reader",
                            "no addition detected", "ATC and TR lower the accuracy")))

    SM = pd.DataFrame(SUM); SM.to_csv(out / "summary.csv", index=False)
    PA = pd.DataFrame(PAI); PA.to_csv(out / "paired.csv", index=False)
    BE = pd.DataFrame(BET); BE.to_csv(out / "between_readers.csv", index=False)
    VF = pd.DataFrame(VFF); VF.to_csv(out / "vs_first_fact.csv", index=False)
    VT = pd.DataFrame(VT4); VT.to_csv(out / "vs_timer4.csv", index=False)

    fmt = dict(index=False, floatfmt=".4f")
    head = SM[SM.group_type.isin(["all", "reweighted"])]
    md = ["# The 7B and the 14B reader on the KG-lookup list", "",
          "Generated by `scripts/46_kg_reader_report.py` (pre-registration: `results/prereg_kg_reader.md`).", ""]
    md += ["- " + x for x in notes]
    md += ["", "strict = reader+date (first answer, exact match, date cut); for the system `first fact` the answer "
           "slot of the first fact of the list, exact match with the date cut (no LLM). list = TimeR4's repository "
           "rule (a gold answer is a substring of the joined answer list). TimeR4 = the authors' released "
           "predictions: retriever fine-tuned on MultiTQ, question rewriting with GPT-3.5, fine-tuned Llama-2 reader. "
           "Our settings are untrained.", "", "## Registered decisions", ""]
    md += ["- " + x for x in lines] or ["(no reader output on a lookup list was scored)"]
    md += ["", "## Accuracy (sample mean and re-weighted to the test distribution)", "", head.to_markdown(**fmt), "",
           "## Accuracy per group", "", SM[~SM.group_type.isin(["all", "reweighted"])].to_markdown(**fmt), "",
           "## Paired comparisons between lists (second minus first)", "", PA.to_markdown(**fmt), "",
           "## 14B against 7B on the same list (1,200 questions)", "",
           BE.to_markdown(**fmt) if len(BE) else "(not available)", "",
           "## Reader against the first fact (reader - first fact)", "", VF.to_markdown(**fmt), "",
           "## Against TimeR4's released predictions on the same questions (ours - TimeR4)", "",
           VT.to_markdown(**fmt), ""]
    (out / "summary.md").write_text("\n".join(md))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 300)
    for x in notes:
        print(x)
    print(head[["panel", "system", "setting", "group_type", "group", "n", "strict", "strict_ci_low", "strict_ci_high",
                "list", "list_ci_low", "list_ci_high"]].round(4).to_string(index=False))
    for x in lines:
        print(x)


if __name__ == "__main__":
    main()
