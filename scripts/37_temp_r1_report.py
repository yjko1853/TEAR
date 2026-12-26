"""Plug-in experiment on Temp-R1 (results/prereg_plugin_strong_system.md), stage 4: scores and paired tests.

Reads <pred_dir>/<arm>.jsonl (scripts/36) and writes to <out_dir> (default results/plugin_strong_system/):
  per_question.csv   one row per (arm, question): the three measures and the process diagnostics
  summary.csv        arm x group: n, em (primary), sys (Temp-R1's own rule), em_date; re-weighted rows
  paired.csv         each TEAR arm vs none, per group and measure: difference, bootstrap 95% interval, bootstrap p,
                     McNemar p, discordant counts (questions answered in both arms)
  diagnostics.csv    searches per question, changed search calls, shown facts that contain a gold answer, format
                     validity, token-cap hits, truncated contexts, seconds
  summary.md         the same tables in Markdown

Measures (fixed in the pre-registration):
  em       tear.text.exact_match of the final answer with '_' read as a space (primary)
  sys      Temp-R1's qa_em_format.em_check: some normalised gold answer is a substring of the answer
           (tear.text.lenient_match applies the same normalisation: lower case, no punctuation, no articles)
  sys_us   sys with '_' read as a space (added to the registration before any output of the system existed)
  em_date  em with a time answer cut to the granularity the question asks (the manuscript's reader+date)
Run: .venv/bin/python -I scripts/37_temp_r1_report.py --pred_dir results/plugin_strong_system/pred
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tear.evaluation.significance import mcnemar, paired_bootstrap  # noqa: E402
from tear.paths import CACHE, RESULTS  # noqa: E402
from tear.text import exact_match, lenient_match, match  # noqa: E402

TAGS = "plan|think|search|information|filter|rank|answer"


def gran(q: str) -> int:
    ql = q.lower()
    return 4 if re.search(r"\byear\b", ql) else (7 if re.search(r"\bmonth\b", ql) else 10)


def cut_date(p: str, q: str) -> str:
    """scripts/18_final_reader_report.py cut_date."""
    m = re.search(r"(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?", p)
    if not m:
        return p
    s = m.group(1) + ("-" + m.group(2) if m.group(2) else "") + ("-" + m.group(3) if m.group(3) else "")
    g = gran(q)
    return s[:g] if len(s) >= g else p


def is_valid_sequence(content: str) -> bool:
    """Temp-R1's qa_em_format.is_valid_sequence on the assistant text (balanced tags in an allowed order)."""
    for tag in TAGS.split("|"):
        if len(re.findall(f"<{tag}>", content)) != len(re.findall(f"</{tag}>", content)):
            return False
    state = "start"
    for part in re.split(rf"(</?(?:{TAGS})>)", content):
        if not part.strip():
            continue
        if re.match(rf"</?(?:{TAGS})>", part):
            if part == "<plan>" and state == "start":
                state = "in_plan"
            elif part == "</plan>" and state == "in_plan":
                state = "after_plan"
            elif part == "<think>" and state in ("after_plan", "information", "after_rank", "after_filter",
                                                 "after_search"):
                state = "in_think"
            elif part == "</think>" and state == "in_think":
                state = "after_think"
            elif part == "<search>" and state in ("after_plan", "after_think"):
                state = "in_search"
            elif part == "</search>" and state == "in_search":
                state = "after_search"
            elif part == "<information>" and state == "after_search":
                state = "in_information"
            elif part == "</information>" and state == "in_information":
                state = "information"
            elif part == "<filter>" and state in ("after_think", "information"):
                state = "in_filter"
            elif part == "</filter>" and state == "in_filter":
                state = "after_filter"
            elif part == "<rank>" and state in ("after_filter", "after_think", "information"):
                state = "in_rank"
            elif part == "</rank>" and state == "in_rank":
                state = "after_rank"
            elif part == "<answer>" and state in ("after_think", "after_rank", "after_filter", "information"):
                state = "in_answer"
            elif part == "</answer>" and state == "in_answer":
                state = "end"
            else:
                return False
        elif state not in ("in_plan", "in_think", "in_search", "in_information", "in_filter", "in_rank",
                           "in_answer") and len(part.strip()) > 5:
            return False
    return state == "end"


def score(r: dict) -> dict:
    pred = r["prediction"] or ""
    p = pred.replace("_", " ")
    info = " ".join(re.findall(r"<information>(.*?)</information>", r["assistant"], re.DOTALL)).replace("_", " ")
    calls = r["searches"]
    return {"arm": r["arm"], "quid": r["quid"], "qtype": r["qtype"], "qlabel": r["qlabel"],
            "answer_type": r["answer_type"], "prediction": pred,
            "em": exact_match(p, r["answers"]), "sys": lenient_match(pred, r["answers"]),
            "sys_us": lenient_match(p, r["answers"]),
            "em_date": exact_match(cut_date(p, r["question"]) if r["answer_type"] == "time" else p, r["answers"]),
            "answered": r["prediction"] is not None, "valid_format": is_valid_sequence(r["assistant"]),
            "n_search": len(calls), "n_changed": sum(c["changed"] for c in calls),
            "shown_has_answer": any(match(info, a) for a in r["answers"]),
            "cap_hit": any(t["cap"] for t in r["turns"]), "truncated": r["truncated"],
            "n_new_tokens": sum(t["n"] for t in r["turns"]), "secs": r["secs"],
            "all_cached": all(t["cached"] for t in r["turns"])}


def weighted(df: pd.DataFrame, col: str, share: dict) -> float:
    g = df.groupby("qtype")[col].mean()
    return float(sum(g[t] * share[t] for t in g.index) / sum(share[t] for t in g.index))


def weighted_boot(d: pd.DataFrame, col_a: str, col_b: str, share: dict, n_boot: int = 10000, seed: int = 0):
    """Stratified paired bootstrap of the re-weighted difference (resampling within question type)."""
    rng = np.random.default_rng(seed)
    tot = np.zeros(n_boot); wsum = 0.0; point = 0.0
    for t, g in d.groupby("qtype"):
        x = g[col_b].values.astype(float) - g[col_a].values.astype(float)
        idx = rng.integers(0, len(x), (n_boot, len(x)))
        tot += share[t] * x[idx].mean(1); point += share[t] * x.mean(); wsum += share[t]
    tot /= wsum
    return point / wsum, float(np.percentile(tot, 2.5)), float(np.percentile(tot, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--baseline", default="none")
    args = ap.parse_args()
    pred_dir = Path(args.pred_dir)
    out = Path(args.out_dir) if args.out_dir else RESULTS / "plugin_strong_system"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(pred_dir.glob("*.jsonl")):
        rows += [score(json.loads(l)) for l in p.read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    arms = [a for a in [args.baseline] + sorted(set(df.arm) - {args.baseline}) if a in set(df.arm)]
    # paired set: questions answered by every arm that is complete enough to compare with the baseline
    qs_all = json.loads((CACHE / "multitq_orig" / "questions.json").read_text())
    share = pd.Series([q["qtype"] for q in qs_all]).value_counts().to_dict()
    df.to_csv(out / "per_question.csv", index=False)
    measures = ["em", "sys", "sys_us", "em_date"]
    groups = [("all", None)] + [("qtype", t) for t in sorted(df.qtype.unique())] + \
             [("qlabel", t) for t in sorted(df.qlabel.unique())] + \
             [("answer_type", t) for t in sorted(df.answer_type.unique())]
    base_q = set(df[df.arm == args.baseline].quid)
    summ, paired, diag = [], [], []
    for arm in arms:
        d = df[df.arm == arm]
        for gt, gv in groups:
            g = d if gv is None else d[d[gt] == gv]
            if len(g):
                summ.append({"arm": arm, "group_type": gt, "group": gv or "all", "n": len(g),
                             **{m: g[m].mean() for m in measures}})
        if d.qtype.nunique() == len(share):
            summ.append({"arm": arm, "group_type": "reweighted", "group": "test distribution", "n": len(d),
                         **{m: weighted(d, m, share) for m in measures}})
        calls = d.n_search.sum()
        diag.append({"arm": arm, "n": len(d), "answered": d.answered.mean(), "valid_format": d.valid_format.mean(),
                     "searches_per_question": d.n_search.mean(),
                     "search_calls_changed": d.n_changed.sum() / calls if calls else np.nan,
                     "questions_with_changed_call": (d.n_changed > 0).mean(),
                     "shown_facts_contain_gold": d.shown_has_answer.mean(), "cap_hits": int(d.cap_hit.sum()),
                     "truncated_contexts": int(d.truncated.sum()), "new_tokens_per_question": d.n_new_tokens.mean(),
                     "secs_per_question": d.secs.mean(), "fully_cached_trajectories": int(d.all_cached.sum())})
    for arm in arms[1:]:
        a = df[df.arm == args.baseline].set_index("quid"); b = df[df.arm == arm].set_index("quid")
        common = [k for k in a.index if k in b.index]
        a, b = a.loc[common], b.loc[common]
        for gt, gv in groups:
            m_ = np.ones(len(a), bool) if gv is None else (a[gt] == gv).values
            if not m_.any():
                continue
            for meas in measures + ["shown_has_answer"]:
                x, y = a[meas].values[m_], b[meas].values[m_]
                mc, bs = mcnemar(x, y), paired_bootstrap(x, y)
                paired.append({"arm": arm, "baseline": args.baseline, "group_type": gt, "group": gv or "all",
                               "measure": meas, "n": int(m_.sum()), "base": x.mean(), "with_arm": y.mean(),
                               "diff": bs["diff"], "ci_low": bs["ci_low"], "ci_high": bs["ci_high"],
                               "bootstrap_p": bs["p_value"], "mcnemar_p": mc["p_value"],
                               "gains": mc["n01"], "losses": mc["n10"]})
        if a.qtype.nunique() == len(share):
            j = a[["qtype"]].copy()
            for meas in measures:
                j["a"], j["b"] = a[meas].values, b[meas].values
                pt, lo, hi = weighted_boot(j, "a", "b", share)
                paired.append({"arm": arm, "baseline": args.baseline, "group_type": "reweighted",
                               "group": "test distribution", "measure": meas, "n": len(j),
                               "base": weighted(a, meas, share), "with_arm": weighted(b, meas, share), "diff": pt,
                               "ci_low": lo, "ci_high": hi, "bootstrap_p": np.nan, "mcnemar_p": np.nan,
                               "gains": np.nan, "losses": np.nan})
    S, P, D = pd.DataFrame(summ), pd.DataFrame(paired), pd.DataFrame(diag)
    S.to_csv(out / "summary.csv", index=False); D.to_csv(out / "diagnostics.csv", index=False)
    if len(P):
        P.to_csv(out / "paired.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    md = ["# Temp-R1 with and without TEAR in its search calls", "",
          f"Predictions: `{pred_dir}`; baseline questions: {len(base_q)}.", "", "## Accuracy", "",
          S.round(4).to_markdown(index=False), ""]
    if len(P):
        md += ["## Paired comparison with the baseline", "", P.round(4).to_markdown(index=False), ""]
    md += ["## Process diagnostics", "", D.round(4).to_markdown(index=False), ""]
    (out / "summary.md").write_text("\n".join(md))
    print(S.round(4).to_string(index=False))
    if len(P):
        print(P[P.measure.isin(["em", "sys", "sys_us"])].round(4).to_string(index=False))
    print(D.round(4).T.to_string())


if __name__ == "__main__":
    main()
