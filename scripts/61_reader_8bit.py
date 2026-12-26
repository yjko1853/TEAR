"""Q8 of results/prereg_review3_ce_quant.md: the 7B reader with 8-bit weights next to the paper's 4-bit reader.

  .venv-mlx/bin/python -I scripts/61_reader_8bit.py read_heada     (MLX, resumable: TEAR+GC+DR lists, head prompt)
  .venv-mlx/bin/python -I scripts/07_read_with_llm.py ...          (v3 prompts for none / tear_window; see logs/run_reader_8bit.sh)
  .venv/bin/python -I scripts/61_reader_8bit.py score              (CPU: values, paired tests, registered verdicts)

The 1,200 questions of cache/multitq_orig/sample_stronger_reader.json (a subset of the 6,000-question sample). The head
prompts are the saved strings of results/dirrel_reader/prompts.json; the v3 prompts are built by scripts/07 exactly as for
the 4-bit runs. Greedy decoding, 48 new tokens. Scoring: scripts/46_kg_reader_report.py score (first answer, date cut).
Outputs: results/reader_8bit/{pred/*.jsonl, per_question.csv, summary.csv, paired.csv, decisions.txt}.
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

D = ROOT / "cache" / "multitq_orig"
OUT = ROOT / "results" / "reader_8bit"
TAG = "rule_v2_ground_exact_anydate"
M8, M4 = "mlx-community/Qwen2.5-7B-Instruct-8bit", "mlx-community/Qwen2.5-7B-Instruct-4bit"
DR = "kgx0_tear_window_date_dr"
SAMPLE = "sample_stronger_reader.json"


def pred_path(setting, prompt, model):
    name = f"{setting}_{TAG}__{Path(model).name}__k15__p-{prompt}.jsonl"
    if model == M8:
        return OUT / "pred" / name
    if setting == DR:
        return ROOT / "results" / "dirrel_reader" / "pred" / name
    return ROOT / "results" / "qwen_ground" / name


SETS = [("none", "v3"), ("tear_window", "v3"), (DR, "heada")]


def read_heada():
    from tear.reader.mlx_reader import MLXReader, select_questions
    Q = {str(q["quid"]): q for q in json.load(open(D / "questions.json"))}
    recs = {r["quid"]: r for r in json.load(open(ROOT / "results" / "dirrel_reader" / "prompts.json"))}
    keys = select_questions([str(x) for x in json.load(open(D / SAMPLE))["quids"]])
    path = pred_path(DR, "heada", M8); path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["quid"] for l in open(path) if l.strip()} if path.exists() else set()
    todo = [k for k in keys if k not in done]
    print(f"8-bit {DR} heada: {len(done)} done, {len(todo)} to read", flush=True)
    if not todo:
        return
    reader = MLXReader(M8, 48); t0 = time.time()
    with path.open("a") as fo:
        for n, k in enumerate(todo, 1):
            pred = reader.answer(recs[k]["prompts"][DR]["heada"]); q = Q[k]
            fo.write(json.dumps({"quid": k, "prediction": pred, "answers": q["answers"], "qtype": q["qtype"],
                                 "qlabel": q["qlabel"], "answer_type": q["answer_type"]}, ensure_ascii=False) + "\n")
            fo.flush()
            if n % 100 == 0:
                print(f"  {n} read, {(time.time() - t0) / n:.2f} s/prompt", flush=True)
    print(f"finished in {time.time() - t0:.0f}s", flush=True)


def score():
    import numpy as np
    import pandas as pd
    spec = importlib.util.spec_from_file_location("m46", ROOT / "scripts" / "46_kg_reader_report.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    Q = {str(q["quid"]): q for q in json.load(open(D / "questions.json"))}
    share = pd.Series([q["qtype"] for q in Q.values()]).value_counts(normalize=True)
    keys = [str(x) for x in json.load(open(D / SAMPLE))["quids"]]
    k6000 = [str(x) for x in json.load(open(D / "sample_6000.json"))["quids"]]
    load = lambda f: {json.loads(l)["quid"]: json.loads(l)["prediction"] for l in open(f) if l.strip()}
    notes, rows = [], []
    # sanity: the 4-bit v3 values of the paper on the 6,000 questions (0.309 / 0.386, reader with the date cut)
    for s, want in (("none", 0.309), ("tear_window", 0.386)):
        p = load(pred_path(s, "v3", M4)); v = np.mean([m.score(p[k], Q[k])[0] for k in k6000])
        assert round(v, 3) == want, f"4-bit {s} on 6,000: {v:.4f} does not reproduce {want}"
        notes.append(f"check: 4-bit {s} v3 on the 6,000 questions {v:.4f} reproduces {want}")
    V = {}
    for s, pr in SETS:
        for mod, name in ((M4, "4bit"), (M8, "8bit")):
            f = pred_path(s, pr, mod)
            p = load(f) if f.exists() else {}
            if not set(keys) <= set(p):
                notes.append(f"{name} {s} {pr}: {len(set(keys) & set(p))} of {len(keys)} predictions; not scored"); continue
            V[(s, name)] = np.array([m.score(p[k], Q[k])[0] for k in keys], bool)
            for k, v in zip(keys, V[(s, name)]):
                rows.append({"setting": s, "prompt": pr, "weights": name, "quid": k, "qtype": Q[k]["qtype"],
                             "qlabel": Q[k]["qlabel"], "answer_type": Q[k]["answer_type"], "hit1": bool(v)})
    PQ = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); PQ.to_csv(OUT / "per_question.csv", index=False)
    qt = np.array([Q[k]["qtype"] for k in keys])
    rw = lambda v: float(sum(share[t] * v[qt == t].mean() for t in share.index))
    SU = pd.DataFrame([{"setting": s, "weights": w, "n": len(v), "hit1": v.mean(), "hit1_reweighted": rw(v),
                        "Multiple": v[np.array([Q[k]["qlabel"] == "Multiple" for k in keys])].mean()}
                       for (s, w), v in V.items()])
    SU.to_csv(OUT / "summary.csv", index=False)
    rng_boot = lambda d: (lambda r: np.array([d[r.integers(0, len(d), len(d))].mean() for _ in range(10000)]))(np.random.default_rng(0))
    pr = []

    def add(name, d, extra=None):
        b = rng_boot(d.astype(float)); lo, hi = np.percentile(b, [2.5, 97.5])
        pr.append({"comparison": name, "n": len(d), "diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
                   **(extra or {})})
        return float(d.mean()), float(lo), float(hi)

    def mc(a, b):
        from tear.evaluation.significance import mcnemar
        r = mcnemar(a, b); return {"gains": r["n01"], "losses": r["n10"], "mcnemar_p": r["p_value"]}

    res = {}
    for w in ("4bit", "8bit"):
        if ("none", w) in V and ("tear_window", w) in V:
            a, b = V[("none", w)], V[("tear_window", w)]
            res[f"gain_{w}"] = add(f"{w}: tear_window - none", b.astype(int) - a.astype(int), mc(a, b))
    if all(x in V for x in [("none", "4bit"), ("tear_window", "4bit"), ("none", "8bit"), ("tear_window", "8bit")]):
        dd = (V[("tear_window", "8bit")].astype(int) - V[("none", "8bit")].astype(int)) - \
             (V[("tear_window", "4bit")].astype(int) - V[("none", "4bit")].astype(int))
        res["dd"] = add("difference of gains: 8bit - 4bit", dd)
    for s, _ in SETS:
        if (s, "4bit") in V and (s, "8bit") in V:
            a, b = V[(s, "4bit")], V[(s, "8bit")]
            res[f"w_{s}"] = add(f"{s}: 8bit - 4bit", b.astype(int) - a.astype(int), mc(a, b))
    PR = pd.DataFrame(pr); PR.to_csv(OUT / "paired.csv", index=False)
    dec = list(notes)
    if "gain_8bit" in res:
        d, lo, hi = res["gain_8bit"]
        dec.append(f"(Q8a) 8-bit gain of tear_window over none {d:+.4f} [{lo:+.4f}, {hi:+.4f}] -> "
                   + ("supported: positive" if lo > 0 else "not supported"))
    if "dd" in res:
        d, lo, hi = res["dd"]
        same = abs(d) < 0.03 and lo > -0.05 and hi < 0.05
        dec.append(f"(Q8b) difference of gains 8bit - 4bit {d:+.4f} [{lo:+.4f}, {hi:+.4f}] -> "
                   + ("quantisation does not change the gain" if same else "not shown to be unchanged"))
    for s, _ in SETS:
        if f"w_{s}" in res:
            d, lo, hi = res[f"w_{s}"]; dec.append(f"(Q8c) {s}: 8bit - 4bit {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    (OUT / "decisions.txt").write_text("\n".join(dec) + "\n")
    print(SU.round(4).to_string(index=False)); print(PR.round(4).to_string(index=False)); print("\n".join(dec))


if __name__ == "__main__":
    {"read_heada": read_heada, "score": score}[sys.argv[1]]()
