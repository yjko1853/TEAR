"""Second, independent meaning judge for the paraphrases (results/prereg_review5_second_judge.md, 2026-12-24 21:42).

  .venv-mlx/bin/python -I scripts/63_second_judge.py judge   (MLX, resumable; writes results/paraphrase_judge_qwen8.csv)
  .venv/bin/python -I scripts/63_second_judge.py score       (agreement and TEAR+GC+DR on the subsets;
                                                              writes results/paraphrase_second_judge_summary.csv)
"""
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
INP = ROOT / "results" / "paraphrase_judge_input.csv"
OUT = ROOT / "results" / "paraphrase_judge_qwen8.csv"
CLAUDE = ROOT / "results" / "paraphrase_judge.csv"
SUMMARY = ROOT / "results" / "paraphrase_second_judge_summary.csv"
MODEL = "mlx-community/Qwen2.5-7B-Instruct-8bit"
PROMPT = ("Here are two versions of a question about events.\n"
          "A: {original}\n"
          "B: {paraphrase}\n"
          "Do A and B ask for the same answer, with the same time constraint (the same order, such as first or last, "
          "and the same relation, such as before or after, to the same event)? Answer with one word: yes or no.")


def parse(raw: str) -> str:
    s = "".join(c for c in raw.strip().lower() if c.isalpha() or c == " ").strip()
    return "yes" if s.startswith("yes") else "no" if s.startswith("no") else "unclear"


def judge():
    from tear.reader.mlx_reader import MLXReader
    rows = list(csv.DictReader(open(INP)))
    done = {r["quid"] for r in csv.DictReader(open(OUT))} if OUT.exists() else set()
    rd = MLXReader(MODEL, max_tokens=3)
    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["quid", "raw", "same_meaning"])
        t0 = time.time()
        for i, r in enumerate(rows):
            if r["quid"] in done:
                continue
            raw = rd.answer(PROMPT.format(original=r["original"], paraphrase=r["paraphrase"]))
            w.writerow([r["quid"], raw.strip(), parse(raw)]); f.flush()
            if i % 50 == 0:
                print(f"{i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    print("judge done")


def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in ("yes", "no"))
    return po, (po - pe) / (1 - pe)


def score():
    import numpy as np
    import pandas as pd
    from tear.evaluation.hits import llmfree_rows
    TAG = "rule_v2_ground_exact_anydate"; D0 = ROOT / "cache/multitq_orig"; Dp = ROOT / "cache/multitq_para"

    def load(D):
        q = {str(x["quid"]): x for x in json.load(open(D / "questions.json"))}
        order = [str(x) for x in json.load(open(D / "rerank" / "question_order.json"))["question_ids"]]
        return (q, {k: i for i, k in enumerate(order)}, json.load(open(D / "slots_rule_v2.json")),
                np.load(D / "facts.npz"), json.load(open(D / "vocab.json")))

    q0, pos0, s0, F0, v0 = load(D0); qp, posp, sp, Fp, vp = load(Dp)
    cl = {r["quid"]: r["same_meaning"].strip().lower() for r in csv.DictReader(open(CLAUDE))}
    cl = {k: ("yes" if v == "yes" else "no") for k, v in cl.items()}
    qw = {r["quid"]: r["same_meaning"] for r in csv.DictReader(open(OUT))}
    assert len(qw) == 600, len(qw)
    qw2 = {k: ("yes" if v == "yes" else "no") for k, v in qw.items()}   # unclear counts as changed
    valid = [k for k, q in qp.items() if q["paraphrase_valid"]]
    assert len(valid) == 439
    rows = []
    for name, keys in (("valid 439", valid), ("all 600", list(qw))):
        po, k = kappa([cl[x] for x in keys], [qw2[x] for x in keys])
        rows.append({"group": name, "measure": "agreement", "n": len(keys), "original": po, "paraphrase": k,
                     "diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
                     "note": f"original=share equal, paraphrase=kappa; qwen yes {sum(qw2[x] == 'yes' for x in keys)}, "
                             f"claude yes {sum(cl[x] == 'yes' for x in keys)}, "
                             f"unclear {sum(qw[x] == 'unclear' for x in keys)}"})
    groups = {"valid 439": valid,
              "claude same 322": [k for k in valid if cl[k] == "yes"],
              "qwen same": [k for k in valid if qw2[k] == "yes"],
              "both same": [k for k in valid if cl[k] == "yes" and qw2[k] == "yes"],
              "either changed": [k for k in valid if cl[k] != "yes" or qw2[k] != "yes"]}
    rng = np.random.default_rng(0)

    def boot(d):
        n = len(d); b = np.array([d[rng.integers(0, n, n)].mean() for _ in range(10000)])
        return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)

    for s in ("kgx0_tear_window_date", "kgx0_tear_window_date_dr"):
        t0 = np.load(D0 / "rerank" / f"{s}_{TAG}_top30_ids.npy", mmap_mode="r")[:, 0]
        tp = np.load(Dp / "rerank" / f"{s}_{TAG}_top30_ids.npy", mmap_mode="r")[:, 0]
        h0 = {k: x[4] for k, x in zip(valid, llmfree_rows([t0[pos0[k]] for k in valid], valid, q0, s0, F0,
                                                         v0["entities"], v0["timestamps"], s))}
        hp = {k: x[4] for k, x in zip(valid, llmfree_rows([tp[posp[k]] for k in valid], valid, qp, sp, Fp,
                                                         vp["entities"], vp["timestamps"], s))}
        for g, keys in groups.items():
            a = np.array([h0[k] for k in keys], float); b = np.array([hp[k] for k in keys], float)
            m, lo, hi = boot(b - a)
            rows.append({"group": g, "measure": s, "n": len(keys), "original": a.mean(), "paraphrase": b.mean(),
                         "diff": m, "ci_low": lo, "ci_high": hi, "note": ""})
    df = pd.DataFrame(rows); df.to_csv(SUMMARY, index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    {"judge": judge, "score": score}[sys.argv[1]]()
