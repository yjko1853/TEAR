"""Baseline B2 of results/prereg_review_baselines.md: a pointwise reranker built from the local Qwen2.5-7B-Instruct (4-bit).

  .venv-mlx/bin/python -I scripts/59_llm_reranker_baseline.py check     (MLX: cached vs. uncached scores on 2 questions)
  .venv-mlx/bin/python -I scripts/59_llm_reranker_baseline.py score     (MLX, resumable: Yes/No logit margins)
  .venv/bin/python -I scripts/59_llm_reranker_baseline.py evaluate      (CPU: list llmrr_none, Hit@1, coverage@15, pairs)

For each of the 1,200 questions of sample_stronger_reader.json, the top 20 facts of the unreranked list
(none_rule_v2_ground_exact_anydate) are scored one at a time with the registered prompt
  "Question: {question}\nFact: {fact}\nDoes this fact contain the answer to the question and satisfy all of its time
   constraints? Answer Yes or No."
(chat template, one user message). The score is logit("Yes") - logit("No") of the first token the model would generate.
The 20 facts are sorted by it (ties: original rank); facts 21-30 keep their places. The fact is the sentence the reader
sees (cache/multitq_orig/sentences.txt); the question is the text every reader reads (stage_query: the original wording
for multitq_orig). The token prefix shared by the 20 prompts of a question is run once and kept in a KV cache that is
trimmed back after each fact; the prompts are tokenised whole, so the tokens are those of the uncached prompt
(`check` compares both ways). Outputs: results/llm_reranker/{scores.jsonl, check.json, summary.csv, paired.csv,
by_type.csv, README.md}; cache/multitq_orig/rerank/llmrr_none_rule_v2_ground_exact_anydate_top30_ids.npy (sample rows
only; other rows keep the unreranked list and are not evaluated).
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

D = ROOT / "cache" / "multitq_orig"
OUT = ROOT / "results" / "llm_reranker"
MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
BASE = "none_rule_v2_ground_exact_anydate"
TOPN = 20
PROMPT = ("Question: {question}\nFact: {fact}\nDoes this fact contain the answer to the question and satisfy all of its time "
          "constraints? Answer Yes or No.")
COMPARE = ["none_rule_v2_ground_exact_anydate", "tear_window_rule_v2_ground_exact_anydate",
           "kgx0_tear_window_date_dr_rule_v2_ground_exact_anydate"]
NAMES = {"none_rule_v2_ground_exact_anydate": "none", "tear_window_rule_v2_ground_exact_anydate": "tear_window",
         "kgx0_tear_window_date_dr_rule_v2_ground_exact_anydate": "tear_gc_dr", "llmrr": "llmrr_none"}


def inputs():
    import numpy as np
    from tear.data.multitq import stage_query
    qs = json.load(open(D / "questions.json"))
    order = [str(x) for x in json.load(open(D / "rerank" / "question_order.json"))["question_ids"]]
    assert [str(q["quid"]) for q in qs] == order
    pos = {k: i for i, k in enumerate(order)}
    quids = [str(x) for x in json.load(open(D / "sample_stronger_reader.json"))["quids"]]
    base = np.load(D / "rerank" / f"{BASE}_top30_ids.npy", mmap_mode="r")
    sents = (D / "sentences.txt").read_text(encoding="utf-8").splitlines()
    items = []
    for k in quids:
        i = pos[k]; q = qs[i]
        ids = [int(x) for x in base[i, :TOPN]]
        items.append({"quid": k, "row": i, "question": stage_query(q).rstrip("?") + "?", "ids": ids,
                      "facts": [sents[f] for f in ids]})
    return items


class Scorer:
    def __init__(self):
        from mlx_lm import load
        self.model, self.tok = load(MODEL)
        y = self.tok.encode("Yes", add_special_tokens=False); n = self.tok.encode("No", add_special_tokens=False)
        assert len(y) == 1 and len(n) == 1, (y, n)
        self.yes, self.no = y[0], n[0]

    def ids(self, question, fact):
        text = self.tok.apply_chat_template([{"role": "user", "content": PROMPT.format(question=question, fact=fact)}],
                                            add_generation_prompt=True, tokenize=False)
        return self.tok.encode(text, add_special_tokens=False)

    def margin(self, logits):
        import mlx.core as mx
        last = logits[0, -1].astype(mx.float32)
        return float(last[self.yes] - last[self.no])

    def uncached(self, question, fact):
        import mlx.core as mx
        return self.margin(self.model(mx.array(self.ids(question, fact))[None]))

    def cached(self, question, facts):
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        toks = [self.ids(question, f) for f in facts]
        L = min(len(t) for t in toks) - 1
        for j in range(L):
            if any(t[j] != toks[0][j] for t in toks):
                L = j; break
        cache = make_prompt_cache(self.model)
        mx.eval(self.model(mx.array(toks[0][:L])[None], cache=cache))
        out = []
        for t in toks:
            out.append(self.margin(self.model(mx.array(t[L:])[None], cache=cache)))
            trim_prompt_cache(cache, len(t) - L)
        return out, L


def check():
    items = inputs()[:2]
    sc = Scorer(); rows = []
    for it in items:
        c, L = sc.cached(it["question"], it["facts"])
        u = [sc.uncached(it["question"], f) for f in it["facts"]]
        rows.append({"quid": it["quid"], "prefix_tokens": L, "max_abs_diff": max(abs(a - b) for a, b in zip(c, u)),
                     "same_order": sorted(range(TOPN), key=lambda j: (-c[j], j)) == sorted(range(TOPN), key=lambda j: (-u[j], j))})
        print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(OUT / "check.json", "w"), indent=1)


def score():
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "scores.jsonl"
    done = set()
    if f.exists():
        done = {json.loads(l)["quid"] for l in f.read_text().splitlines() if l.strip()}
    items = [it for it in inputs() if it["quid"] not in done]
    print(f"{len(done)} done, {len(items)} to score", flush=True)
    if not items:
        return
    sc = Scorer(); t0 = time.time()
    with open(f, "a") as fh:
        for n, it in enumerate(items, 1):
            s, L = sc.cached(it["question"], it["facts"])
            fh.write(json.dumps({"quid": it["quid"], "ids": it["ids"], "scores": s, "prefix_tokens": L}) + "\n"); fh.flush()
            if n % 50 == 0:
                print(f"{n}/{len(items)}  {(time.time() - t0) / n:.2f}s per question", flush=True)


def evaluate():
    import numpy as np
    import pandas as pd
    from scipy.stats import binomtest
    from tear.data.multitq import stage_query
    from tear.evaluation.hits import read_answer_from_fact
    from tear.text import exact_match, normalize
    qs = json.load(open(D / "questions.json")); order = [str(x) for x in json.load(open(D / "rerank" / "question_order.json"))["question_ids"]]
    qby = {str(q["quid"]): q for q in qs}; pos = {k: i for i, k in enumerate(order)}
    slots = json.load(open(D / "slots_rule_v2.json"))
    F = np.load(D / "facts.npz"); voc = json.load(open(D / "vocab.json")); E, R, T = voc["entities"], voc["relations"], voc["timestamps"]
    En = [normalize(x) for x in E]; Rn = [normalize(x) for x in R]; Tn = [normalize(x) for x in T]
    rec = {}
    for l in (OUT / "scores.jsonl").read_text().splitlines():
        r = json.loads(l); rec[r["quid"]] = r
    quids = [str(x) for x in json.load(open(D / "sample_stronger_reader.json"))["quids"]]
    assert set(quids) == set(rec), f"{len(set(quids) - set(rec))} questions not scored"
    base = np.load(D / "rerank" / f"{BASE}_top30_ids.npy")
    new = base.copy()
    for k in quids:
        i = pos[k]; r = rec[k]
        assert r["ids"] == [int(x) for x in base[i, :TOPN]]
        perm = sorted(range(TOPN), key=lambda j: (-r["scores"][j], j))
        new[i, :TOPN] = [r["ids"][j] for j in perm]
    np.save(D / "rerank" / "llmrr_none_rule_v2_ground_exact_anydate_top30_ids.npy", new)
    lists = {s: np.load(D / "rerank" / f"{s}_top30_ids.npy", mmap_mode="r") for s in COMPARE}
    lists["llmrr"] = new

    def contains(fid, golds):
        els = (En[F["s_id"][fid]], Rn[F["r_id"][fid]], En[F["o_id"][fid]], Tn[F["t_id"][fid]])
        return any(g and g in e for g in golds for e in els)

    hit, cov = {}, {}
    for s, L in lists.items():
        h, c = [], []
        for k in quids:
            i = pos[k]; q = qby[k]; ids = [int(x) for x in L[i, :15]]
            h.append(exact_match(read_answer_from_fact(slots[k]["answer_slot"], ids[0], F, E, T, stage_query(q)), q["answers"]))
            golds = [normalize(a) for a in q["answers"]]; c.append(any(contains(x, golds) for x in ids))
        hit[s], cov[s] = np.array(h, bool), np.array(c, bool)
    qtype = np.array([qby[k]["qtype"] for k in quids]); qlabel = np.array([qby[k]["qlabel"] for k in quids])
    allt = pd.Series([q["qtype"] for q in qs]).value_counts(normalize=True)
    rw = lambda v: float(sum(allt[t] * v[qtype == t].mean() for t in allt.index))
    summ = [{"setting": NAMES[s], "n": len(quids), "hit1": hit[s].mean(), "hit1_reweighted": rw(hit[s]),
             "coverage15": cov[s].mean(), "coverage15_reweighted": rw(cov[s]),
             "hit1_Multiple": hit[s][qlabel == "Multiple"].mean(), "hit1_Single": hit[s][qlabel == "Single"].mean()}
            for s in lists]
    pd.DataFrame(summ).to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame([{"setting": NAMES[s], "qtype": t, "n": int((qtype == t).sum()), "hit1": hit[s][qtype == t].mean(),
                   "coverage15": cov[s][qtype == t].mean()} for s in lists for t in sorted(set(qtype))]).to_csv(OUT / "by_type.csv", index=False)
    rng = np.random.default_rng(0); pr = []
    for a in COMPARE:
        for metric, V in (("hit1", hit), ("coverage15", cov)):
            x, y = V[a].astype(float), V["llmrr"].astype(float); d = y - x; n = len(d)
            boot = np.array([d[rng.integers(0, n, n)].mean() for _ in range(10000)])
            g, l = int((d > 0).sum()), int((d < 0).sum())
            pr.append({"metric": metric, "baseline": NAMES[a], "setting": "llmrr_none", "n": n, "base": x.mean(), "var": y.mean(),
                       "diff": d.mean(), "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
                       "gains": g, "losses": l, "mcnemar_p": binomtest(g, g + l, 0.5).pvalue if g + l else 1.0})
    pd.DataFrame(pr).to_csv(OUT / "paired.csv", index=False)
    print(pd.DataFrame(summ).round(4).to_string(index=False)); print(pd.DataFrame(pr).round(4).to_string(index=False))


if __name__ == "__main__":
    {"check": check, "score": score, "evaluate": evaluate}[sys.argv[1]]()
