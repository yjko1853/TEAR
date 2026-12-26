"""Listwise LLM reranker baseline (11th mock review, MAJOR 3; registration results/prereg_review11_listwise.md, written
before this script). RankGPT-style: the local Qwen2.5-7B-Instruct (4-bit, the paper's 7B reader) sees the question and the
top 20 facts of a base list, numbered [1]..[20], and outputs their order; facts 21-30 keep their places.

  .venv-mlx/bin/python -I scripts/74_llm_listwise_baseline.py devcheck          (MLX: 12 dev questions, speed and output length)
  .venv-mlx/bin/python -I scripts/74_llm_listwise_baseline.py score <setting>   (MLX, resumable; setting none or hwdate)
  .venv/bin/python -I scripts/74_llm_listwise_baseline.py evaluate              (CPU: lists, Hit@1, coverage@15, pairs)

Questions: the 1,200 of cache/multitq_orig/sample_stronger_reader.json (as B2, scripts/59_llm_reranker_baseline.py);
question text = stage_query(q) with a final question mark; fact text = line of sentences.txt. Greedy decoding, at most
MAX_TOKENS new tokens. Parse: every [n] in order, 1 <= n <= 20, repeats dropped, missing ids appended in original order;
no valid id -> base order (unparseable). Outputs: results/llm_listwise/{dev_check.json, outputs_<setting>.jsonl,
summary.csv, by_type.csv, paired.csv}; cache/multitq_orig/rerank/llmlw_<setting>_rule_v2_ground_exact_anydate_top30_ids.npy
(rows outside the sample keep the base list and are not evaluated). New files only.
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

D = ROOT / "cache" / "multitq_orig"
OUT = ROOT / "results" / "llm_listwise"
MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
TAG = "rule_v2_ground_exact_anydate"
TOPN = 20
MAX_TOKENS = 160
BASES = {"none": f"none_{TAG}", "hwdate": f"hardwindow_date_{TAG}"}
HEAD = ("I will give you a question and 20 facts from a temporal knowledge graph, each with an identifier from [1] to [20].\n"
        "Rank the facts by how likely each one is to contain the answer to the question and to satisfy all of its time\n"
        "constraints.\n\nQuestion: {question}\n\n")
TAIL = "\n\nList the identifiers of all 20 facts from most to least likely, in the format [3] > [1] > [2], and nothing else."
COMPARE = [f"none_{TAG}", f"llmrr_none_{TAG}", f"tear_window_date_{TAG}", f"kgxc_tear_window_date_dr_{TAG}"]
NAMES = {f"none_{TAG}": "none", f"llmrr_none_{TAG}": "llmrr_none", f"tear_window_date_{TAG}": "tear_window_date",
         f"kgxc_tear_window_date_dr_{TAG}": "tear_gc_dr_final", f"hardwindow_date_{TAG}": "hardwindow_date"}


def prompt(question, facts):
    return HEAD.format(question=question) + "\n".join(f"[{j + 1}] {f}" for j, f in enumerate(facts)) + TAIL


def parse(text, n=TOPN):
    seen = []
    for m in re.finditer(r"\[(\d+)\]", text):
        v = int(m.group(1))
        if 1 <= v <= n and v - 1 not in seen:
            seen.append(v - 1)
    status = "ok" if len(seen) == n else ("unparseable" if not seen else "partial")
    perm = seen + [j for j in range(n) if j not in seen]
    return perm, status, len(seen)


class Ranker:
    def __init__(self):
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler
        self.model, self.tok = load(MODEL)
        self.gen, self.sampler = generate, make_sampler(temp=0.0)

    def __call__(self, text):
        chat = self.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
        n_in = len(self.tok.encode(chat, add_special_tokens=False))
        out = self.gen(self.model, self.tok, prompt=chat, max_tokens=MAX_TOKENS, sampler=self.sampler, verbose=False)
        return out, n_in, len(self.tok.encode(out, add_special_tokens=False))


def test_items(base_name):
    import numpy as np
    from tear.data.multitq import stage_query
    qs = json.load(open(D / "questions.json"))
    order = [str(x) for x in json.load(open(D / "rerank" / "question_order.json"))["question_ids"]]
    assert [str(q["quid"]) for q in qs] == order
    pos = {k: i for i, k in enumerate(order)}
    quids = [str(x) for x in json.load(open(D / "sample_stronger_reader.json"))["quids"]]
    base = np.load(D / "rerank" / f"{base_name}_top30_ids.npy", mmap_mode="r")
    sents = (D / "sentences.txt").read_text(encoding="utf-8").splitlines()
    items = []
    for k in quids:
        i = pos[k]; ids = [int(x) for x in base[i, :TOPN]]
        items.append({"quid": k, "row": i, "question": stage_query(qs[i]).rstrip("?") + "?", "ids": ids,
                      "facts": [sents[f] for f in ids]})
    return items


def devcheck():
    import numpy as np
    from tear.data.multitq import stage_query
    qs = json.load(open(D / "questions_devy.json"))
    top = np.load(D / "top1000_devy_ids.npy", mmap_mode="r")
    sents = (D / "sentences.txt").read_text(encoding="utf-8").splitlines()
    pick, cnt = [], {}
    for i, q in enumerate(qs):
        if cnt.get(q["qtype"], 0) < 2:
            cnt[q["qtype"]] = cnt.get(q["qtype"], 0) + 1; pick.append(i)
    rk = Ranker(); rows = []
    for i in pick:
        q = qs[i]; ids = [int(x) for x in top[i, :TOPN]]
        t0 = time.time()
        out, n_in, n_out = rk(prompt(stage_query(q).rstrip("?") + "?", [sents[f] for f in ids]))
        perm, status, n_ids = parse(out)
        rows.append({"quid": str(q["quid"]), "qtype": q["qtype"], "seconds": round(time.time() - t0, 2), "in_tokens": n_in,
                     "out_tokens": n_out, "distinct_ids": n_ids, "status": status, "hit_limit": n_out >= MAX_TOKENS,
                     "output": out})
        print({k: v for k, v in rows[-1].items() if k != "output"}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    sec = sum(r["seconds"] for r in rows[1:]) / max(1, len(rows) - 1)   # the first call includes compilation
    summary = {"n": len(rows), "seconds_per_question_excl_first": round(sec, 2),
               "projected_hours_one_setting": round(sec * 1200 / 3600, 2),
               "truncated": sum(r["hit_limit"] and r["distinct_ids"] < TOPN for r in rows), "rows": rows}
    json.dump(summary, open(OUT / "dev_check.json", "w"), indent=1, ensure_ascii=False)
    print({k: v for k, v in summary.items() if k != "rows"})


def score(setting):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"outputs_{setting}.jsonl"
    done = set()
    if f.exists():
        done = {json.loads(l)["quid"] for l in f.read_text().splitlines() if l.strip()}
    items = [it for it in test_items(BASES[setting]) if it["quid"] not in done]
    print(f"{setting}: {len(done)} done, {len(items)} to rank", flush=True)
    if not items:
        return
    rk = Ranker(); t0 = time.time()
    with open(f, "a") as fh:
        for n, it in enumerate(items, 1):
            s0 = time.time()
            out, n_in, n_out = rk(prompt(it["question"], it["facts"]))
            perm, status, n_ids = parse(out)
            fh.write(json.dumps({"quid": it["quid"], "ids": it["ids"], "output": out, "perm": perm, "status": status,
                                 "distinct_ids": n_ids, "in_tokens": n_in, "out_tokens": n_out,
                                 "seconds": round(time.time() - s0, 3)}, ensure_ascii=False) + "\n"); fh.flush()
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
    F = dict(np.load(D / "facts.npz")); voc = json.load(open(D / "vocab.json")); E, R, T = voc["entities"], voc["relations"], voc["timestamps"]
    En = [normalize(x) for x in E]; Rn = [normalize(x) for x in R]; Tn = [normalize(x) for x in T]
    quids = [str(x) for x in json.load(open(D / "sample_stronger_reader.json"))["quids"]]
    lists, cost = {}, []
    for setting, base_name in BASES.items():
        f = OUT / f"outputs_{setting}.jsonl"
        if not f.exists():
            continue
        rec = {json.loads(l)["quid"]: json.loads(l) for l in f.read_text().splitlines() if l.strip()}
        assert set(quids) == set(rec), f"{setting}: {len(set(quids) - set(rec))} questions not ranked"
        base = np.load(D / "rerank" / f"{base_name}_top30_ids.npy")
        new = base.copy()
        for k in quids:
            i = pos[k]; r = rec[k]
            assert r["ids"] == [int(x) for x in base[i, :TOPN]]
            perm, status, _ = parse(r["output"])
            assert perm == r["perm"] and status == r["status"]
            new[i, :TOPN] = [r["ids"][j] for j in perm]
        p = D / "rerank" / f"llmlw_{setting}_{TAG}_top30_ids.npy"
        if p.exists():
            assert np.array_equal(np.load(p), new), f"{p} exists and differs"
        else:
            np.save(p, new)
        lists[f"llmlw_{setting}"] = new
        st = pd.Series([rec[k]["status"] for k in quids]).value_counts()
        cost.append({"setting": f"llmlw_{setting}", "n": len(quids), "ok": int(st.get("ok", 0)), "partial": int(st.get("partial", 0)),
                     "unparseable": int(st.get("unparseable", 0)),
                     "seconds_per_question": float(np.mean([rec[k]["seconds"] for k in quids])),
                     "in_tokens_mean": float(np.mean([rec[k]["in_tokens"] for k in quids])),
                     "out_tokens_mean": float(np.mean([rec[k]["out_tokens"] for k in quids])),
                     "hit_limit": int(sum(rec[k]["out_tokens"] >= MAX_TOKENS for k in quids))})
        NAMES[f"llmlw_{setting}"] = f"llmlw_{setting}"
    new_names = list(lists)
    for s in COMPARE + ([f"hardwindow_date_{TAG}"] if "llmlw_hwdate" in lists else []):
        lists[s] = np.load(D / "rerank" / f"{s}_top30_ids.npy", mmap_mode="r")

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
    pd.DataFrame(cost).to_csv(OUT / "cost.csv", index=False)
    pr = []
    for v in new_names:
        bases = COMPARE + ([f"hardwindow_date_{TAG}"] if v == "llmlw_hwdate" else [])
        for a in bases:
            for metric, V in (("hit1", hit), ("coverage15", cov)):
                rng = np.random.default_rng(0)
                x, y = V[a].astype(float), V[v].astype(float); d = y - x; n = len(d)
                boot = np.array([d[rng.integers(0, n, n)].mean() for _ in range(10000)])
                g, l = int((d > 0).sum()), int((d < 0).sum())
                pr.append({"metric": metric, "baseline": NAMES[a], "setting": v, "n": n, "base": x.mean(), "var": y.mean(),
                           "diff": d.mean(), "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
                           "gains": g, "losses": l, "mcnemar_p": binomtest(g, g + l, 0.5).pvalue if g + l else 1.0})
    pd.DataFrame(pr).to_csv(OUT / "paired.csv", index=False)
    print(pd.DataFrame(summ).round(4).to_string(index=False)); print(pd.DataFrame(cost).round(2).to_string(index=False))
    print(pd.DataFrame(pr).round(4).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "score":
        score(sys.argv[2])
    else:
        {"devcheck": devcheck, "evaluate": evaluate}[cmd]()
