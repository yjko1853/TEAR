"""Exploration on dev questions: how the final list (TEAR+GC, kgx0 on tear_window_date) is shown to the 7B reader
(results/prereg_promote_gc_reader.md, part B). MultiTQ dev questions only (cache/multitq_orig/questions_devx.json); no
test question is read. Exploratory: nothing here is a registered test and no test run follows from it.

Variants (same reader, k = 15, 48 new tokens, greedy; prompt v3 is the frozen prompt of the paper):
  v3     prompt v3, the first 15 facts of the list (the setting of the paper, on dev questions)
  v3a    v3 + one line after the question that gives the date of the grounded anchor:
         'Note: in this question "after <phrase>" means after <date>.' (before / after anchors), or
         'Note: in this question "the same <unit> as <phrase>" means <period>.' (same day / month / year anchors).
         Only for questions with a resolved anchor; otherwise the prompt is v3's.
  v3o    v3 + one instruction line: the facts are ranked, best first; prefer the earlier fact when several fit.
  v3ao   both lines.
  head   v3, but a question with a lookup head is shown only the head facts (at most 15); otherwise the prompt is v3's.
  heada  head + the anchor line.
A prompt that is identical to one already answered is not read again (greedy decoding).

  .venv/bin/python -I scripts/52_dev_prompt_explore.py prepare      (CPU: sample, lists, heads, prompts)
  .venv-mlx/bin/python -I scripts/52_dev_prompt_explore.py read     (MLX: resumable)
  .venv/bin/python -I scripts/52_dev_prompt_explore.py score
Outputs: results/promote_gc_reader/dev_prompt/{sample.json,prompts.json,pred.jsonl,per_question.csv,summary.csv,paired.csv}
"""
import hashlib
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

D = ROOT / "cache" / "multitq_orig"
OUT = ROOT / "results" / "promote_gc_reader" / "dev_prompt"
TAG = "rule_v2_ground_exact_anydate"
N_PER, SEED, K, MAX_TOKENS = 60, 16, 15, 48
VARIANTS = ["v3", "v3a", "v3o", "v3ao", "head", "heada"]
ORDER_LINE = ("- The facts are ranked by how well they fit the question, best first: when several facts fit, prefer the "
              "earlier one.\n")
RETURN_ANCHOR = "- Return only a Python list of answers"
UNIT_CUT = {"day": 10, "month": 7, "year": 4}


def anchor_line(a):
    if not a or a.get("status") != "resolved" or not a.get("date") or not a.get("phrase"):
        return None
    if a["type"] in ("after", "before"):
        return f'Note: in this question "{a["type"]} {a["phrase"]}" means {a["type"]} {a["date"]}.'
    if a["type"] in UNIT_CUT:
        return f'Note: in this question "the same {a["type"]} as {a["phrase"]}" means {a["date"][:UNIT_CUT[a["type"]]]}.'
    return None


def make_prompt(facts, question, note, order):
    from tear.reader.prompt import build_prompt
    text = build_prompt(facts, question, "v3")
    q_line = f"Question: {question.rstrip('?')}?\n"
    assert text.count(q_line) == 1 and text.count(RETURN_ANCHOR) == 1
    if note:
        text = text.replace(q_line, q_line + note + "\n", 1)
    if order:
        text = text.replace(RETURN_ANCHOR, ORDER_LINE + RETURN_ANCHOR, 1)
    return text


def prepare():
    import numpy as np
    import tear.rerank.kgx as kgx
    from tear.data.multitq import stage_query
    from tear.evaluation.hits import exact_match, read_answer_from_fact
    OUT.mkdir(parents=True, exist_ok=True)
    qs = json.load(open(D / "questions_devx.json")); slots = json.load(open(D / "slots_rule_v2_devx.json"))
    anchors = json.load(open(D / "anchors_devx.json"))
    by = {}
    for i, q in enumerate(qs):
        by.setdefault(q["qtype"], []).append(i)
    rnd = random.Random(SEED); pick = []
    for qt in sorted(by):
        pick += sorted(rnd.sample(by[qt], N_PER))
    voc = json.load(open(D / "vocab.json")); ents, rels, tss = voc["entities"], voc["relations"], voc["timestamps"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    F = np.load(D / "facts.npz"); idx = kgx.KGIndexX(F["s_id"], F["r_id"], F["o_id"], F["t_days"], len(ents), len(rels))
    femb = np.load(D / "fact_emb.npy", mmap_mode="r"); qemb = np.load(D / "q_emb_devx.npy")
    order = [str(x) for x in json.load(open(D / "rerank_devx" / "question_order.json"))["question_ids"]]
    assert [str(q["quid"]) for q in qs] == order
    base = np.load(D / "rerank_devx" / f"tear_window_date_{TAG}_top30_ids.npy")
    sents = (D / "sentences.txt").read_text().splitlines()
    captured = []
    original = kgx.apply_lookup

    def recording(base_ids, head_ids, k=30):          # the head that kgx_list puts on top, recorded; the list is unchanged
        captured.append([int(x) for x in head_ids]); return original(base_ids, head_ids, k=k)

    kgx.apply_lookup = recording
    recs = []
    for i in pick:
        q = qs[i]; key = str(q["quid"]); text = stage_query(q); captured.clear()
        lst = kgx.kgx_list(base[i], i, text, slots.get(key), anchors.get(key), idx, femb, qemb, e2i, r2i, F, ties=False)
        head = captured[-1][:K] if captured else []
        assert [int(x) for x in lst[:len(head)]] == head
        note = anchor_line(anchors.get(key))
        full = [sents[int(f)] for f in lst[:K]]; hf = [sents[int(f)] for f in head] if head else full
        slot = slots.get(key, {}).get("answer_slot", "subject")
        first = read_answer_from_fact(slot, int(lst[0]), F, ents, tss, text)
        prompts = {"v3": make_prompt(full, text, None, False), "v3a": make_prompt(full, text, note, False),
                   "v3o": make_prompt(full, text, None, True), "v3ao": make_prompt(full, text, note, True),
                   "head": make_prompt(hf, text, None, False), "heada": make_prompt(hf, text, note, False)}
        recs.append({"quid": key, "question": q["question"], "answers": q["answers"], "qtype": q["qtype"], "qlabel": q["qlabel"],
                     "answer_type": q["answer_type"], "head_len": len(head), "has_anchor_line": note is not None,
                     "first_fact_answer": first, "first_fact_hit": bool(exact_match(first, q["answers"])), "prompts": prompts})
    kgx.apply_lookup = original
    json.dump({"seed": SEED, "n_per_qtype": N_PER, "source": "questions_devx.json", "quids": [r["quid"] for r in recs]},
              open(OUT / "sample.json", "w"))
    json.dump(recs, open(OUT / "prompts.json", "w"), ensure_ascii=False)
    uniq = {v: len({r["prompts"][v] for r in recs} - {r["prompts"]["v3"] for r in recs}) for v in VARIANTS}
    print(len(recs), "dev questions;", "with a lookup head", sum(r["head_len"] > 0 for r in recs), "; with an anchor line",
          sum(r["has_anchor_line"] for r in recs))
    print("prompts that differ from v3's, by variant:", uniq, "; distinct prompts in all:",
          len({r["prompts"][v] for r in recs for v in VARIANTS}))
    r = next(x for x in recs if x["has_anchor_line"] and x["head_len"] > 0)
    print("\n--- example (v3ao) ---\n" + r["prompts"]["v3ao"] + "\n--- example (heada) ---\n" + r["prompts"]["heada"])


def read():
    from tear.reader.mlx_reader import DEFAULT_MODEL, MLXReader
    recs = json.load(open(OUT / "prompts.json")); path = OUT / "pred.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                x = json.loads(line); done[x["prompt_sha"]] = x["prediction"]
    sha = lambda p: hashlib.sha256(p.encode()).hexdigest()
    todo = []
    for v in VARIANTS:                                 # variant by variant, so that an interrupted run has whole variants
        for r in recs:
            h = sha(r["prompts"][v])
            if h not in done and h not in {t[0] for t in todo}:
                todo.append((h, r["prompts"][v], v, r["quid"]))
    print(f"{len(done)} prompts answered, {len(todo)} to read", flush=True)
    if not todo:
        return
    reader = MLXReader(DEFAULT_MODEL, MAX_TOKENS); t0 = time.time()
    with path.open("a") as fo:
        for n, (h, p, v, key) in enumerate(todo, 1):
            fo.write(json.dumps({"prompt_sha": h, "first_variant": v, "quid": key, "prediction": reader.answer(p)},
                                ensure_ascii=False) + "\n"); fo.flush()
            if n % 100 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"{n}/{len(todo)} done, {el / n:.2f} s/prompt, ETA {(len(todo) - n) * el / n / 3600:.2f} h", flush=True)
    print(f"finished {len(todo)} prompts in {time.time() - t0:.0f}s", flush=True)


def score():
    import numpy as np
    import pandas as pd
    spec = importlib.util.spec_from_file_location("kg_reader_report", ROOT / "scripts" / "46_kg_reader_report.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    recs = json.load(open(OUT / "prompts.json"))
    done = {json.loads(l)["prompt_sha"]: json.loads(l)["prediction"] for l in (OUT / "pred.jsonl").read_text().splitlines() if l.strip()}
    sha = lambda p: hashlib.sha256(p.encode()).hexdigest()
    ready = [v for v in VARIANTS if all(sha(r["prompts"][v]) in done for r in recs)]
    print("complete variants:", ready, "| incomplete:", [v for v in VARIANTS if v not in ready])
    rows = []
    for r in recs:
        base = {k: r[k] for k in ("quid", "qtype", "qlabel", "answer_type", "head_len", "has_anchor_line", "first_fact_hit")}
        for v in ready:
            pred = done[sha(r["prompts"][v])]; st, li = m.score(pred, r)
            rows.append({**base, "variant": v, "strict": st, "list": li, "prediction": pred,
                         "same_prompt_as_v3": r["prompts"][v] == r["prompts"]["v3"]})
    df = pd.DataFrame(rows); df.to_csv(OUT / "per_question.csv", index=False)
    wide = {v: df[df.variant == v].set_index("quid") for v in ready}
    keys = [r["quid"] for r in recs]; meta = wide["v3"].loc[keys]
    groups = [("all", "all", np.ones(len(keys), bool))]
    groups += [("qtype", t, (meta.qtype == t).values) for t in sorted(set(meta.qtype))]
    groups += [("qlabel", t, (meta.qlabel == t).values) for t in sorted(set(meta.qlabel))]
    groups += [("answer_type", t, (meta.answer_type == t).values) for t in sorted(set(meta.answer_type))]
    groups += [("lookup head", "with a head", (meta.head_len > 0).values), ("lookup head", "no head", (meta.head_len == 0).values),
               ("anchor line", "with the line", meta.has_anchor_line.values.astype(bool)),
               ("anchor line", "without", ~meta.has_anchor_line.values.astype(bool))]
    S, P = [], []
    ff = meta.first_fact_hit.values.astype(bool)
    for gt, gv, g in groups:
        if not g.any():
            continue
        S.append({"variant": "first fact (no LLM)", "group_type": gt, "group": gv, "n": int(g.sum()), "strict": ff[g].mean(), "list": np.nan})
        for v in ready:
            w = wide[v].loc[keys]
            lo, hi = m.boot(w.strict.values[g].astype(float))[1:]
            S.append({"variant": v, "group_type": gt, "group": gv, "n": int(g.sum()), "strict": w.strict.values[g].mean(),
                      "strict_ci_low": lo, "strict_ci_high": hi, "list": w["list"].values[g].mean(),
                      "prompts_changed": int((~w.same_prompt_as_v3.values[g]).sum())})
            for c in ("strict", "list"):
                for b in ["v3"] + (["first fact (no LLM)"] if c == "strict" else []):
                    if b == v:
                        continue
                    x = ff if b != "v3" else wide["v3"].loc[keys][c].values.astype(bool)
                    d, lo, hi, p, up, down = m.mcnemar(x[g], w[c].values.astype(bool)[g])
                    P.append({"measure": c, "baseline": b, "variant": v, "group_type": gt, "group": gv, "n": int(g.sum()),
                              "base": x[g].mean(), "with_variant": w[c].values[g].mean(), "diff": d, "ci_low": lo, "ci_high": hi,
                              "mcnemar_p": p, "gains": up, "losses": down})
    SM = pd.DataFrame(S); SM.to_csv(OUT / "summary.csv", index=False)
    PA = pd.DataFrame(P); PA.to_csv(OUT / "paired.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 400)
    print(SM.pivot_table(index=["group_type", "group", "n"], columns="variant", values="strict", sort=False).round(3).to_string())
    print(SM.pivot_table(index=["group_type", "group", "n"], columns="variant", values="list", sort=False).round(3).to_string())
    x = PA[(PA.baseline == "v3") & PA.group_type.isin(["all", "qtype", "qlabel"])]
    print(x[["measure", "variant", "group", "n", "base", "with_variant", "diff", "ci_low", "ci_high", "mcnemar_p", "gains", "losses"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    {"prepare": prepare, "read": read, "score": score}[sys.argv[1]]()
