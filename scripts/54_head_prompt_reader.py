"""Experiment 6 (results/prereg_head_prompt_reader.md): the reader shown the lookup head with the anchor date (prompt
`heada`, chosen on dev in experiment 5 part B, scripts/52_dev_prompt_explore.py) on the MultiTQ test samples.

  .venv/bin/python -I scripts/54_head_prompt_reader.py prepare          (CPU: lists rebuilt and checked, prompts, plan)
  .venv-mlx/bin/python -I scripts/54_head_prompt_reader.py read 7b      (MLX, resumable; then "read 14b")
  .venv/bin/python -I scripts/54_head_prompt_reader.py score            (CPU: CSVs and the registered verdicts)

prepare rebuilds the final lookup lists `kgx0_tear_window_date` and `kgx0_tear_window_promote_date` for the sampled
questions with the code that made them (tear.rerank.kgx.kgx_list(ties=False) on the saved base lists), stops if a
rebuilt list differs from the saved array, records the lookup head, and writes the v3 and heada prompts with the
functions of scripts/52 (make_prompt, anchor_line). A heada prompt identical to a prompt the same model has already
answered with the same token budget is copied, not read (greedy decoding).
Outputs: results/head_prompt_reader/{prompts.json, plan.csv, pred/*.jsonl, per_question.csv, summary.csv, paired.csv,
decisions.txt}. No test value is computed by prepare or read.
"""
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

D = ROOT / "cache" / "multitq_orig"
OUT = ROOT / "results" / "head_prompt_reader"
TAG = "rule_v2_ground_exact_anydate"
K = 15
SETTINGS = {"kgx0_tear_window_date": "tear_window_date", "kgx0_tear_window_promote_date": "tear_window_promote_date"}
PRIMARY, SECOND = "kgx0_tear_window_date", "kgx0_tear_window_promote_date"
READERS = {"7b": ("mlx-community/Qwen2.5-7B-Instruct-4bit", 48, "sample_6000.json", "7B"),
           "14b": ("mlx-community/Qwen2.5-14B-Instruct-4bit", 256, "sample_stronger_reader.json", "14B")}
V3_PRED = {"kgx0_tear_window_date": ROOT / "results" / "kg_reader" / "pred",
           "kgx0_tear_window_promote_date": ROOT / "results" / "promote_gc_reader" / "pred"}
sha = lambda p: hashlib.sha256(p.encode()).hexdigest()


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def v3_file(setting, model):
    return V3_PRED[setting] / f"{setting}_{TAG}__{Path(model).name}__k{K}__p-v3.jsonl"


def out_file(setting, model):
    return OUT / "pred" / f"{setting}_{TAG}__{Path(model).name}__k{K}__p-heada.jsonl"


def prepare():
    import numpy as np
    import tear.rerank.kgx as kgx
    from tear.data.multitq import stage_query
    from tear.reader.prompt import build_prompt
    dev = load_module("dev_prompt", "52_dev_prompt_explore.py")
    OUT.mkdir(parents=True, exist_ok=True)
    qs = json.load(open(D / "questions.json")); slots = json.load(open(D / "slots_rule_v2.json"))
    anchors = json.load(open(D / "anchors.json"))
    order = [str(x) for x in json.load(open(D / "rerank" / "question_order.json"))["question_ids"]]
    assert [str(q["quid"]) for q in qs] == order, "question order differs from the rerank arrays"
    pos = {k: i for i, k in enumerate(order)}
    voc = json.load(open(D / "vocab.json")); ents = voc["entities"]; rels = voc.get("relations") or voc["predicates"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    F = np.load(D / "facts.npz"); idx = kgx.KGIndexX(F["s_id"], F["r_id"], F["o_id"], F["t_days"], len(ents), len(rels))
    femb = np.load(D / "fact_emb.npy", mmap_mode="r"); qemb = np.load(D / "q_emb.npy", mmap_mode="r")
    sents = (D / "sentences.txt").read_text().splitlines()
    base = {s: np.load(D / "rerank" / f"{b}_{TAG}_top30_ids.npy") for s, b in SETTINGS.items()}
    saved = {s: np.load(D / "rerank" / f"{s}_{TAG}_top30_ids.npy", mmap_mode="r") for s in SETTINGS}
    quids = [str(x) for x in json.load(open(D / "sample_6000.json"))["quids"]]
    captured = []
    original = kgx.apply_lookup

    def recording(base_ids, head_ids, k=30):          # the head that kgx_list puts on top, recorded; the list is unchanged
        captured.append([int(x) for x in head_ids]); return original(base_ids, head_ids, k=k)

    kgx.apply_lookup = recording
    recs = []; t0 = time.time()
    for n, key in enumerate(quids, 1):
        i = pos[key]; q = qs[i]; text = stage_query(q)
        note = dev.anchor_line(anchors.get(key))
        rec = {"quid": key, "qtype": q["qtype"], "qlabel": q["qlabel"], "answer_type": q["answer_type"],
               "has_anchor_line": note is not None, "head_len": {}, "prompts": {}}
        for s in SETTINGS:
            captured.clear()
            lst = kgx.kgx_list(base[s][i], i, text, slots.get(key), anchors.get(key), idx, femb, qemb, e2i, r2i, F,
                               ties=False)
            assert np.array_equal(np.asarray(lst, np.int64), np.asarray(saved[s][i], np.int64)), f"{s} {key} not reproduced"
            head = captured[-1][:K] if captured else []
            assert [int(x) for x in lst[:len(head)]] == head
            full = [sents[int(f)] for f in lst[:K]]; hf = [sents[int(f)] for f in head] if head else full
            v3 = dev.make_prompt(full, text, None, False)
            assert v3 == build_prompt(full, text, "v3")       # the prompt of scripts/07 for this list
            rec["head_len"][s] = len(head)
            rec["prompts"][s] = {"v3": v3, "heada": dev.make_prompt(hf, text, note, False)}
        recs.append(rec)
        if n % 1000 == 0:
            print(f"{n}/{len(quids)} questions, {time.time() - t0:.0f}s", flush=True)
    kgx.apply_lookup = original
    json.dump(recs, open(OUT / "prompts.json", "w"), ensure_ascii=False)
    print("check: the rebuilt kgx0_tear_window_date and kgx0_tear_window_promote_date lists equal the saved arrays for all",
          len(recs), "sampled questions", flush=True)
    plan()


def known_answers(rd):
    """{prompt sha: (prediction, source)} of the prompts this model has already answered (v3 runs, and this run)."""
    model, _, sample, _ = READERS[rd]
    recs = {r["quid"]: r for r in json.load(open(OUT / "prompts.json"))}
    keys = [str(x) for x in json.load(open(D / sample))["quids"]]
    known = {}
    for s in SETTINGS:
        f = v3_file(s, model)
        if not f.exists():
            continue
        pred = {json.loads(l)["quid"]: json.loads(l)["prediction"] for l in open(f) if l.strip()}
        for k in keys:
            if k in pred:
                known.setdefault(sha(recs[k]["prompts"][s]["v3"]), (pred[k], f"v3 {s}"))
    for s in SETTINGS:
        f = out_file(s, model)
        if f.exists():
            for l in open(f):
                if l.strip():
                    x = json.loads(l); known.setdefault(x["prompt_sha"], (x["prediction"], x["copied_from"] or f"heada {s}"))
    return known


def plan():
    import pandas as pd
    recs = json.load(open(OUT / "prompts.json")); by = {r["quid"]: r for r in recs}
    rows = []
    for rd, (model, _, sample, _) in READERS.items():
        keys = [str(x) for x in json.load(open(D / sample))["quids"]]
        known = {}
        for s in SETTINGS:
            f = v3_file(s, model)
            pred = {json.loads(l)["quid"] for l in open(f) if l.strip()} if f.exists() else set()
            assert pred >= set(keys), f"{f.name}: v3 predictions missing"
            for k in keys:
                known.setdefault(sha(by[k]["prompts"][s]["v3"]), "v3 " + s)
        for s in SETTINGS:
            for k in keys:
                r = by[k]; h = sha(r["prompts"][s]["heada"]); src = known.get(h)
                rows.append({"reader": rd, "setting": s, "quid": k, "qtype": r["qtype"], "has_head": r["head_len"][s] > 0,
                             "has_anchor_line": r["has_anchor_line"], "copy_from": src or "",
                             "read": src is None})
                if src is None:
                    known[h] = "heada " + s
    P = pd.DataFrame(rows); P.to_csv(OUT / "plan.csv", index=False)
    print(P.groupby(["reader", "setting"]).agg(questions=("quid", "size"), with_head=("has_head", "sum"),
                                               anchor_line=("has_anchor_line", "sum"), to_read=("read", "sum")).to_string())
    print(P[P.read].groupby(["reader", "setting", "qtype"]).size().unstack(fill_value=0).to_string())


def read(rd):
    from tear.reader.mlx_reader import MLXReader, select_questions
    model, max_tokens, sample, _ = READERS[rd]
    Q = {str(q["quid"]): q for q in json.load(open(D / "questions.json"))}
    recs = {r["quid"]: r for r in json.load(open(OUT / "prompts.json"))}
    keys = select_questions([str(x) for x in json.load(open(D / sample))["quids"]])   # the fixed shuffle of every run
    (OUT / "pred").mkdir(parents=True, exist_ok=True)
    reader = None; t0 = time.time(); n_read = 0
    for s in (PRIMARY, SECOND):
        path = out_file(s, model)
        done = {json.loads(l)["quid"] for l in open(path) if l.strip()} if path.exists() else set()
        known = known_answers(rd)
        todo = [k for k in keys if k not in done]
        n_new = sum(sha(recs[k]["prompts"][s]["heada"]) not in known for k in todo)
        print(f"{rd} {s}: {len(done)} done, {len(todo)} to write, about {n_new} to read", flush=True)
        with path.open("a") as fo:
            for k in todo:
                p = recs[k]["prompts"][s]["heada"]; h = sha(p)
                if h in known:
                    pred, src = known[h]
                else:
                    if reader is None:
                        reader = MLXReader(model, max_tokens)
                    pred, src = reader.answer(p), ""; known[h] = (pred, f"heada {s}"); n_read += 1
                    if n_read % 100 == 0:
                        el = time.time() - t0
                        print(f"  {n_read} read, {el / n_read:.2f} s/prompt", flush=True)
                q = Q[k]
                fo.write(json.dumps({"quid": k, "prediction": pred, "answers": q["answers"], "qtype": q["qtype"],
                                     "qlabel": q["qlabel"], "answer_type": q["answer_type"], "copied_from": src,
                                     "prompt_sha": h}, ensure_ascii=False) + "\n"); fo.flush()
    print(f"{rd}: finished, {n_read} prompts read in {time.time() - t0:.0f}s", flush=True)


def score():
    import numpy as np
    import pandas as pd
    m = load_module("kg_reader_report", "46_kg_reader_report.py")
    Q = {str(q["quid"]): q for q in json.load(open(D / "questions.json"))}
    share = pd.Series([q["qtype"] for q in Q.values()]).value_counts(normalize=True).to_dict()
    recs = {r["quid"]: r for r in json.load(open(OUT / "prompts.json"))}
    ref = {"6000": pd.read_csv(ROOT / "results" / "promote_gc_reader" / "per_question_6000.csv", dtype={"quid": str}),
           "1200": pd.read_csv(ROOT / "results" / "promote_gc_reader" / "per_question_1200.csv", dtype={"quid": str})}
    STORED = {("7B", PRIMARY): 0.4950, ("7B", SECOND): 0.5055, ("14B", PRIMARY): 0.5858, ("14B", SECOND): 0.5900}
    rows, notes = [], []
    for rd, (model, _, sample, name) in READERS.items():
        keys = [str(x) for x in json.load(open(D / sample))["quids"]]
        panel = "6000" if rd == "7b" else "1200"
        for s in SETTINGS:
            for prompt, f in (("v3", v3_file(s, model)), ("heada", out_file(s, model))):
                pred = {json.loads(l)["quid"]: json.loads(l)["prediction"] for l in open(f) if l.strip()} if f.exists() else {}
                if not set(keys) <= set(pred):
                    notes.append(f"{name} {s} {prompt}: {len(set(keys) & set(pred))} of {len(keys)} predictions; not scored")
                    continue
                for k in keys:
                    st, li = m.score(pred[k], Q[k])
                    r = recs[k]
                    rows.append({"panel": panel, "system": name, "setting": s, "prompt": prompt, "quid": k, "qtype": r["qtype"],
                                 "qlabel": r["qlabel"], "answer_type": r["answer_type"], "has_head": r["head_len"][s] > 0,
                                 "has_anchor_line": r["has_anchor_line"], "strict": bool(st), "list": bool(li)})
            if any(x["system"] == name and x["setting"] == s and x["prompt"] == "v3" for x in rows):
                v = np.mean([x["strict"] for x in rows if x["system"] == name and x["setting"] == s and x["prompt"] == "v3"])
                assert round(v, 4) == STORED[(name, s)], f"{name} {s} v3 {v:.4f} does not reproduce {STORED[(name, s)]}"
                notes.append(f"check: {name} {s} v3 strict {v:.4f} reproduces the stored value")
        for panel_df, sysname, setting, label in ((ref[panel], "first fact", PRIMARY, "first fact"),
                                                  (ref[panel], "first fact", SECOND, "first fact"),
                                                  (ref[panel], "TimeR4", "released", "TimeR4")):
            x = panel_df[(panel_df.system == sysname) & (panel_df.setting == setting)].set_index("quid")
            if rd == "14b" and any(r["system"] == label and r["panel"] == "1200" and r["setting"] == setting for r in rows):
                continue
            for k in keys:
                r = recs[k]
                rows.append({"panel": panel, "system": label, "setting": setting, "prompt": "-", "quid": k, "qtype": r["qtype"],
                             "qlabel": r["qlabel"], "answer_type": r["answer_type"],
                             "has_head": r["head_len"][PRIMARY] > 0, "has_anchor_line": r["has_anchor_line"],
                             "strict": str(x.loc[k, "strict"]) in ("True", "1", "1.0"),
                             "list": str(x.loc[k, "list"]) in ("True", "1", "1.0")})
    PQ = pd.DataFrame(rows); PQ.to_csv(OUT / "per_question.csv", index=False)

    def vec(panel, system, setting, prompt, col, keys):
        x = PQ[(PQ.panel == panel) & (PQ.system == system) & (PQ.setting == setting) & (PQ.prompt == prompt)].set_index("quid")
        return None if x.empty else x.loc[keys, col].values.astype(bool)

    SUM, PAI, DEC = [], [], []
    for panel, name in (("6000", "7B"), ("1200", "14B")):
        meta = PQ[(PQ.panel == panel) & (PQ.system == "first fact") & (PQ.setting == PRIMARY)].set_index("quid")
        if meta.empty:
            continue
        keys = list(meta.index); types = meta.qtype.values
        groups = [("all", "all", np.ones(len(keys), bool))]
        groups += [("qtype", t, types == t) for t in sorted(set(types))]
        groups += [("qlabel", t, (meta.qlabel == t).values) for t in sorted(set(meta.qlabel))]
        groups += [("answer_type", t, (meta.answer_type == t).values) for t in sorted(set(meta.answer_type))]
        groups += [("lookup head", "with a head", meta.has_head.values.astype(bool)),
                   ("lookup head", "no head", ~meta.has_head.values.astype(bool)),
                   ("anchor line", "with the line", meta.has_anchor_line.values.astype(bool)),
                   ("anchor line", "without", ~meta.has_anchor_line.values.astype(bool))]
        rw = [("reweighted", "test distribution", np.ones(len(keys), bool))]
        rw += [("reweighted", t, (meta.qlabel == t).values) for t in sorted(set(meta.qlabel))]
        cands = [(name, s, p) for s in SETTINGS for p in ("v3", "heada")] + \
                [("first fact", PRIMARY, "-"), ("first fact", SECOND, "-"), ("TimeR4", "released", "-")]
        for sysn, s, p in cands:
            for col in ("strict", "list"):
                v = vec(panel, sysn, s, p, col, keys)
                if v is None or (col == "list" and sysn == "first fact"):
                    continue
                for gt, gv, g in groups + rw:
                    val, lo, hi = m.boot(v[g]) if gt != "reweighted" else m.wboot(types[g], v[g], share)
                    SUM.append({"panel": panel, "system": sysn, "setting": s, "prompt": p, "measure": col, "group_type": gt,
                                "group": gv, "n": int(g.sum()), "value": val, "ci_low": lo, "ci_high": hi})
        pairs = [((name, PRIMARY, "v3"), (name, PRIMARY, "heada"), "Q"), ((name, PRIMARY, "v3"), (name, SECOND, "heada"), "R"),
                 ((name, PRIMARY, "heada"), (name, SECOND, "heada"), "R2"), ((name, SECOND, "v3"), (name, SECOND, "heada"), ""),
                 (("first fact", PRIMARY, "-"), (name, PRIMARY, "heada"), ""), (("first fact", SECOND, "-"), (name, SECOND, "heada"), ""),
                 (("TimeR4", "released", "-"), (name, PRIMARY, "heada"), ""), (("TimeR4", "released", "-"), (name, SECOND, "heada"), "")]
        for a, b, tagname in pairs:
            for col in ("strict", "list"):
                x = vec(panel, *a, "strict" if a[0] == "first fact" else col, keys); y = vec(panel, *b, col, keys)
                if x is None or y is None:
                    continue
                for gt, gv, g in groups + rw:
                    if gt != "reweighted":
                        d, lo, hi, p, up, down = m.mcnemar(x[g], y[g])
                        base_v, with_v = x[g].mean(), y[g].mean()
                    else:
                        d, lo, hi = m.wboot(types[g], y[g].astype(float) - x[g].astype(float), share)
                        base_v, with_v, p, up, down = m.wboot(types[g], x[g], share)[0], m.wboot(types[g], y[g], share)[0], np.nan, np.nan, np.nan
                    PAI.append({"panel": panel, "measure": col, "baseline": " / ".join(a), "variant": " / ".join(b),
                                "group_type": gt, "group": gv, "n": int(g.sum()), "base": base_v, "with_variant": with_v,
                                "diff": d, "ci_low": lo, "ci_high": hi, "mcnemar_p": p, "gains": up, "losses": down})
                    if tagname and col == "strict" and gt == "all":
                        rwrow = m.wboot(types, y.astype(float) - x.astype(float), share)
                        verdict = m.verdict(lo, hi, "heada raises the reader's accuracy", "no change confirmed",
                                            "heada lowers the reader's accuracy")
                        lab = {"Q": "(Q)" if name == "7B" else "(Q14)", "R": "(R)", "R2": "(R2)"}[tagname]
                        DEC.append(f"{lab} {name}, {len(keys)} questions, strict, {' / '.join(b)} - {' / '.join(a)}: "
                                   f"{d:+.4f} [{lo:.4f}, {hi:.4f}], McNemar p {p:.3g}, gains {up}, losses {down} -> {verdict} "
                                   f"(re-weighted {rwrow[0]:+.4f} [{rwrow[1]:.4f}, {rwrow[2]:.4f}])")
    pd.DataFrame(SUM).to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(PAI).to_csv(OUT / "paired.csv", index=False)
    (OUT / "decisions.txt").write_text("\n".join(DEC + notes) + "\n")
    print("\n".join(DEC + notes))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare()
    elif cmd == "plan":
        plan()
    elif cmd == "read":
        read(sys.argv[2])
    elif cmd == "score":
        score()
