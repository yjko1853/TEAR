"""Experiment 7 (results/prereg_dirrel_reader.md): the 7B and 14B readers on the TEAR+GC+DR lists (`kgx0_tear_window_date_dr`,
scripts/56_dirrel_eval.py), with the two prompts of the paper: v3 (the top-15 list) and heada (the lookup head with the anchor
date; scripts/52, scripts/54). The baseline is the same reader and prompt on the TEAR+GC lists (`kgx0_tear_window_date`),
read in experiments 4 and 6.

  .venv/bin/python -I scripts/57_dirrel_reader.py prepare          (CPU: DR lists rebuilt and checked, prompts, plan)
  .venv-mlx/bin/python -I scripts/57_dirrel_reader.py read 7b heada   (MLX, resumable; reader 7b|14b, prompt heada|v3|all)
  .venv/bin/python -I scripts/57_dirrel_reader.py score            (CPU: CSVs and the registered verdicts)

prepare rebuilds `kgx0_tear_window_date_dr` for the sampled questions with the code that made it
(tear.rerank.kgx.kgx_list(ties=False) on the saved `tear_window_date_dr` list), stops if a rebuilt list differs from the saved
array, records the lookup head, and writes the v3 and heada prompts with the functions of scripts/52 (make_prompt,
anchor_line). A prompt identical, character for character, to one the same model has already answered with the same token
budget (experiments 4, 5, 6 or this run) is copied, not read (greedy decoding).
Outputs: results/dirrel_reader/{prompts.json, plan.csv, pred/*.jsonl, per_question.csv, summary.csv, paired.csv,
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
OUT = ROOT / "results" / "dirrel_reader"
TAG = "rule_v2_ground_exact_anydate"
K = 15
DR, DR_BASE = "kgx0_tear_window_date_dr", "tear_window_date_dr"
GC = "kgx0_tear_window_date"
PROMPTS = ("heada", "v3")                       # reading order: heada (primary) first
READERS = {"7b": ("mlx-community/Qwen2.5-7B-Instruct-4bit", 48, "sample_6000.json", "7B"),
           "14b": ("mlx-community/Qwen2.5-14B-Instruct-4bit", 256, "sample_stronger_reader.json", "14B")}
EXP6 = ROOT / "results" / "head_prompt_reader"
V3_PRED = {"kgx0_tear_window_date": ROOT / "results" / "kg_reader" / "pred",
           "kgx0_tear_window_promote_date": ROOT / "results" / "promote_gc_reader" / "pred"}
STORED = {("7B", "v3"): 0.4950, ("7B", "heada"): 0.6918, ("14B", "v3"): 0.5858, ("14B", "heada"): 0.7300}
sha = lambda p: hashlib.sha256(p.encode()).hexdigest()


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def pred_file(setting, prompt, model):
    """Predictions of `model` with `prompt` on `setting`: earlier runs for the TEAR+GC lists, this run for DR."""
    name = f"{setting}_{TAG}__{Path(model).name}__k{K}__p-{prompt}.jsonl"
    if setting == DR:
        return OUT / "pred" / name
    return (V3_PRED[setting] if prompt == "v3" else EXP6 / "pred") / name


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
    base = np.load(D / "rerank" / f"{DR_BASE}_{TAG}_top30_ids.npy")
    saved = np.load(D / "rerank" / f"{DR}_{TAG}_top30_ids.npy", mmap_mode="r")
    quids = [str(x) for x in json.load(open(D / "sample_6000.json"))["quids"]]
    q14 = {str(x) for x in json.load(open(D / "sample_stronger_reader.json"))["quids"]}
    assert q14 <= set(quids), "the 14B sample is not inside the 7B sample"
    exp6 = {r["quid"]: r for r in json.load(open(EXP6 / "prompts.json"))}
    captured = []
    original = kgx.apply_lookup

    def recording(base_ids, head_ids, k=30):          # the head that kgx_list puts on top, recorded; the list is unchanged
        captured.append([int(x) for x in head_ids]); return original(base_ids, head_ids, k=k)

    kgx.apply_lookup = recording
    recs = []; t0 = time.time()
    for n, key in enumerate(quids, 1):
        i = pos[key]; q = qs[i]; text = stage_query(q)
        note = dev.anchor_line(anchors.get(key))
        captured.clear()
        lst = kgx.kgx_list(base[i], i, text, slots.get(key), anchors.get(key), idx, femb, qemb, e2i, r2i, F, ties=False)
        assert np.array_equal(np.asarray(lst, np.int64), np.asarray(saved[i], np.int64)), f"{DR} {key} not reproduced"
        head = captured[-1][:K] if captured else []
        assert [int(x) for x in lst[:len(head)]] == head
        full = [sents[int(f)] for f in lst[:K]]; hf = [sents[int(f)] for f in head] if head else full
        v3 = dev.make_prompt(full, text, None, False)
        assert v3 == build_prompt(full, text, "v3")       # the prompt of scripts/07 for this list
        e6 = exp6[key]
        recs.append({"quid": key, "qtype": q["qtype"], "qlabel": q["qlabel"], "answer_type": q["answer_type"],
                     "in_1200": key in q14, "has_anchor_line": note is not None, "head_len": {DR: len(head), GC: e6["head_len"][GC]},
                     "prompts": {DR: {"v3": v3, "heada": dev.make_prompt(hf, text, note, False)},
                                 GC: e6["prompts"][GC]}})
        if n % 1000 == 0:
            print(f"{n}/{len(quids)} questions, {time.time() - t0:.0f}s", flush=True)
    kgx.apply_lookup = original
    json.dump(recs, open(OUT / "prompts.json", "w"), ensure_ascii=False)
    print("check: the rebuilt", DR, "lists equal the saved array for all", len(recs), "sampled questions", flush=True)
    plan()


def known_answers(rd):
    """{prompt sha: (prediction, source)} of the prompts this model has already answered with the same token budget."""
    model, _, sample, _ = READERS[rd]
    keys = [str(x) for x in json.load(open(D / sample))["quids"]]
    e6 = {r["quid"]: r for r in json.load(open(EXP6 / "prompts.json"))}
    known = {}
    for s in V3_PRED:                                   # experiments 4 and 5: v3 on the TEAR+GC and promote lists
        f = V3_PRED[s] / f"{s}_{TAG}__{Path(model).name}__k{K}__p-v3.jsonl"
        if f.exists():
            pred = {json.loads(l)["quid"]: json.loads(l)["prediction"] for l in open(f) if l.strip()}
            for k in keys:
                if k in pred:
                    known.setdefault(sha(e6[k]["prompts"][s]["v3"]), (pred[k], f"v3 {s}"))
    for f in sorted((EXP6 / "pred").glob(f"*__{Path(model).name}__k{K}__p-heada.jsonl")):   # experiment 6
        for l in open(f):
            if l.strip():
                x = json.loads(l); known.setdefault(x["prompt_sha"], (x["prediction"], x["copied_from"] or f"heada {f.name.split('_rule')[0]}"))
    for p in PROMPTS:                                   # this run
        f = pred_file(DR, p, model)
        if f.exists():
            for l in open(f):
                if l.strip():
                    x = json.loads(l); known.setdefault(x["prompt_sha"], (x["prediction"], x["copied_from"] or f"{p} {DR}"))
    return known


def plan():
    import pandas as pd
    recs = {r["quid"]: r for r in json.load(open(OUT / "prompts.json"))}
    rows = []
    for rd, (model, _, sample, _) in READERS.items():
        keys = [str(x) for x in json.load(open(D / sample))["quids"]]
        known = {h: v[1] for h, v in known_answers(rd).items()}
        for p in PROMPTS:
            assert pred_file(GC, p, model).exists(), f"{pred_file(GC, p, model).name}: baseline predictions missing"
            for k in keys:
                r = recs[k]; h = sha(r["prompts"][DR][p]); src = known.get(h)
                rows.append({"reader": rd, "prompt": p, "quid": k, "qtype": r["qtype"], "answer_type": r["answer_type"],
                             "has_head": r["head_len"][DR] > 0, "same_as_gc": r["prompts"][DR][p] == r["prompts"][GC][p],
                             "copy_from": src or "", "read": src is None})
                if src is None:
                    known[h] = f"{p} {DR}"
    P = pd.DataFrame(rows); P.to_csv(OUT / "plan.csv", index=False)
    print(P.groupby(["reader", "prompt"]).agg(questions=("quid", "size"), with_head=("has_head", "sum"),
                                              same_as_gc=("same_as_gc", "sum"), to_read=("read", "sum")).to_string())
    print(P[P.read].groupby(["reader", "prompt", "qtype"]).size().unstack(fill_value=0).to_string())


def read(rd, which="all"):
    from tear.reader.mlx_reader import MLXReader, select_questions
    model, max_tokens, sample, _ = READERS[rd]
    Q = {str(q["quid"]): q for q in json.load(open(D / "questions.json"))}
    recs = {r["quid"]: r for r in json.load(open(OUT / "prompts.json"))}
    keys = select_questions([str(x) for x in json.load(open(D / sample))["quids"]])   # the fixed shuffle of every run
    (OUT / "pred").mkdir(parents=True, exist_ok=True)
    reader = None; t0 = time.time(); n_read = 0
    for p in (PROMPTS if which == "all" else (which,)):
        path = pred_file(DR, p, model)
        done = {json.loads(l)["quid"] for l in open(path) if l.strip()} if path.exists() else set()
        known = known_answers(rd)
        todo = [k for k in keys if k not in done]
        n_new = sum(sha(recs[k]["prompts"][DR][p]) not in known for k in todo)
        print(f"{rd} {DR} {p}: {len(done)} done, {len(todo)} to write, about {n_new} to read", flush=True)
        with path.open("a") as fo:
            for k in todo:
                pr = recs[k]["prompts"][DR][p]; h = sha(pr)
                if h in known:
                    pred, src = known[h]
                else:
                    if reader is None:
                        reader = MLXReader(model, max_tokens)
                    pred, src = reader.answer(pr), ""; known[h] = (pred, f"{p} {DR}"); n_read += 1
                    if n_read % 100 == 0:
                        el = time.time() - t0
                        print(f"  {n_read} read, {el / n_read:.2f} s/prompt (wall clock)", flush=True)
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
    ch = pd.read_csv(ROOT / "results" / "dirrel" / "multitq_orig_test_changed.csv", dtype={"quid": str}).set_index("quid")
    rows, notes = [], []
    for rd, (model, _, sample, name) in READERS.items():
        keys = [str(x) for x in json.load(open(D / sample))["quids"]]
        panel = "6000" if rd == "7b" else "1200"
        for s in (GC, DR):
            for prompt in PROMPTS:
                f = pred_file(s, prompt, model)
                pred = {json.loads(l)["quid"]: json.loads(l)["prediction"] for l in open(f) if l.strip()} if f.exists() else {}
                if not set(keys) <= set(pred):
                    notes.append(f"{name} {s} {prompt}: {len(set(keys) & set(pred))} of {len(keys)} predictions; not scored")
                    continue
                for k in keys:
                    st, li = m.score(pred[k], Q[k]); r = recs[k]
                    rows.append({"panel": panel, "system": name, "setting": s, "prompt": prompt, "quid": k, "qtype": r["qtype"],
                                 "qlabel": r["qlabel"], "answer_type": r["answer_type"], "has_head": r["head_len"][DR] > 0,
                                 "dr_changed_top1": k in ch.index, "strict": bool(st), "list": bool(li)})
                if s == GC:
                    v = np.mean([x["strict"] for x in rows if x["system"] == name and x["setting"] == GC and x["prompt"] == prompt])
                    assert round(v, 4) == STORED[(name, prompt)], f"{name} {GC} {prompt} {v:.4f} does not reproduce {STORED[(name, prompt)]}"
                    notes.append(f"check: {name} {GC} {prompt} strict {v:.4f} reproduces the stored value")
        x = ref[panel]; ff = x[(x.system == "first fact") & (x.setting == GC)].set_index("quid")
        tr = x[(x.system == "TimeR4") & (x.setting == "released")].set_index("quid")
        truth = lambda v: str(v) in ("True", "1", "1.0")
        for k in keys:
            r = recs[k]; base_ok = truth(ff.loc[k, "strict"])
            if k in ch.index:
                assert bool(ch.loc[k, "base_ok"]) == base_ok, f"first fact of {GC} for {k} differs from results/dirrel"
                dr_ok = bool(ch.loc[k, "dr_ok"])
            else:
                dr_ok = base_ok
            common = {"panel": panel, "prompt": "-", "quid": k, "qtype": r["qtype"], "qlabel": r["qlabel"],
                      "answer_type": r["answer_type"], "has_head": r["head_len"][DR] > 0, "dr_changed_top1": k in ch.index}
            rows.append({**common, "system": "first fact", "setting": GC, "strict": base_ok, "list": base_ok})
            rows.append({**common, "system": "first fact", "setting": DR, "strict": dr_ok, "list": dr_ok})
            rows.append({**common, "system": "TimeR4", "setting": "released", "strict": truth(tr.loc[k, "strict"]),
                         "list": truth(tr.loc[k, "list"])})
    PQ = pd.DataFrame(rows); PQ.to_csv(OUT / "per_question.csv", index=False)

    def vec(panel, system, setting, prompt, col, keys):
        x = PQ[(PQ.panel == panel) & (PQ.system == system) & (PQ.setting == setting) & (PQ.prompt == prompt)].set_index("quid")
        return None if x.empty else x.loc[keys, col].values.astype(bool)

    SUM, PAI, DEC = [], [], []
    for panel, name in (("6000", "7B"), ("1200", "14B")):
        meta = PQ[(PQ.panel == panel) & (PQ.system == "first fact") & (PQ.setting == GC)].set_index("quid")
        keys = list(meta.index); types = meta.qtype.values
        groups = [("all", "all", np.ones(len(keys), bool))]
        groups += [("qtype", t, types == t) for t in sorted(set(types))]
        groups += [("qlabel", t, (meta.qlabel == t).values) for t in sorted(set(meta.qlabel))]
        groups += [("answer_type", t, (meta.answer_type == t).values) for t in sorted(set(meta.answer_type))]
        groups += [("lookup head", "with a head", meta.has_head.values.astype(bool)),
                   ("lookup head", "no head", ~meta.has_head.values.astype(bool)),
                   ("DR top-1", "changed", meta.dr_changed_top1.values.astype(bool)),
                   ("DR top-1", "unchanged", ~meta.dr_changed_top1.values.astype(bool))]
        rw = [("reweighted", "test distribution", np.ones(len(keys), bool))]
        rw += [("reweighted", t, (meta.qlabel == t).values) for t in sorted(set(meta.qlabel))]
        rw += [("reweighted", t, (meta.answer_type == t).values) for t in sorted(set(meta.answer_type))]
        cands = [(name, s, p) for s in (GC, DR) for p in PROMPTS] + \
                [("first fact", GC, "-"), ("first fact", DR, "-"), ("TimeR4", "released", "-")]
        for sysn, s, p in cands:
            for col in ("strict", "list"):
                v = vec(panel, sysn, s, p, col, keys)
                if v is None or (col == "list" and sysn == "first fact"):
                    continue
                for gt, gv, g in groups + rw:
                    val, lo, hi = m.boot(v[g]) if gt != "reweighted" else m.wboot(types[g], v[g], share)
                    SUM.append({"panel": panel, "system": sysn, "setting": s, "prompt": p, "measure": col, "group_type": gt,
                                "group": gv, "n": int(g.sum()), "value": val, "ci_low": lo, "ci_high": hi})
        pairs = [((name, GC, "heada"), (name, DR, "heada"), "P"), ((name, GC, "v3"), (name, DR, "v3"), "S"),
                 (("first fact", GC, "-"), ("first fact", DR, "-"), ""), (("first fact", DR, "-"), (name, DR, "heada"), ""),
                 (("TimeR4", "released", "-"), (name, DR, "heada"), ""), (("TimeR4", "released", "-"), (name, DR, "v3"), "")]
        for a, b, tagname in pairs:
            for col in ("strict", "list"):
                x = vec(panel, *a, "strict" if a[0] == "first fact" else col, keys)
                y = vec(panel, *b, "strict" if b[0] == "first fact" else col, keys)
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
                        verdict = m.verdict(lo, hi, "DR raises the reader's accuracy", "no change confirmed",
                                            "DR lowers the reader's accuracy")
                        lab = "(%s%s)" % (tagname, "" if name == "7B" else "14")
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
        read(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "all")
    elif cmd == "score":
        score()
