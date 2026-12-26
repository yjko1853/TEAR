"""Post hoc (review 10, 2026-12-25; not registered): the 7B and 14B readers of experiment 7 (scripts/57_dirrel_reader.py) on the
final lists with the relation cues in case (iii) of group completion (`kgxc_tear_window_date_dr`, scripts/69_gc_cues_eval.py),
with the same two prompts (v3: the top-15 list; heada: the lookup head with the anchor date) and the same samples.

The registration of the cues (results/prereg_gc_cues.md) kept the readers on the TEAR+GC+DR lists; a mock review asked that
every analysis use the final lists, so this run is reported as post hoc. Decoding is greedy, so a prompt identical, character
for character, to one the same model has already answered with the same token budget (experiments 4, 5, 6, 7) is copied,
not read; only questions whose prompt changed are read.

  .venv/bin/python -I scripts/71_gc_cues_reader.py prepare            (CPU: lists rebuilt and checked, prompts, plan)
  .venv-mlx/bin/python -I scripts/71_gc_cues_reader.py read 7b         (MLX, resumable; reader 7b|14b, prompt heada|v3|all)
  .venv/bin/python -I scripts/71_gc_cues_reader.py score              (CPU: CSVs)
Outputs: results/gc_cues_reader/{prompts.json, plan.csv, pred/*.jsonl, per_question.csv, summary.csv, paired.csv, summary.txt}.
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
OUT = ROOT / "results" / "gc_cues_reader"
TAG = "rule_v2_ground_exact_anydate"
K = 15
FIN, BASE = "kgxc_tear_window_date_dr", "tear_window_date_dr"
DR, GC = "kgx0_tear_window_date_dr", "kgx0_tear_window_date"
PROMPTS = ("heada", "v3")
READERS = {"7b": ("mlx-community/Qwen2.5-7B-Instruct-4bit", 48, "sample_6000.json", "7B"),
           "14b": ("mlx-community/Qwen2.5-14B-Instruct-4bit", 256, "sample_stronger_reader.json", "14B")}
sha = lambda p: hashlib.sha256(p.encode()).hexdigest()


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


E7 = load_module("dirrel_reader", "57_dirrel_reader.py")     # experiment 7: paths of its predictions and earlier ones


def pred_file(setting, prompt, model):
    if setting == FIN:
        return OUT / "pred" / f"{setting}_{TAG}__{Path(model).name}__k{K}__p-{prompt}.jsonl"
    return E7.pred_file(setting, prompt, model)


def prepare():
    import numpy as np
    import tear.rerank.kgxc as kgxc
    from tear.data.multitq import stage_query
    from tear.reader.prompt import build_prompt
    dev = load_module("dev_prompt", "52_dev_prompt_explore.py")
    OUT.mkdir(parents=True, exist_ok=True)
    qs = json.load(open(D / "questions.json")); slots = json.load(open(D / "slots_rule_v2.json"))
    anchors = json.load(open(D / "anchors.json"))
    order = [str(x) for x in json.load(open(D / "rerank" / "question_order.json"))["question_ids"]]
    assert [str(q["quid"]) for q in qs] == order
    pos = {k: i for i, k in enumerate(order)}
    voc = json.load(open(D / "vocab.json")); ents = voc["entities"]; rels = voc.get("relations") or voc["predicates"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    from tear.rerank.kgx import KGIndexX
    F = np.load(D / "facts.npz"); idx = KGIndexX(F["s_id"], F["r_id"], F["o_id"], F["t_days"], len(ents), len(rels))
    femb = np.load(D / "fact_emb.npy", mmap_mode="r"); qemb = np.load(D / "q_emb.npy", mmap_mode="r")
    sents = (D / "sentences.txt").read_text().splitlines()
    base = np.load(D / "rerank" / f"{BASE}_{TAG}_top30_ids.npy")
    saved = np.load(D / "rerank" / f"{FIN}_{TAG}_top30_ids.npy", mmap_mode="r")
    quids = [str(x) for x in json.load(open(D / "sample_6000.json"))["quids"]]
    q14 = {str(x) for x in json.load(open(D / "sample_stronger_reader.json"))["quids"]}
    e7 = {r["quid"]: r for r in json.load(open(E7.OUT / "prompts.json"))}
    captured = []
    original = kgxc.apply_lookup

    def recording(base_ids, head_ids, k=30):
        captured.append([int(x) for x in head_ids]); return original(base_ids, head_ids, k=k)

    kgxc.apply_lookup = recording
    recs = []; t0 = time.time()
    for n, key in enumerate(quids, 1):
        i = pos[key]; q = qs[i]; text = stage_query(q)
        note = dev.anchor_line(anchors.get(key))
        captured.clear()
        lst = kgxc.kgxc_list(base[i], i, text, slots.get(key), anchors.get(key), idx, femb, qemb, e2i, r2i, F, rels)
        assert np.array_equal(np.asarray(lst, np.int64), np.asarray(saved[i], np.int64)), f"{FIN} {key} not reproduced"
        head = captured[-1][:K] if captured else []
        assert [int(x) for x in lst[:len(head)]] == head
        full = [sents[int(f)] for f in lst[:K]]; hf = [sents[int(f)] for f in head] if head else full
        v3 = dev.make_prompt(full, text, None, False)
        assert v3 == build_prompt(full, text, "v3")
        r7 = e7[key]
        recs.append({"quid": key, "qtype": q["qtype"], "qlabel": q["qlabel"], "answer_type": q["answer_type"],
                     "in_1200": key in q14, "head_len": len(head),
                     "prompts": {FIN: {"v3": v3, "heada": dev.make_prompt(hf, text, note, False)}, DR: r7["prompts"][DR],
                                 GC: r7["prompts"][GC]}})
        if n % 1000 == 0:
            print(f"{n}/{len(quids)} questions, {time.time() - t0:.0f}s", flush=True)
    kgxc.apply_lookup = original
    json.dump(recs, open(OUT / "prompts.json", "w"), ensure_ascii=False)
    print("check: the rebuilt", FIN, "lists equal the saved array for all", len(recs), "sampled questions", flush=True)
    plan()


def known_answers(rd):
    model = READERS[rd][0]
    known = E7.known_answers(rd)                       # experiments 4, 5, 6 and 7 (all prompts already answered)
    for p in PROMPTS:
        f = pred_file(FIN, p, model)
        if f.exists():
            for l in open(f):
                if l.strip():
                    x = json.loads(l); known.setdefault(x["prompt_sha"], (x["prediction"], x["copied_from"] or f"{p} {FIN}"))
    return known


def plan():
    import pandas as pd
    recs = {r["quid"]: r for r in json.load(open(OUT / "prompts.json"))}
    rows = []
    for rd, (model, _, sample, _) in READERS.items():
        keys = [str(x) for x in json.load(open(D / sample))["quids"]]
        known = {h: v[1] for h, v in known_answers(rd).items()}
        for p in PROMPTS:
            for k in keys:
                r = recs[k]; h = sha(r["prompts"][FIN][p]); src = known.get(h)
                rows.append({"reader": rd, "prompt": p, "quid": k, "qtype": r["qtype"], "answer_type": r["answer_type"],
                             "same_as_dr": r["prompts"][FIN][p] == r["prompts"][DR][p], "copy_from": src or "", "read": src is None})
                if src is None:
                    known[h] = f"{p} {FIN}"
    P = pd.DataFrame(rows); P.to_csv(OUT / "plan.csv", index=False)
    print(P.groupby(["reader", "prompt"]).agg(questions=("quid", "size"), same_as_dr=("same_as_dr", "sum"),
                                              to_read=("read", "sum")).to_string())


def read(rd, which="all"):
    from tear.reader.mlx_reader import MLXReader, select_questions
    model, max_tokens, sample, _ = READERS[rd]
    Q = {str(q["quid"]): q for q in json.load(open(D / "questions.json"))}
    recs = {r["quid"]: r for r in json.load(open(OUT / "prompts.json"))}
    keys = select_questions([str(x) for x in json.load(open(D / sample))["quids"]])
    (OUT / "pred").mkdir(parents=True, exist_ok=True)
    reader = None; t0 = time.time(); n_read = 0
    for p in (PROMPTS if which == "all" else (which,)):
        path = pred_file(FIN, p, model)
        done = {json.loads(l)["quid"] for l in open(path) if l.strip()} if path.exists() else set()
        known = known_answers(rd)
        todo = [k for k in keys if k not in done]
        n_new = sum(sha(recs[k]["prompts"][FIN][p]) not in known for k in todo)
        print(f"{rd} {FIN} {p}: {len(done)} done, {len(todo)} to write, about {n_new} to read", flush=True)
        with path.open("a") as fo:
            for k in todo:
                pr = recs[k]["prompts"][FIN][p]; h = sha(pr)
                if h in known:
                    pred, src = known[h]
                else:
                    if reader is None:
                        reader = MLXReader(model, max_tokens)
                    pred, src = reader.answer(pr), ""; known[h] = (pred, f"{p} {FIN}"); n_read += 1
                    if n_read % 50 == 0:
                        print(f"  {n_read} read, {(time.time() - t0) / n_read:.2f} s/prompt (wall clock)", flush=True)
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
    order = [str(x) for x in json.load(open(D / "rerank" / "question_order.json"))["question_ids"]]
    pos = {k: i for i, k in enumerate(order)}
    e7 = pd.read_csv(E7.OUT / "per_question.csv", dtype={"quid": str})
    # first fact of the final lists (LLM-free exact), from scripts/69
    sys.path.insert(0, str(ROOT))
    from tear.data.candidates import CandidatePool
    from tear.evaluation.hits import llmfree_rows
    slots = json.load(open(D / "slots_rule_v2.json")); voc = json.load(open(D / "vocab.json"))
    Fk = np.load(D / "facts.npz"); pool = CandidatePool("multitq_orig", 1000, questions_file="questions.json", suffix="")
    qby = {pool.key(q): q for q in pool.qs}
    L = np.load(D / "rerank" / f"{FIN}_{TAG}_top30_ids.npy")
    ff = pd.DataFrame(llmfree_rows(L[:, 0], order, qby, slots, Fk, voc["entities"], voc["timestamps"], FIN),
                      columns=["reranker", "qtype", "qlabel", "answer_type", "exact", "lenient"])
    ff_ok = dict(zip(order, ff.exact.values.astype(bool)))
    rows, notes = [], []
    for rd, (model, _, sample, name) in READERS.items():
        keys = [str(x) for x in json.load(open(D / sample))["quids"]]
        panel = "6000" if rd == "7b" else "1200"
        for prompt in PROMPTS:
            f = pred_file(FIN, prompt, model)
            pred = {json.loads(l)["quid"]: json.loads(l)["prediction"] for l in open(f) if l.strip()} if f.exists() else {}
            if not set(keys) <= set(pred):
                notes.append(f"{name} {FIN} {prompt}: {len(set(keys) & set(pred))} of {len(keys)} predictions; not scored")
                continue
            for k in keys:
                st, li = m.score(pred[k], Q[k]); r = recs[k]
                rows.append({"panel": panel, "system": name, "setting": FIN, "prompt": prompt, "quid": k, "qtype": r["qtype"],
                             "qlabel": r["qlabel"], "answer_type": r["answer_type"], "strict": bool(st), "list": bool(li)})
        for k in keys:
            r = recs[k]
            rows.append({"panel": panel, "system": "first fact", "setting": FIN, "prompt": "-", "quid": k, "qtype": r["qtype"],
                         "qlabel": r["qlabel"], "answer_type": r["answer_type"], "strict": ff_ok[k], "list": ff_ok[k]})
    x7 = e7[["panel", "system", "setting", "prompt", "quid", "qtype", "qlabel", "answer_type", "strict", "list"]].copy()
    x7["panel"] = x7.panel.astype(str)
    PQ = pd.concat([pd.DataFrame(rows), x7], ignore_index=True)
    PQ.to_csv(OUT / "per_question.csv", index=False)
    truth = lambda v: np.array([str(x) in ("True", "1", "1.0") for x in v])

    def vec(panel, system, setting, prompt, col, keys):
        x = PQ[(PQ.panel == panel) & (PQ.system == system) & (PQ.setting == setting) & (PQ.prompt == prompt)].set_index("quid")
        return None if x.empty else truth(x.loc[keys, col].values)

    SUM, PAI, TXT = [], [], []
    for panel, name in (("6000", "7B"), ("1200", "14B")):
        meta = PQ[(PQ.panel == panel) & (PQ.system == "first fact") & (PQ.setting == FIN)].set_index("quid")
        keys = list(meta.index); types = meta.qtype.values
        cands = [(name, s, p) for s in (GC, DR, FIN) for p in PROMPTS] + [("first fact", s, "-") for s in (GC, DR, FIN)] + \
                [("TimeR4", "released", "-")]
        for sysn, s, p in cands:
            v = vec(panel, sysn, s, p, "strict", keys)
            if v is None:
                continue
            val, lo, hi = m.boot(v); rv, rlo, rhi = m.wboot(types, v, share)
            SUM.append({"panel": panel, "system": sysn, "setting": s, "prompt": p, "n": len(keys), "value": val, "ci_low": lo,
                        "ci_high": hi, "reweighted": rv, "rw_low": rlo, "rw_high": rhi})
            for t in ("Multiple", "Single"):
                g = (meta.qlabel == t).values
                SUM.append({"panel": panel, "system": sysn, "setting": s, "prompt": p, "n": int(g.sum()), "group": t,
                            "value": v[g].mean(), "reweighted": m.wboot(types[g], v[g], share)[0]})
            for t in ("entity", "time"):
                g = (meta.answer_type == t).values
                SUM.append({"panel": panel, "system": sysn, "setting": s, "prompt": p, "n": int(g.sum()), "group": t,
                            "value": v[g].mean(), "reweighted": m.wboot(types[g], v[g], share)[0]})
        pairs = [((name, DR, "heada"), (name, FIN, "heada")), ((name, DR, "v3"), (name, FIN, "v3")),
                 ((name, GC, "heada"), (name, FIN, "heada")), ((name, GC, "v3"), (name, FIN, "v3")),
                 (("first fact", FIN, "-"), (name, FIN, "heada")), (("TimeR4", "released", "-"), (name, FIN, "heada")),
                 (("TimeR4", "released", "-"), (name, FIN, "v3")), (("first fact", DR, "-"), ("first fact", FIN, "-"))]
        for a, b in pairs:
            x = vec(panel, *a, "strict", keys); y = vec(panel, *b, "strict", keys)
            if x is None or y is None:
                continue
            d, lo, hi, p, up, down = m.mcnemar(x, y)
            rd_, rlo, rhi = m.wboot(types, y.astype(float) - x.astype(float), share)
            PAI.append({"panel": panel, "baseline": " / ".join(a), "variant": " / ".join(b), "n": len(keys), "base": x.mean(),
                        "with_variant": y.mean(), "diff": d, "ci_low": lo, "ci_high": hi, "mcnemar_p": p, "gains": up,
                        "losses": down, "rw_diff": rd_, "rw_low": rlo, "rw_high": rhi})
            TXT.append(f"{panel} {' / '.join(b)} - {' / '.join(a)}: {x.mean():.4f} -> {y.mean():.4f}, {d:+.4f} [{lo:.4f}, {hi:.4f}], "
                       f"p {p:.3g}, +{up} -{down}; re-weighted {rd_:+.4f} [{rlo:.4f}, {rhi:.4f}]")
    S = pd.DataFrame(SUM); S.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(PAI).to_csv(OUT / "paired.csv", index=False)
    TXT += [f"{r.panel} {r.system} {r.setting} {r.prompt}: {r.value:.4f} (re-weighted {r.reweighted:.4f})"
            for r in S[S.get("group").isna()].itertuples()] + notes
    (OUT / "summary.txt").write_text("\n".join(TXT) + "\n")
    print("\n".join(TXT))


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
