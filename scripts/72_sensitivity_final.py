"""Post hoc (review 10, 2026-12-25): scripts/62_sensitivity_review4.py repeated on the final lists with the relation cues in case
(iii) of group completion (`kgxc_tear_window_date_dr`, tear.rerank.kgxc.kgxc_list, lambda4 also in the cued head); descriptive,
nothing is selected. The text below is that of scripts/62; "TEAR+GC+DR" here means the final lists, the outputs go to
results/sensitivity_final/ and the anchor phrase embeddings are read from results/sensitivity_review4/.

Sensitivity to the remaining fixed parameters (results/prereg_review4_sensitivity.md; descriptive, nothing is selected).

One parameter at a time, the others at their paper values (lambda3 = lambda4 = 0.8, theta = 0.5, N = 1000), on the 54,584
MultiTQ test questions (multitq_orig, test split), LLM-free exact Hit@1:
  lambda3, lambda4   DR penalties (tear.rerank.dirrel.dirrel_scores), each in {0.5..1.0} with the other at 0.8, and both
                     together; measured on TEAR+GC+DR (kgx0_tear_window_date_dr)
  theta              anchor-grounding cosine threshold (tau of tear.labeling.anchor.AnchorResolver) in {0.3..0.7}; the saved
                     anchors.json keeps no cosine, so the anchor phrases are re-encoded (all-mpnet-base-v2, CPU, batch 64, as
                     scripts/14_ground_anchors.py does) in a child process (--encode_anchors; torch only, no faiss) and the
                     resolution is re-run; measured on TEAR+window (tear_window, with grounding) and TEAR+GC+DR
  N                  pool size in {100, 200, 500, 1000}, the similarity-ordered pool of 1,000 truncated (no new retrieval);
                     features rebuilt on the truncated pool; measured on TEAR+window and TEAR+GC+DR
The run first checks that the paper's settings reproduce the saved lists (tear_window, tear_window_date, tear_window_date_dr,
kgx0_tear_window_date_dr) and their Hit@1 (0.5015, 0.8467), and that the re-encoded grounding at theta = 0.5 reproduces
anchors.json, and stops otherwise. Saved lists are read, never written. Group completion of a question is re-run only when its
input (the top-30 list or its anchor record) differs from the paper's; otherwise the saved row is the output (kgx_list is a
function of that input; spot-checked below).

Outputs (new files only): results/sensitivity_review4/{summary.csv, paired.csv, theta_grounding.csv, per_question_hits.npz,
anchor_phrase_emb.npy, anchor_phrase_keys.json, report.md}

  .venv/bin/python -I scripts/62_sensitivity_review4.py               # numpy only; spawns the encoder child if needed
  .venv/bin/python -I scripts/62_sensitivity_review4.py --encode_anchors   # child: torch only
"""
import argparse
import copy
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DS = "multitq_orig"
D = ROOT / "cache" / DS
RDIR = D / "rerank"
OUT = ROOT / "results" / "sensitivity_final"
EMB_DIR = ROOT / "results" / "sensitivity_review4"   # anchor phrase embeddings of scripts/62, read only
TAG = "rule_v2_ground_exact_anydate"
PAPER = {"lam3": 0.8, "lam4": 0.8, "theta": 0.5, "N": 1000}
PAPER_HIT = {"TEAR+GC+DR": 0.8664, "TEAR+window": 0.5015}
LAMS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
THETAS = [0.3, 0.4, 0.5, 0.6, 0.7]
NS = [100, 200, 500, 1000]
CORE = ("type", "phrase", "status", "anchor", "anchor_source", "relation", "date", "n_dates")
EMB = EMB_DIR / "anchor_phrase_emb.npy"
EMB_KEYS = EMB_DIR / "anchor_phrase_keys.json"


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- child: re-encode anchor phrases (torch only)
def encode_anchors():
    import torch
    torch.set_num_threads(2)
    from tear.data.multitq import stage_query
    from tear.labeling.anchor import anchor_phrase
    from tear.retrieval.encoder import load_encoder
    from tear.utils.io import load_json
    assert "faiss" not in sys.modules
    qs = load_json(D / "questions.json")
    items = [(str(q["quid"]), anchor_phrase(stage_query(q))) for q in qs]
    items = [(k, p) for k, p in items if p]
    model = load_encoder("cpu")[0]
    t0 = time.time()
    e = model.encode([p[1] for _, p in items], batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    e = (e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)).astype(np.float32)   # as scripts/14_ground_anchors.encode
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(EMB, e)
    EMB_KEYS.write_text(json.dumps([k for k, _ in items]))
    log(f"encoded {len(items)} anchor phrases in {time.time() - t0:.1f}s -> {EMB}")


# --------------------------------------------------------------------------- statistics (as scripts/56_dirrel_eval.sig)
def sig(a, b):
    """Paired difference b - a: mean, bootstrap 95% CI (10,000 resamples, seed 0), McNemar p (continuity corrected), b01, b10."""
    a = np.asarray(a, bool); b = np.asarray(b, bool); rng = np.random.default_rng(0)
    b01 = int((~a & b).sum()); b10 = int((a & ~b).sum())
    p = math.erfc(math.sqrt(((abs(b01 - b10) - 1) ** 2 / max(1, b01 + b10)) / 2)) if b01 + b10 else 1.0
    d = b.astype(float) - a.astype(float)
    if not d.any():
        return 0.0, 0.0, 0.0, 1.0, 0, 0
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, b01, b10


def main():
    import pandas as pd
    from tear.data.candidates import CandidatePool
    from tear.data.multitq import stage_query
    from tear.evaluation.hits import llmfree_rows
    from tear.labeling.anchor import AnchorResolver, anchor_phrase
    from tear.rerank.core import rerank
    from tear.rerank.dirrel import dirrel_masks, dirrel_scores
    from tear.rerank.features import build_features
    from tear.rerank.kgx import KGIndexX
    from tear.rerank.kgxc import kgxc_list
    from tear.utils.io import load_json

    OUT.mkdir(parents=True, exist_ok=True)
    if not (EMB.exists() and EMB_KEYS.exists()):
        raise SystemExit("anchor phrase embeddings of scripts/62 missing")
    assert "torch" not in sys.modules and "faiss" not in sys.modules

    slots = load_json(D / "slots_rule_v2.json"); anchors0 = load_json(D / "anchors.json")
    pool = CandidatePool(DS, 1000)
    order = [str(x) for x in load_json(RDIR / "question_order.json")["question_ids"]]
    assert [pool.key(q) for q in pool.qs] == order, "question order differs from the saved lists"
    assert (np.diff(pool.sims, axis=1) <= 0).all(), "the pool is not ordered by similarity"
    Q = len(order)
    keys = order
    texts = [stage_query(q) for q in pool.qs]
    qlabel = np.array([q["qlabel"] for q in pool.qs])

    voc = load_json(D / "vocab.json"); ents = voc["entities"]; rels = voc["relations"]; tss = voc["timestamps"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    Fk = np.load(D / "facts.npz"); Fk = {k: Fk[k] for k in Fk.files}
    idx = KGIndexX(Fk["s_id"], Fk["r_id"], Fk["o_id"], Fk["t_days"], len(ents), len(rels))
    femb = np.load(D / "fact_emb.npy", mmap_mode="r"); qemb = np.load(D / "q_emb.npy", mmap_mode="r")
    qby = {pool.key(q): q for q in pool.qs}

    def hits(lst):
        r = llmfree_rows(lst[:, 0], order, qby, slots, Fk, ents, tss, "x")
        return np.fromiter((x[4] for x in r), bool, len(r))

    def feats(p, anchors):
        return build_features(p, slots, None, "any", "exact", "v2", anchors, True, True)

    def top30(p, perm):
        return np.take_along_axis(p.ids, perm[:, :30], axis=1).astype(np.int32)

    def gc_one(row, i, anchors, l4=0.8, branch=False):
        k = keys[i]
        return kgxc_list(row, i, texts[i], slots.get(k), anchors.get(k), idx, femb, qemb, e2i, r2i, Fk, rels, lam4=l4,
                         with_branch=branch)

    def saved(nm):
        return np.load(RDIR / f"{nm}_{TAG}_top30_ids.npy")

    # ------------------------------------------------------------------ reproduction of the paper's settings
    log("features (paper settings)")
    F = feats(pool, anchors0)
    tw = top30(pool, rerank("tear_window", pool.sims, F))
    twd = top30(pool, rerank("tear_window_date", pool.sims, F))
    for nm, lst in (("tear_window", tw), ("tear_window_date", twd)):
        s = saved(nm)
        if not (lst == s).all():
            raise SystemExit(f"features do not reproduce the saved {nm} list ({(lst != s).any(1).sum()} rows differ)")
    dirm, relm = dirrel_masks(pool, slots)
    perm_dr = np.argsort(-dirrel_scores(pool.sims, F, dirm, relm), axis=1, kind="stable")
    dr_ref = top30(pool, perm_dr)
    if not (dr_ref == saved("tear_window_date_dr")).all():
        raise SystemExit("DR scores do not reproduce the saved tear_window_date_dr list")
    log("group completion (paper settings, every question)")
    _res = [gc_one(dr_ref[i], i, anchors0, branch=True) for i in range(Q)]
    gc_ref = np.stack([r[0] for r in _res]).astype(np.int32); cued = np.array([r[1] in ("e1", "e2") for r in _res]); del _res
    if not (gc_ref == saved("kgxc_tear_window_date_dr")).all():
        raise SystemExit("group completion does not reproduce the saved kgxc_tear_window_date_dr list")
    ref_hits = {"TEAR+GC+DR": hits(gc_ref), "TEAR+window": hits(tw)}
    for st, h in ref_hits.items():
        if abs(h.mean() - PAPER_HIT[st]) >= 1e-4:
            raise SystemExit(f"{st}: Hit@1 {h.mean():.5f} is not the paper's {PAPER_HIT[st]}")
    log(f"reproduced: TEAR+GC+DR {ref_hits['TEAR+GC+DR'].mean():.5f}, TEAR+window {ref_hits['TEAR+window'].mean():.5f}")
    ref_lists = {"TEAR+GC+DR": gc_ref, "TEAR+window": tw}
    no_change = np.zeros(Q, bool)

    def gc(dr, anchors, anchor_changed, l4=0.8):
        """Group completion on dr; the paper's row where the input is the paper's (and, for lambda4 != 0.8, the cued head
        does not fire on it)."""
        out = gc_ref.copy()
        redo = ~((dr == dr_ref).all(1) & ~anchor_changed)
        if l4 != 0.8:
            redo |= cued
        for i in np.nonzero(redo)[0]:
            out[i] = gc_one(dr[i], i, anchors, l4)
        return out, int(redo.sum())

    results, store = [], {}

    def record(param, value, setting, lst, extra=None):
        h = hits(lst)
        is_paper = (param in ("lambda3", "lambda4", "lambda3=lambda4") and value == 0.8) or \
                   (param == "theta" and value == 0.5) or (param == "N" and value == 1000)
        if is_paper and not (lst == ref_lists[setting]).all():
            raise SystemExit(f"{param}={value} ({setting}) does not reproduce the paper's list")
        rec = {"parameter": param, "value": value, "setting": setting, "is_paper_value": is_paper, "n": Q,
               "hit1": h.mean(), "hit1_Multiple": h[qlabel == "Multiple"].mean(), "hit1_Single": h[qlabel == "Single"].mean(),
               "top1_changed": int((lst[:, 0] != ref_lists[setting][:, 0]).sum())}
        rec.update(extra or {})
        results.append(rec); store[f"{param}={value}|{setting}"] = h
        log(f"{param}={value} {setting}: Hit@1 {rec['hit1']:.4f} (Multiple {rec['hit1_Multiple']:.4f}, "
            f"Single {rec['hit1_Single']:.4f}); top-1 changed {rec['top1_changed']} " + json.dumps(extra or {}))

    # ------------------------------------------------------------------ lambda3, lambda4
    spot_done = False
    for param in ("lambda3", "lambda4", "lambda3=lambda4"):
        for v in LAMS:
            l3 = v if param in ("lambda3", "lambda3=lambda4") else 0.8
            l4 = v if param in ("lambda4", "lambda3=lambda4") else 0.8
            dr = top30(pool, np.argsort(-dirrel_scores(pool.sims, F, dirm, relm, lam3=l3, lam4=l4), axis=1, kind="stable"))
            lst, n_redo = gc(dr, anchors0, no_change, l4)
            if not spot_done and n_redo and l4 == 0.8:       # the reused rows are what kgx_list returns for them
                same = np.nonzero((dr == dr_ref).all(1))[0]
                chk = np.random.default_rng(1).choice(same, min(500, len(same)), replace=False)
                assert all((gc_one(dr[i], i, anchors0, l4) == lst[i]).all() for i in chk), "GC reuse check failed"
                spot_done = True
            record(param, v, "TEAR+GC+DR", lst, {"lambda3": l3, "lambda4": l4, "gc_recomputed": n_redo})

    # ------------------------------------------------------------------ theta (anchor grounding)
    ekeys = json.loads(EMB_KEYS.read_text()); xemb = np.load(EMB)
    items = [(i, keys[i], anchor_phrase(texts[i])) for i in range(Q)]
    items = [(i, k, p) for i, k, p in items if p]
    assert [k for _, k, _ in items] == ekeys and set(ekeys) == set(anchors0) and len(ekeys) == xemb.shape[0], \
        "anchor phrase keys differ"
    res = AnchorResolver(Fk, ents, rels, np.load(D / "entity_emb.npy"), femb, tau=0.5)
    # sub-pool features equal the full features row by row (build_features treats each question on its own): checked once
    sub_chk = np.random.default_rng(2).choice(Q, 3000, replace=False)

    def subpool(rows):
        p = copy.copy(pool)
        p.qs = [pool.qs[i] for i in rows]; p.ids = pool.ids[rows]; p.sims = pool.sims[rows]
        return p

    Fs = feats(subpool(sub_chk), anchors0)
    for a in ("atc", "tr", "window", "window_date", "tr_date"):
        assert (Fs[a] == F[a][sub_chk]).all(), f"sub-pool features differ ({a})"
    del Fs
    th_rows = []
    for th in THETAS:
        res.tau = th
        anc = {}
        for (i, k, (typ, phrase)), xv in zip(items, xemb):
            lab = slots.get(k, {})
            r = res.resolve(typ, phrase, lab.get("answer_slot"), lab.get("topic_entity"), np.asarray(qemb[i]), xv)
            anc[k] = r
        changed_k = [k for k in anc if any(anc[k].get(f) != anchors0[k].get(f) for f in CORE)]
        if th == 0.5 and changed_k:
            raise SystemExit(f"re-encoded grounding at theta=0.5 differs from anchors.json for {len(changed_k)} questions")
        ch = np.isin(np.array(keys), changed_k)
        st = pd.Series([r["status"] for r in anc.values()]); src = pd.Series([r["anchor_source"] for r in anc.values()])
        info = {"theta": th, "anchored": len(anc), "resolved": int((st == "resolved").sum()),
                "resolved_by_mention": int((src == "mention").sum()), "resolved_by_embedding": int((src == "embedding").sum()),
                "no_anchor_entity": int((st == "no_anchor_entity").sum()), "records_changed_vs_paper": int(ch.sum())}
        th_rows.append(info)
        log(f"theta={th}: " + json.dumps(info))
        Fth = {a: F[a].copy() for a in ("atc", "tr", "window", "window_date", "tr_date")}
        rows = np.nonzero(ch)[0]
        if len(rows):
            Fsub = feats(subpool(rows), anc)
            for a in Fth:
                Fth[a][rows] = Fsub[a]
            del Fsub
        tw_th = top30(pool, rerank("tear_window", pool.sims, Fth))
        dr = top30(pool, np.argsort(-dirrel_scores(pool.sims, Fth, dirm, relm), axis=1, kind="stable"))
        lst, n_redo = gc(dr, anc, ch)
        ex = {"anchor_records_changed": int(ch.sum())}
        record("theta", th, "TEAR+window", tw_th, ex)
        record("theta", th, "TEAR+GC+DR", lst, {**ex, "gc_recomputed": n_redo})
        del Fth
    pd.DataFrame(th_rows).to_csv(OUT / "theta_grounding.csv", index=False)

    # ------------------------------------------------------------------ N (truncated pool)
    for n in NS:
        p = copy.copy(pool)
        p.ids = pool.ids[:, :n]; p.sims = pool.sims[:, :n]; p.N = n
        Fn = F if n == 1000 else feats(p, anchors0)
        tw_n = top30(p, rerank("tear_window", p.sims, Fn))
        dr = top30(p, np.argsort(-dirrel_scores(p.sims, Fn, dirm[:, :n], relm[:, :n]), axis=1, kind="stable"))
        lst, n_redo = gc(dr, anchors0, no_change)
        record("N", n, "TEAR+window", tw_n)
        record("N", n, "TEAR+GC+DR", lst, {"gc_recomputed": n_redo})
        if n != 1000:
            del Fn

    # ------------------------------------------------------------------ tables
    summ = pd.DataFrame(results)
    summ.to_csv(OUT / "summary.csv", index=False)
    pr = []
    for rec in results:
        a = ref_hits[rec["setting"]]; b = store[f"{rec['parameter']}={rec['value']}|{rec['setting']}"]
        d, lo, hi, p, b01, b10 = sig(a, b)
        pr.append({"parameter": rec["parameter"], "value": rec["value"], "setting": rec["setting"], "n": Q,
                   "paper_hit1": a.mean(), "hit1": b.mean(), "diff": d, "ci_lo": lo, "ci_hi": hi, "mcnemar_p": p,
                   "gained": b01, "lost": b10})
    pr = pd.DataFrame(pr); pr.to_csv(OUT / "paired.csv", index=False)
    np.savez_compressed(OUT / "per_question_hits.npz", quid=np.array(keys), **{k: v for k, v in store.items()})
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(summ.round(4).to_string(index=False), flush=True)
    print(pr.round(4).to_string(index=False), flush=True)
    assert "torch" not in sys.modules and "faiss" not in sys.modules
    log("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encode_anchors", action="store_true", help="child process: re-encode the anchor phrases (torch only)")
    a = ap.parse_args()
    encode_anchors() if a.encode_anchors else main()
