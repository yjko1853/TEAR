"""Dev design of the follow-up to the KG lookup (results/prereg_kgx.md): candidate rules, one at a time, on the wider dev
sample (cache/multitq_orig/*_devx*; scripts/39, logs/build_kgx_dev.sh). Criterion: LLM-free exact Hit@1 of the list, counted
as gains / losses against the `kgp_tear_window_date` list of the same question. The test split is not read.

  .venv/bin/python -I scripts/40_kgx_dev_design.py base          -> baseline by type and answer type
  .venv/bin/python -I scripts/40_kgx_dev_design.py <candidate>   -> results/kg_group/kgx_dev_<candidate>.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.data.multitq import stage_query  # noqa: E402
from tear.evaluation.hits import read_answer_from_fact  # noqa: E402
from tear.rerank.kgexec import question_cue  # noqa: E402
from tear.rerank.kgx import KGIndexX, kgp_list  # noqa: E402
from tear.temporal import explicit_period, period_bounds  # noqa: E402
from tear.text import exact_match, normalize  # noqa: E402

D = ROOT / "cache" / "multitq_orig"
TAG = "rule_v2_ground_exact_anydate"


class Dev:
    def __init__(self):
        self.qs = json.load(open(D / "questions_devx.json"))
        self.slots = json.load(open(D / "slots_rule_v2_devx.json")); self.anchors = json.load(open(D / "anchors_devx.json"))
        voc = json.load(open(D / "vocab.json")); self.ents, self.rels, self.tss = voc["entities"], voc["relations"], voc["timestamps"]
        self.e2i = {e: i for i, e in enumerate(self.ents)}; self.r2i = {r: i for i, r in enumerate(self.rels)}
        self.F = np.load(D / "facts.npz")
        self.idx = KGIndexX(self.F["s_id"], self.F["r_id"], self.F["o_id"], self.F["t_days"], len(self.ents), len(self.rels))
        self.femb = np.load(D / "fact_emb.npy", mmap_mode="r"); self.qemb = np.load(D / "q_emb_devx.npy")
        order = json.load(open(D / "rerank_devx" / "question_order.json"))["question_ids"]
        assert [str(q["quid"]) for q in self.qs] == [str(x) for x in order]
        self.base = np.load(D / "rerank_devx" / f"tear_window_date_{TAG}_top30_ids.npy")
        self.pool = np.load(D / "top1000_devx_ids.npy"); self.pool_sc = np.load(D / "top1000_devx_scores.npy")
        self.norm = {}
        for i, e in enumerate(self.ents):
            self.norm.setdefault(normalize(e), []).append(i)
        self.kgp = np.stack([kgp_list(self.base[i], i, stage_query(q), self.slots.get(str(q["quid"])), self.anchors.get(str(q["quid"])),
                                      self.idx, self.femb, self.qemb, self.e2i, self.r2i, self.F) for i, q in enumerate(self.qs)])

    def slot(self, i):
        return self.slots.get(str(self.qs[i]["quid"]), {}).get("answer_slot", "subject")

    def hit(self, i, fid):
        q = self.qs[i]
        return bool(exact_match(read_answer_from_fact(self.slot(i), int(fid), self.F, self.ents, self.tss, stage_query(q)), q["answers"]))

    def gold_entities(self, i):
        return {j for a in self.qs[i]["answers"] for j in self.norm.get(normalize(a), [])}


def summarize(dev, name, new_top1, mask=None, extra=None):
    """Rows by qtype x answer type: n, applicable (mask), kgp hits, new hits, gains, losses."""
    rows = []
    keys = sorted({(q["qtype"], q["answer_type"]) for q in dev.qs}) + [("ALL", "")]
    for qt, at in keys:
        sel = [i for i, q in enumerate(dev.qs) if (qt == "ALL" or (q["qtype"] == qt and q["answer_type"] == at))]
        a = np.array([dev.hit(i, dev.kgp[i, 0]) for i in sel]); b = np.array([dev.hit(i, new_top1[i]) if new_top1[i] >= 0 else dev.hit(i, dev.kgp[i, 0]) for i in sel])
        ch = np.array([new_top1[i] >= 0 and new_top1[i] != dev.kgp[i, 0] for i in sel])
        rows.append({"candidate": name, "qtype": qt, "answer_type": at, "n": len(sel), "changed_top1": int(ch.sum()), "kgp_hits": int(a.sum()),
                     "new_hits": int(b.sum()), "gains": int((~a & b).sum()), "losses": int((a & ~b).sum()),
                     "hit1_kgp": a.mean(), "hit1_new": b.mean(), **(extra or {})})
    return pd.DataFrame(rows)


def base_table(dev):
    rows = []
    for qt, at in sorted({(q["qtype"], q["answer_type"]) for q in dev.qs}):
        sel = [i for i, q in enumerate(dev.qs) if q["qtype"] == qt and q["answer_type"] == at]
        h = np.mean([dev.hit(i, dev.kgp[i, 0]) for i in sel]); hb = np.mean([dev.hit(i, dev.base[i, 0]) for i in sel])
        cov = np.mean([bool(dev.gold_entities(i) & {int(dev.idx.answer_entity(dev.slot(i), np.array([f]))[0]) for f in dev.kgp[i, :15]})
                       if at == "entity" else np.nan for i in sel])
        rows.append({"qtype": qt, "answer_type": at, "n": len(sel), "hit1_tear_window_date": hb, "hit1_kgp": h, "entity_coverage15_kgp": cov})
    t = pd.DataFrame(rows); print(t.round(3).to_string(index=False)); return t


# ----------------------------------------------------------------------------------------------- candidates
def _stated(dev, i):
    """(slot, topic id, lo, hi) of a question with a stated period, no cue and no grounded anchor; else None."""
    q = dev.qs[i]; text = stage_query(q); k = str(q["quid"]); a = dev.anchors.get(k)
    slot = dev.slot(i); topic = (dev.slots.get(k) or {}).get("topic_entity")
    sp = explicit_period(text)
    if sp is None or slot not in ("subject", "object") or topic not in dev.e2i or question_cue(text) is not None:
        return None
    if a and a.get("type") in ("after", "before", "day", "month", "year"):
        return None
    lo, hi = period_bounds(sp[1], sp[0])
    return slot, dev.e2i[topic], lo, hi


def _e1(dev, mode):
    """Equal questions with a stated period: KG facts of the period with the topic opposite the answer slot join the pool.
    mode 'hard': only those facts, ordered by similarity; 'union': those and the facts of the kgp list that lie in the period,
    similarity x 0.8 for a fact whose answer-slot entity is the topic (the ATC factor of the main setting)."""
    new = np.full(len(dev.qs), -1)
    st = {"applicable": 0, "gold_in_kg": 0, "gold_in_list": 0}
    for i, q in enumerate(dev.qs):
        inp = _stated(dev, i)
        if inp is None:
            continue
        slot, topic, lo, hi = inp
        cand = dev.idx.facts_with(slot, topic, lo, hi)
        if len(cand) == 0:
            continue
        st["applicable"] += 1
        gold = dev.gold_entities(i)
        st["gold_in_kg"] += bool(gold & set(dev.idx.answer_entity(slot, cand).tolist()))
        lst = [int(f) for f in dev.kgp[i, :30] if lo <= dev.idx.td[f] <= hi]
        st["gold_in_list"] += bool(gold & set(dev.idx.answer_entity(slot, np.array(lst, np.int64)).tolist())) if lst else 0
        U = np.unique(np.concatenate([cand, np.array(lst, np.int64)])) if mode == "union" else cand
        sc = np.asarray(dev.femb[U] @ dev.qemb[i], np.float64)
        pen = dev.idx.answer_entity(slot, U) == topic
        sc = np.where(pen, 0.8 * sc, sc)
        new[i] = int(U[np.lexsort((U, -sc))[0]])
    print(mode, st)
    return summarize(dev, "E1 " + mode, new)


def e1_hard(dev):
    return _e1(dev, "hard")


def e1_union(dev):
    return _e1(dev, "union")


def _cue_only(dev, i):
    """A question with a first / last cue and neither a stated period nor a grounded anchor: its cue, else None."""
    q = dev.qs[i]; text = stage_query(q); a = dev.anchors.get(str(q["quid"]))
    cue = question_cue(text)
    if cue is None or explicit_period(text) is not None or (a and a.get("type") in ("after", "before", "day", "month", "year")):
        return None
    return cue


def f1_entity(dev):
    """first / last without any date, entity answer: the group of the top-ranked fact's relation and the topic entity, whole
    history; first / last by date, ties by similarity."""
    from tear.rerank.kgexec import lookup_window
    new = np.full(len(dev.qs), -1); n = 0
    for i, q in enumerate(dev.qs):
        cue = _cue_only(dev, i); slot = dev.slot(i); topic = (dev.slots.get(str(q["quid"])) or {}).get("topic_entity")
        if cue is None or slot not in ("subject", "object") or topic not in dev.e2i:
            continue
        sims = lambda f, i=i: (dev.femb[np.asarray(f)] @ dev.qemb[i]) if len(f) else np.zeros(0)
        h = lookup_window(dev.idx, slot, dev.e2i[topic], int(dev.F["r_id"][dev.kgp[i, 0]]), -10**9, 10**9, cue, sims=sims)
        if len(h):
            new[i] = int(h[0]); n += 1
    print("f1_entity applicable", n)
    return summarize(dev, "F1 entity (relation of the top-1 fact)", new)


def f1_time(dev):
    """first / last without any date, time answer: the facts that share the top-ranked fact's subject, relation and object;
    the earliest / latest of them answers."""
    new = np.full(len(dev.qs), -1); n = 0
    for i, q in enumerate(dev.qs):
        cue = _cue_only(dev, i)
        if cue is None or dev.slot(i) != "timestamp":
            continue
        f0 = int(dev.kgp[i, 0]); s0, r0, o0 = int(dev.F["s_id"][f0]), int(dev.F["r_id"][f0]), int(dev.F["o_id"][f0])
        g = dev.idx.group("object", s0, r0); g = g[dev.idx.o[g] == o0]
        if len(g) == 0:
            continue
        d = dev.idx.td[g]; pick = g[np.argmin(d) if cue == "first" else np.argmax(d)]
        n += 1
        if dev.idx.td[pick] != dev.idx.td[f0]:
            new[i] = int(pick)
    print("f1_time applicable", n)
    return summarize(dev, "F1 time (group of the top-1 fact's triple)", new)


def _ties(dev, key):
    """Anchored after / before questions whose lookup has several facts at the extreme date: choose by `key` instead of the
    similarity ('fact id ascending / descending' = order in the KG file; 'rank in the main list' = the list kgp is built on)."""
    from tear.rerank.kgexec import lookup, resolve_inputs
    new = np.full(len(dev.qs), -1); n = 0
    for i, q in enumerate(dev.qs):
        k = str(q["quid"]); inp = resolve_inputs(dev.slots.get(k), dev.anchors.get(k), dev.e2i, dev.r2i)
        if inp is None:
            continue
        sl, topic, rel, anc, day, op = inp
        sims = lambda f, i=i: (dev.femb[np.asarray(f)] @ dev.qemb[i]) if len(f) else np.zeros(0)
        h = lookup(dev.idx, sl, topic, rel, anc, day, op, question_cue(stage_query(q)), sims=sims)
        if len(h) > 1:
            n += 1
            new[i] = int(np.min(h)) if key == "asc" else int(np.max(h))
    print("ties", key, n)
    return summarize(dev, "T1 ties by fact id " + key, new)


def t1_asc(dev):
    return _ties(dev, "asc")


def t1_desc(dev):
    return _ties(dev, "desc")


def _kgx(dev, label, **flags):
    from tear.rerank.kgx import kgx_list
    lists = np.stack([kgx_list(dev.base[i], i, stage_query(q), dev.slots.get(str(q["quid"])), dev.anchors.get(str(q["quid"])), dev.idx,
                               dev.femb, dev.qemb, dev.e2i, dev.r2i, dev.F, **flags) for i, q in enumerate(dev.qs)])
    new = np.where((lists[:, 0] != dev.kgp[:, 0]), lists[:, 0], -1)
    return summarize(dev, label, new)


def combined_all(dev):
    return _kgx(dev, "kgx = kgp + ties + E1 + E2 + F1")


def combined_noties(dev):
    return _kgx(dev, "kgx0 = kgp + E1 + E2 + F1 (no tie rule)", ties=False)


def only_ties(dev):
    return _kgx(dev, "kgp + ties", e1=False, f1=False)


def only_e1(dev):
    return _kgx(dev, "kgp + E1", ties=False, f1=False)


def only_f1(dev):
    return _kgx(dev, "kgp + F1", ties=False, e1=False)


def ties_f1(dev):
    return _kgx(dev, "kgp + ties + F1", e1=False)


def e2_before_after(dev):
    """Questions whose constraint is an explicit before / after date and that have no grounded anchor: the KG facts that satisfy
    the date condition and have the topic opposite the answer slot (any relation) join the candidates; the k most similar first."""
    from tear.rerank.kgx import period_supplement_head
    from tear.temporal import target_days
    new = np.full(len(dev.qs), -1); n = 0
    for i, q in enumerate(dev.qs):
        text = stage_query(q); k = str(q["quid"]); a = dev.anchors.get(k)
        td = target_days(text, "any", "v2")
        slot = dev.slot(i); topic = (dev.slots.get(k) or {}).get("topic_entity")
        if not td or (a and a.get("type") in ("after", "before", "day", "month", "year")) or slot not in ("subject", "object") or topic not in dev.e2i:
            continue
        lo = max([d + 1 for t, d in td if t == "after"], default=-10**9); hi = min([d - 1 for t, d in td if t == "before"], default=10**9)
        h = period_supplement_head(dev.idx, dev.femb, dev.qemb[i], slot, dev.e2i[topic], lo, hi)
        if len(h):
            n += 1; new[i] = int(h[0])
    print("e2 applicable", n)
    return summarize(dev, "E2 explicit before / after date", new)


def _e1_rel(dev, mode):
    """E1 with the relation taken from the list kgp is built on: candidates of the relation of its top-ranked fact first
    ('top1'), or of the most frequent relation among its top 5 facts of the period ('vote5'); similarity within."""
    new = np.full(len(dev.qs), -1)
    for i, q in enumerate(dev.qs):
        inp = _stated(dev, i)
        if inp is None:
            continue
        slot, topic, lo, hi = inp
        cand = dev.idx.facts_with(slot, topic, lo, hi)
        if len(cand) == 0:
            continue
        lst = [int(f) for f in dev.kgp[i, :30] if lo <= dev.idx.td[f] <= hi]
        rels = [int(dev.idx.r[f]) for f in (lst[:1] if mode == "top1" else lst[:5])]
        sc = np.asarray(dev.femb[cand] @ dev.qemb[i], np.float64)
        if rels:
            r0 = max(set(rels), key=rels.count)
            sc = sc + np.where(dev.idx.r[cand] == r0, 1.0, 0.0)
        new[i] = int(cand[np.lexsort((cand, -sc))[0]])
    return summarize(dev, "E1 relation of the list: " + mode, new)


def e1_rel_top1(dev):
    return _e1_rel(dev, "top1")


def e1_rel_vote5(dev):
    return _e1_rel(dev, "vote5")


def main():
    dev = Dev()
    which = sys.argv[1] if len(sys.argv) > 1 else "base"
    if which == "base":
        base_table(dev)
        return
    out = globals()[which](dev)
    out.to_csv(ROOT / "results" / "kg_group" / f"kgx_dev_{which}.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
