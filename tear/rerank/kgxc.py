"""Relation cues of DR in the date supplement of group completion (follow-up `kgxc`, results/prereg_gc_cues.md; designed on the
MultiTQ dev split only, 2026-12-25). New module; tear/rerank/kgx.py, kgexec.py, dirrel.py and their saved lists are untouched.

Group completion (kgx_list(..., ties=False), the lists `kgx0_*`) puts at the head of the list, for a question with a stated
period (e1) or an explicit before / after date (e2), no cue, no grounded anchor and an entity answer, the 15 KG facts of the date
that have the topic entity opposite the answer slot, ordered by question-fact similarity alone (period_supplement_head). The
relation-cue penalty of DR (x lambda4 on a relation that does not fit the question's event words, tear.rerank.dirrel) acts on
the pool scores only, so it never reaches these facts. Here the supplement orders its facts by similarity x lambda4 for such a
relation, as the pool scores are; the facts, the head size and every other branch are those of kgx_list. With lam4 = 1 the list
is kgx_list(..., ties=False) exactly.
"""
from __future__ import annotations

import numpy as np

from ..temporal import explicit_period, period_bounds, target_days
from .dirrel import relation_mask
from .kgexec import apply_lookup, lookup, lookup_window, question_cue, resolve_inputs, resolve_period_anchor, \
    resolve_stated_period


def cued_supplement_head(idx, femb, qvec, slot: str, topic: int, lo: int, hi: int, q_text: str, rels, lam4: float,
                         k: int = 15) -> np.ndarray:
    """period_supplement_head (tear.rerank.kgx) with the relation-cue factor of DR on the question-fact similarity."""
    cand = idx.facts_with(slot, topic, lo, hi)
    if len(cand) == 0:
        return cand
    sc = np.asarray(femb[cand] @ np.asarray(qvec), np.float64)
    if lam4 != 1.0:
        sc = sc * np.where(relation_mask(q_text, idx.r[cand], rels), lam4, 1.0)
    return cand[np.lexsort((cand, -sc))][:k]


def kgxc_list(base_row, i, q_text, slot_rec, anchor_rec, idx, femb, qemb, e2i, r2i, F, rels, lam4: float = 0.8, k: int = 30,
              with_branch: bool = False):
    """kgx_list(..., ties=False) with the cued supplement head in branches e1 and e2; optionally returns the branch that fired
    (anchor, anchor_period, stated_period, e1, e2, f1, none)."""
    def ret(L, b):
        return (L, b) if with_branch else L
    sims = lambda f: (femb[np.asarray(f)] @ np.asarray(qemb[i])) if len(f) else np.zeros(0)
    cue = question_cue(q_text)
    inp = resolve_inputs(slot_rec, anchor_rec, e2i, r2i)
    if inp is not None:
        sl, topic, rel, anc, day, op = inp
        h = lookup(idx, sl, topic, rel, anc, day, op, cue, sims=sims, tie_break="similarity", no_cue_order="nearest", exclude_anchor=True)
        if len(h):
            return ret(apply_lookup(base_row, h, k=k), "anchor")
    pa = resolve_period_anchor(slot_rec, anchor_rec, e2i, r2i)
    if pa is not None:
        sl, topic, rel, anc, lo, hi = pa
        h = lookup_window(idx, sl, topic, rel, lo, hi, cue, anchor=anc, sims=sims)
        if len(h):
            return ret(apply_lookup(base_row, h, k=k), "anchor_period")
    st = resolve_stated_period(slot_rec, anchor_rec, q_text, e2i)
    if st is not None:
        sl, topic, lo, hi, cue_ = st
        h = lookup_window(idx, sl, topic, int(F["r_id"][base_row[0]]), lo, hi, cue_, sims=sims)
        if len(h):
            return ret(apply_lookup(base_row, h, k=k), "stated_period")
    a = anchor_rec or {}
    if a.get("type") not in ("after", "before", "day", "month", "year"):
        slot = (slot_rec or {}).get("answer_slot"); topic = (slot_rec or {}).get("topic_entity")
        if slot in ("subject", "object") and topic in e2i:
            sp = explicit_period(q_text)
            if cue is None and sp is not None:
                lo, hi = period_bounds(sp[1], sp[0])
                h = cued_supplement_head(idx, femb, qemb[i], slot, e2i[topic], lo, hi, q_text, rels, lam4)
                if len(h):
                    return ret(apply_lookup(base_row, h, k=k), "e1")
            td = target_days(q_text, "any", "v2")
            if cue is None and sp is None and td:
                lo = max([d + 1 for t, d in td if t == "after"], default=-10**9)
                hi = min([d - 1 for t, d in td if t == "before"], default=10**9)
                h = cued_supplement_head(idx, femb, qemb[i], slot, e2i[topic], lo, hi, q_text, rels, lam4)
                if len(h):
                    return ret(apply_lookup(base_row, h, k=k), "e2")
            if cue is not None and sp is None:
                h = lookup_window(idx, slot, e2i[topic], int(F["r_id"][base_row[0]]), -10**9, 10**9, cue, sims=sims)
                if len(h):
                    return ret(apply_lookup(base_row, h, k=k), "f1")
    return ret(np.asarray(base_row[:k], np.int32), "none")
