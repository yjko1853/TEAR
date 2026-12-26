"""Follow-up to the KG lookup (results/prereg_kgx.md): candidates that the dense pool misses are fetched from the KG when the
constraint is a concrete period or a named entity pair. New functions only; tear/rerank/kgexec.py and its outputs are untouched.

kgp_list        the list of `kgp_*` (main lookup plus the two period variants) for one question, reproduced here so that a
                follow-up rule is applied on top of exactly the same list
KGIndexX        KGIndex plus the facts that contain an entity on a given side, by date
period_supplement  a period question (stated day / month / year) with an entity answer: every KG fact of the period that has the
                topic entity opposite the answer slot, whatever its relation, joins the candidates of the pool; the facts are
                ordered by the similarity of the question and the fact, with the ATC factor for a fact whose answer-slot
                entity is the topic itself
"""
from __future__ import annotations

import numpy as np

from ..temporal import explicit_period, period_bounds, target_days
from .kgexec import KGIndex, apply_lookup, lookup, lookup_window, question_cue, resolve_inputs, resolve_period_anchor, \
    resolve_stated_period


class KGIndexX(KGIndex):
    """KGIndex plus, for an entity, its facts as subject or as object sorted by date."""

    def __init__(self, s, r, o, t_days, n_ent: int, n_rel: int):
        super().__init__(s, r, o, t_days, n_ent, n_rel)
        self._o_order = np.lexsort((self.td, self.o)); self._o_sorted = self.o[self._o_order]
        self._s_order = np.lexsort((self.td, self.s)); self._s_sorted = self.s[self._s_order]

    def facts_with(self, slot: str, topic: int, lo: int, hi: int) -> np.ndarray:
        """Facts with the topic entity opposite the answer slot (subject answer -> topic is the object) dated in [lo, hi]."""
        if slot == "subject":
            srt, order = self._o_sorted, self._o_order
        elif slot == "object":
            srt, order = self._s_sorted, self._s_order
        else:
            return np.zeros(0, np.int64)
        a, b = np.searchsorted(srt, topic, "left"), np.searchsorted(srt, topic, "right")
        ids = order[a:b]
        d = self.td[ids]
        return ids[(d >= lo) & (d <= hi)]


def kgp_list(base_row, i, q_text, slot_rec, anchor_rec, idx, femb, qemb, e2i, r2i, F, k: int = 30):
    """The `kgp_*` list of one question on top of base_row (the logic of scripts/36_kg_group_eval.py)."""
    sims = lambda f: (femb[np.asarray(f)] @ np.asarray(qemb[i])) if len(f) else np.zeros(0)
    cue = question_cue(q_text)
    inp = resolve_inputs(slot_rec, anchor_rec, e2i, r2i)
    if inp is not None:
        sl, topic, rel, anc, day, op = inp
        h = lookup(idx, sl, topic, rel, anc, day, op, cue, sims=sims, tie_break="similarity", no_cue_order="nearest",
                   exclude_anchor=True)
        if len(h):
            return apply_lookup(base_row, h, k=k)
    pa = resolve_period_anchor(slot_rec, anchor_rec, e2i, r2i)
    if pa is not None:
        sl, topic, rel, anc, lo, hi = pa
        h = lookup_window(idx, sl, topic, rel, lo, hi, cue, anchor=anc, sims=sims)
        if len(h):
            return apply_lookup(base_row, h, k=k)
    st = resolve_stated_period(slot_rec, anchor_rec, q_text, e2i)
    if st is not None:
        sl, topic, lo, hi, cue_ = st
        h = lookup_window(idx, sl, topic, int(F["r_id"][base_row[0]]), lo, hi, cue_, sims=sims)
        if len(h):
            return apply_lookup(base_row, h, k=k)
    return np.asarray(base_row[:k], np.int32)


def order_ties(head, first_like: bool) -> np.ndarray:
    """Facts that share the extreme date, in the order of the KG file: the first listed for first / after, the last listed for
    last / before (the KG is read as a sequence ordered by date and then by its own listing order)."""
    h = np.sort(np.asarray(head, np.int64))
    return h if first_like else h[::-1]


def period_supplement_head(idx, femb, qvec, slot: str, topic: int, lo: int, hi: int, k: int = 15) -> np.ndarray:
    """E1: every KG fact in [lo, hi] that has the topic entity opposite the answer slot (any relation), the k most similar to
    the question first. Empty when the topic has no fact in the period."""
    cand = idx.facts_with(slot, topic, lo, hi)
    if len(cand) == 0:
        return cand
    sc = np.asarray(femb[cand] @ np.asarray(qvec), np.float64)
    return cand[np.lexsort((cand, -sc))][:k]


def kgx_list(base_row, i, q_text, slot_rec, anchor_rec, idx, femb, qemb, e2i, r2i, F, k: int = 30,
             ties: bool = True, e1: bool = True, e2: bool = True, f1: bool = True):
    """The `kgx_*` list of one question: the `kgp_*` list with (ties) the KG-order tie rule for the extreme-date facts of the
    lookup, (e1) the date supplement for a question with a stated period, no cue and an entity answer, (e2) the same for an
    explicit before / after date without a grounded anchor, and (f1) the lookup over the whole history for a first / last
    question without a date, relation of the top-ranked fact, entity answer."""
    sims = lambda f: (femb[np.asarray(f)] @ np.asarray(qemb[i])) if len(f) else np.zeros(0)
    cue = question_cue(q_text)
    inp = resolve_inputs(slot_rec, anchor_rec, e2i, r2i)
    if inp is not None:
        sl, topic, rel, anc, day, op = inp
        h = lookup(idx, sl, topic, rel, anc, day, op, cue, sims=sims, tie_break="similarity", no_cue_order="nearest", exclude_anchor=True)
        if len(h):
            if ties and len(h) > 1:
                h = order_ties(h, cue == "first" or (cue is None and op == "after"))
            return apply_lookup(base_row, h, k=k)
    pa = resolve_period_anchor(slot_rec, anchor_rec, e2i, r2i)
    if pa is not None:
        sl, topic, rel, anc, lo, hi = pa
        h = lookup_window(idx, sl, topic, rel, lo, hi, cue, anchor=anc, sims=sims)
        if len(h):
            if ties and cue is not None and len(h) > 1:
                h = order_ties(h, cue == "first")
            return apply_lookup(base_row, h, k=k)
    st = resolve_stated_period(slot_rec, anchor_rec, q_text, e2i)
    if st is not None:
        sl, topic, lo, hi, cue_ = st
        h = lookup_window(idx, sl, topic, int(F["r_id"][base_row[0]]), lo, hi, cue_, sims=sims)
        if len(h):
            if ties and len(h) > 1:
                h = order_ties(h, cue_ == "first")
            return apply_lookup(base_row, h, k=k)
    a = anchor_rec or {}
    if a.get("type") not in ("after", "before", "day", "month", "year"):
        slot = (slot_rec or {}).get("answer_slot"); topic = (slot_rec or {}).get("topic_entity")
        if slot in ("subject", "object") and topic in e2i:
            sp = explicit_period(q_text)
            if e1 and cue is None and sp is not None:
                lo, hi = period_bounds(sp[1], sp[0])
                h = period_supplement_head(idx, femb, qemb[i], slot, e2i[topic], lo, hi)
                if len(h):
                    return apply_lookup(base_row, h, k=k)
            td = target_days(q_text, "any", "v2")
            if e2 and cue is None and sp is None and td:
                lo = max([d + 1 for t, d in td if t == "after"], default=-10**9)
                hi = min([d - 1 for t, d in td if t == "before"], default=10**9)
                h = period_supplement_head(idx, femb, qemb[i], slot, e2i[topic], lo, hi)
                if len(h):
                    return apply_lookup(base_row, h, k=k)
            if f1 and cue is not None and sp is None:
                h = lookup_window(idx, slot, e2i[topic], int(F["r_id"][base_row[0]]), -10**9, 10**9, cue, sims=sims)
                if len(h):
                    if ties and len(h) > 1:
                        h = order_ties(h, cue == "first")
                    return apply_lookup(base_row, h, k=k)
    return np.asarray(base_row[:k], np.int32)
