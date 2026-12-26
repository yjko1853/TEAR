"""KG lookup of event-anchored before/after constraints (post-hoc extension, results/prereg_kg_group.md).

Anchor grounding (tear.labeling.anchor) already finds, for a question such as 'After X, who was the first to visit
Iraq?', the reference event: its relation r, the anchor entity X, the anchor date and whether the constraint is
'after' or 'before'. TR then looks for the earliest or latest valid occurrence among the 1000 facts of the dense pool.
Here the facts of the group are taken from the KG itself: every fact with the same relation and the topic entity on
the side opposite to the answer slot ((?, r, topic) for a subject answer, (topic, r, ?) for an object answer), minus the
anchor's own facts and minus the facts that violate the date condition. For a question with a first / last cue the
facts at the earliest / latest date head the list; for a question without one (before_after) the facts nearest to the
anchor date do. The lookup list replaces nothing but the head of the reranked list: the other candidates keep their
order behind it, and a question whose lookup is empty or not applicable keeps its list unchanged.

Only the question's own annotations enter: the slot label and topic entity (rule labels), the grounded reference event
and the cue words of the text. The gold answer is used by the evaluation only.
"""
from __future__ import annotations

import numpy as np

from ..temporal import date_to_days, explicit_period, extract_temporal_cue, period_bounds

TIE_BREAKS = ("entity_id", "similarity")
NO_CUE_ORDERS = ("nearest", "similarity")


class KGIndex:
    """Fact ids by (relation, object) and by (subject, relation) over the whole KG (arrays s, r, o, t_days)."""

    def __init__(self, s, r, o, t_days, n_ent: int, n_rel: int):
        self.s, self.r, self.o = np.asarray(s), np.asarray(r), np.asarray(o)
        self.td = np.asarray(t_days).astype(np.int64)
        self.E, self.R = n_ent, n_rel
        self._ro = self.r.astype(np.int64) * n_ent + self.o
        self._sr = self.s.astype(np.int64) * n_rel + self.r
        self._ro_order = np.argsort(self._ro, kind="stable"); self._ro_sorted = self._ro[self._ro_order]
        self._sr_order = np.argsort(self._sr, kind="stable"); self._sr_sorted = self._sr[self._sr_order]

    def group(self, slot: str, topic: int, rel: int) -> np.ndarray:
        """Fact ids with relation rel and the topic entity opposite the answer slot (empty for other slots)."""
        if slot == "subject":
            key, srt, order = rel * self.E + topic, self._ro_sorted, self._ro_order
        elif slot == "object":
            key, srt, order = topic * self.R + rel, self._sr_sorted, self._sr_order
        else:
            return np.zeros(0, np.int64)
        lo, hi = np.searchsorted(srt, key, "left"), np.searchsorted(srt, key, "right")
        return order[lo:hi]

    def answer_entity(self, slot: str, fids: np.ndarray) -> np.ndarray:
        return self.s[fids] if slot == "subject" else self.o[fids]


def lookup(index: KGIndex, slot: str, topic: int, rel: int, anchor: int, anchor_day: int, op: str, cue: str | None,
           tie_break: str = "entity_id", sims=None, no_cue_order: str = "nearest", exclude_anchor: bool = True) -> np.ndarray:
    """Ordered fact ids of the lookup (head of the list), possibly empty.

    op: 'after' | 'before'; cue: 'first' | 'last' | None (decided from the question's cue words).
    first / last: the facts at the earliest / latest valid date; no cue: the facts at the date nearest to the anchor
    (the earliest after it, the latest before it) with no_cue_order 'nearest', or all valid facts by similarity.
    Ties on the same date are ordered by tie_break: 'entity_id' (answer entity id, then fact id) or 'similarity'
    (sims[f], higher first, then answer entity id). sims: callable fact ids -> similarities, needed for 'similarity'.
    """
    g = index.group(slot, topic, rel)
    if len(g) == 0:
        return g
    d = index.td[g]
    keep = d > anchor_day if op == "after" else d < anchor_day
    if exclude_anchor:
        keep &= index.answer_entity(slot, g) != anchor
    g, d = g[keep], d[keep]
    if len(g) == 0:
        return g
    ent = index.answer_entity(slot, g)
    if cue is None and no_cue_order == "similarity":
        sim = np.asarray(sims(g), np.float64)
        return g[np.lexsort((g, ent, -sim))]
    earliest = (cue == "first") or (cue is None and op == "after")
    ext = d.min() if earliest else d.max()
    sel = d == ext
    g, ent = g[sel], ent[sel]
    if tie_break == "similarity":
        sim = np.asarray(sims(g), np.float64)
        return g[np.lexsort((g, ent, -sim))]
    return g[np.lexsort((g, ent))]


def lookup_window(index: KGIndex, slot: str, topic: int, rel: int, lo: int, hi: int, cue: str | None, anchor: int | None = None,
                  tie_break: str = "similarity", sims=None) -> np.ndarray:
    """Variant for period constraints (a stated or anchored day / month / year, or no date at all): the facts of the group
    inside [lo, hi] (days, inclusive), minus the anchor entity's; first / last cue -> the facts at the earliest / latest date
    in the period, no cue -> all of them by similarity. Ties are ordered as in `lookup`. Not part of the main rule."""
    g = index.group(slot, topic, rel)
    if len(g) == 0:
        return g
    d = index.td[g]
    keep = (d >= lo) & (d <= hi)
    if anchor is not None:
        keep &= index.answer_entity(slot, g) != anchor
    g, d = g[keep], d[keep]
    if len(g) == 0:
        return g
    ent = index.answer_entity(slot, g)
    if cue is not None:
        sel = d == (d.min() if cue == "first" else d.max())
        g, ent = g[sel], ent[sel]
    if tie_break == "similarity" or cue is None:
        sim = np.asarray(sims(g), np.float64)
        return g[np.lexsort((g, ent, -sim))]
    return g[np.lexsort((g, ent))]


def question_cue(text: str) -> str | None:
    """'first' / 'last' from the cue words of the question text (as TR reads them); None without either."""
    cues = extract_temporal_cue(text)
    if "first" in cues and "last" not in cues:
        return "first"
    if "last" in cues and "first" not in cues:
        return "last"
    return None


def apply_lookup(base_ids, head_ids, k: int = 30) -> np.ndarray:
    """The lookup head, then the base list in its order without the facts already placed, cut at k."""
    head = [int(x) for x in head_ids][:k]
    seen = set(head)
    out = head + [int(x) for x in base_ids if int(x) not in seen]
    return np.asarray(out[:k], np.int32)


def resolve_inputs(slot_rec: dict, anchor_rec: dict | None, e2i: dict, r2i: dict):
    """(slot, topic id, relation id, anchor id, anchor day, op) when the lookup is applicable, else None.

    Applicable: a resolved event anchor of type after / before, a predicted answer slot that is the subject or the object
    (not the timestamp), and a topic entity, a relation, an anchor entity and a date that exist in the KG."""
    a = anchor_rec
    if not a or a.get("status") != "resolved" or a.get("type") not in ("after", "before"):
        return None
    slot = (slot_rec or {}).get("answer_slot")
    topic = (slot_rec or {}).get("topic_entity")
    if slot not in ("subject", "object") or topic not in e2i:
        return None
    if a.get("relation") not in r2i or a.get("anchor") not in e2i:
        return None
    day = date_to_days(a.get("date") or "")
    if day is None:
        return None
    return slot, e2i[topic], r2i[a["relation"]], e2i[a["anchor"]], day, a["type"]


def resolve_period_anchor(slot_rec: dict, anchor_rec: dict | None, e2i: dict, r2i: dict):
    """(slot, topic id, relation id, anchor id, lo, hi) for a same-period anchor ('in the same month as X'), else None.
    The period is the day / month / year of the grounded reference date; the relation is the reference event's."""
    a = anchor_rec
    if not a or a.get("status") != "resolved" or a.get("type") not in ("day", "month", "year"):
        return None
    slot = (slot_rec or {}).get("answer_slot"); topic = (slot_rec or {}).get("topic_entity")
    if slot not in ("subject", "object") or topic not in e2i or a.get("relation") not in r2i or a.get("anchor") not in e2i:
        return None
    day = date_to_days(a.get("date") or "")
    if day is None:
        return None
    lo, hi = period_bounds(day, a["type"])
    return slot, e2i[topic], r2i[a["relation"]], e2i[a["anchor"]], lo, hi


def resolve_stated_period(slot_rec: dict, anchor_rec: dict | None, text: str, e2i: dict):
    """(slot, topic id, lo, hi, cue) for a question with a first / last cue and a period stated after 'in' / 'on' and no
    grounded anchor, else None. The relation is not given by the question's date: the caller takes it from the
    top-ranked fact of the list the lookup is put on."""
    if anchor_rec and anchor_rec.get("type") in ("after", "before", "day", "month", "year"):
        return None
    cue = question_cue(text); sp = explicit_period(text)
    slot = (slot_rec or {}).get("answer_slot"); topic = (slot_rec or {}).get("topic_entity")
    if cue is None or sp is None or slot not in ("subject", "object") or topic not in e2i:
        return None
    lo, hi = period_bounds(sp[1], sp[0])
    return slot, e2i[topic], lo, hi, cue
