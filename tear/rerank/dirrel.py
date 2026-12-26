"""Role-direction and relation-cue penalties (follow-up, 2026-12-20; designed on the MultiTQ dev questions only).

ATC removes candidates whose answer-slot value is the question's own entity, but a question with a date answer has no
entity slot, and no TEAR step reads the kind of event a question asks about. Error analysis of the date-answer questions
(results/time_err_dev/) found two causes behind most wrong top-ranked facts: the event between the right two entities with
their roles reversed ("When did Japan last express its intention to meet Xi Jinping?" -> Xi Jinping | Express intent to meet
or negotiate | Japan), and an event of another kind between the right entities (Make statement for "made optimistic
comments", Engage in diplomatic cooperation for "wanted to engage in diplomatic cooperation"). Two masks address them; both
are applied as the other TEAR penalties are, score x lambda (0.8, the value of lambda1 and lambda2):

  direction_mask  date-answer questions (slot = timestamp). The entity named first in the main clause is the actor (the KG
                  subject) unless the clause is passive ('was X investigated by Y', 'made by Y'); a candidate whose object
                  is named before its subject (active) or after it (passive) has the roles reversed. A candidate gets no
                  decision unless the clause names both of its entities as separate participants.
  relation_mask   every question. A word in the main clause that names a kind of event (intention, optimistic / negative
                  comment, visit, hosting, appeal, criticism, accusation, praise, threat, negotiation, conventional /
                  unconventional force, telephone, consultation, signing, investigation, arrest, statement) restricts the
                  relation to the ICEWS relations whose name says the same (CUES); a candidate whose relation fits none
                  of the cue's relations is penalised.
"""
from __future__ import annotations

import re

import numpy as np

from ..labeling.rules import TRAIL, TRAIL_ENT, _norm, _sing, main_clause

# --------------------------------------------------------------------------- direction
STOP = {"the", "of", "and", "a", "an", "for", "in", "on", "to", "with", "by", "at", "from", "or", "s"}
PASSIVE = re.compile(r"\b(was|were|is|are|been|being)\b[^?]*\b(\w+ed|made|done|given|taken|seen|held|issued|sent|"
                     r"visited|praised|criticised|criticized|accused|threatened|condemned|investigated|"
                     r"attacked|blamed|requested|asked|hosted|supported)\b\s+by\b", re.I)
PASSIVE_NOUN = re.compile(r"\b(made|issued|expressed|given|sent|carried out|conducted|lodged)\s+by\b", re.I)


def clause(q: str) -> str:
    """The main clause without leading and trailing constraint clauses (as for the topic entity, tear.labeling.rules)."""
    return TRAIL_ENT.sub("", TRAIL.sub("", main_clause(q)))


def clause_words(q: str):
    m = clause(q)
    return [_sing(w) for w in _norm(m).split()], m


def is_passive(clause_text: str) -> bool:
    return bool(PASSIVE.search(clause_text) or PASSIVE_NOUN.search(clause_text))


def _tok_match(w: str, t: str) -> bool:
    return w == t or (len(w) >= 4 and len(t) >= 4 and (w.startswith(t) or t.startswith(w)))


class EntityTokens:
    """Entity id -> (head words, country words) of 'Head (Country)' names; plain names have no country words."""

    def __init__(self, ents):
        self.ents, self.cache = ents, {}

    def __call__(self, eid):
        if eid not in self.cache:
            e = self.ents[eid]
            mm = re.match(r"^(.+?)\s*\((.+)\)$", e)
            head, ctry = (mm.group(1), mm.group(2)) if mm else (e, "")
            self.cache[eid] = ([_sing(w) for w in _norm(head).split() if w not in STOP],
                               [_sing(w) for w in _norm(ctry).split() if w not in STOP])
        return self.cache[eid]


def _modifier(words, i, t) -> bool:
    """The word at i names the entity only as a modifier of another phrase: a demonym ('Japanese'), a possessive ('Japan's')
    or the country of a sector phrase ('the citizens of Mauritania')."""
    return words[i] != t or (i + 1 < len(words) and words[i + 1] == "s") or (i > 0 and words[i - 1] == "of")


def position(eid, words, etok):
    """Index of the entity's mention in the clause, or None. Every head word must occur; a sector entity 'Head (Country)' also
    needs its country named and takes the position of its head. A plain entity takes its first standalone mention and gets
    None when it is named only as a modifier of another phrase (it is then not a separate participant)."""
    h, c = etok(eid)
    if not h:
        return None
    hits = []
    for t in h:
        idx = [i for i, w in enumerate(words) if _tok_match(w, t)]
        if not idx:
            return None
        hits.append(idx)
    if c:
        if not all(any(_tok_match(w, t) for w in words) for t in c):
            return None
        return min(min(ix) for ix in hits)
    standalone = [i for i in hits[0] if not _modifier(words, i, h[0])]
    return standalone[0] if standalone else None


def direction_mask(q_text: str, s_c, o_c, etok) -> np.ndarray:
    """True for a candidate (s, o) whose roles the question's clause reverses."""
    words, m = clause_words(q_text)
    passive = is_passive(m)
    pos, out = {}, np.zeros(len(s_c), bool)
    for j, (s, o) in enumerate(zip(s_c, o_c)):
        s, o = int(s), int(o)
        if s not in pos:
            pos[s] = position(s, words, etok)
        if o not in pos:
            pos[o] = position(o, words, etok)
        ps, po = pos[s], pos[o]
        if ps is not None and po is not None and ps != po and s != o:
            out[j] = ps < po if passive else po < ps
    return out


# --------------------------------------------------------------------------- relation cues
def _rx(p):
    return re.compile(p, re.I)


INTENT_Q = _rx(r"\b(want(s|ed)?|wish(es|ed)?|intend(s|ed)?|intention|intent|plan(s|ned)?\s+to|hope[sd]?\s+to|willing|desire[sd]?)\b")
CUES = [
    ("intent", INTENT_Q, lambda r: r.startswith("Express intent")),
    ("no intent", None, lambda r: not r.startswith("Express intent")),       # only together with 'negotiate'
    ("optimistic", _rx(r"\b(optimis\w*|positive)\b"), lambda r: r == "Make optimistic comment"),
    ("pessimistic", _rx(r"\b(pessimis\w*|negative)\b"), lambda r: r == "Make pessimistic comment"),
    ("host", _rx(r"\b(host\w*|receiv\w*)\b[^?]*\bvisit"), lambda r: r == "Host a visit"),
    ("visit", _rx(r"\bvisit"), lambda r: r in ("Make a visit", "Host a visit")),
    ("appeal", _rx(r"\b(appeal\w*|request\w*|ask(s|ed)?|plea\w*|urg(e|es|ed))\b"),
     lambda r: r.startswith("Make an appeal") or r.startswith("Appeal") or r.startswith("Demand")),
    ("criticize", _rx(r"\b(critici[sz]\w*|condemn\w*|denounc\w*|denunciation|blame\w*|censur\w*)\b"),
     lambda r: r.startswith("Criticize") or r.startswith("Accuse") or r.startswith("Make pessimistic")),
    ("accuse", _rx(r"\baccus\w*\b"), lambda r: r.startswith("Accuse")),
    ("praise", _rx(r"\b(prais\w*|endors\w*|commend\w*|laud\w*|applaud\w*)\b"), lambda r: r == "Praise or endorse"),
    ("threaten", _rx(r"\bthreat\w*\b"), lambda r: r.startswith("Threaten") or r == "Give ultimatum"),
    ("negotiate", _rx(r"\bnegotiat\w*\b"), lambda r: "negotiat" in r.lower()),
    ("unconventional", _rx(r"\bunconventional\b"), lambda r: r == "Use unconventional violence"),
    ("conventional", _rx(r"(?<!un)\bconventional\b"), lambda r: r == "Use conventional military force"),
    ("telephone", _rx(r"\b(telephone|phone\w*|call(s|ed)?\b(?!\s+(on|for|upon)))"), lambda r: r == "Discuss by telephone"),
    ("consult", _rx(r"\bconsult\w*\b"), lambda r: r == "Consult"),
    ("sign", _rx(r"\b(sign(s|ed|ing)?|agreement)\b"), lambda r: "agreement" in r.lower() or r.startswith("Sign")),
    ("investigate", _rx(r"\binvestigat\w*\b"), lambda r: r.startswith("Investigate")),
    ("arrest", _rx(r"\b(arrest\w*|detain\w*)\b"), lambda r: r.startswith("Arrest")),
    ("statement", _rx(r"\bstatement\b"), lambda r: r == "Make statement"),
]


def question_cues(q_text: str):
    """The cues the question's main clause carries: [(name, relation predicate)]."""
    m = clause(q_text)
    hit = []
    for name, rx, pred in CUES:
        if name == "no intent":
            if not INTENT_Q.search(m):
                hit.append((name, pred))
        elif rx.search(m):
            hit.append((name, pred))
    names = {n for n, _ in hit}
    drop = set()
    if "no intent" in names and "negotiate" not in names:   # alone it misfires on paraphrases of intent ('an interest in')
        drop.add("no intent")
    if "host" in names:            # 'host / receive the visit' is the narrower cue
        drop.add("visit")
    if "unconventional" in names:
        drop.add("conventional")
    return [(n, p) for n, p in hit if n not in drop]


def relation_mask(q_text: str, r_c, rels) -> np.ndarray:
    """True for a candidate whose relation does not fit every cue of the question."""
    cues = question_cues(q_text)
    if not cues:
        return np.zeros(len(r_c), bool)
    ok = {}
    return np.fromiter((not ok.setdefault(int(r), all(p(rels[int(r)]) for _, p in cues)) for r in r_c), bool, len(r_c))


def dirrel_masks(pool, slots: dict):
    """(direction, relation) masks over the pool, shape (Q, N); the direction mask only for questions whose answer slot is the
    timestamp. Question text = the stage text (pool.cue_field), as for every other TEAR rule."""
    Q, N = pool.ids.shape
    etok = EntityTokens(pool.ents)
    dirm = np.zeros((Q, N), bool); relm = np.zeros((Q, N), bool)
    for qi, q in enumerate(pool.qs):
        cand = pool.ids[qi]
        text = q[pool.cue_field]
        if (slots.get(pool.key(q)) or {}).get("answer_slot") == "timestamp":
            dirm[qi] = direction_mask(text, pool.s[cand], pool.o[cand], etok)
        relm[qi] = relation_mask(text, pool.r[cand], pool.rels)
    return dirm, relm


def dirrel_scores(sims, F, dirm, relm, lam1: float = 0.8, lam2: float = 0.8, lam3: float = 0.8, lam4: float = 0.8):
    """tear_window_date (tear.rerank.core.tear_scores) with the two penalties: x lam3 on reversed roles, x lam4 on relations
    that do not fit the question's cues."""
    sc = sims * np.where(F["atc"], lam1, 1.0).astype(np.float32)
    sc = sc * np.where(F["tr_date"], lam2, 1.0).astype(np.float32)
    sc = sc * np.where(dirm, lam3, 1.0).astype(np.float32)
    sc = sc * np.where(relm, lam4, 1.0).astype(np.float32)
    sc[~F["window_date"]] -= 10.0
    return sc
