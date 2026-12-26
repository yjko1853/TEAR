import numpy as np

from tear.rerank.kgexec import KGIndex, apply_lookup, lookup, question_cue, resolve_inputs

# toy KG: entities 0 = Iraq (topic), 1..4 others (4 = anchor), relation 0 = visit, relation 1 = consult
#  fact: 0  1 visit Iraq d=10 | 1  2 visit Iraq d=20 | 2  3 visit Iraq d=20 | 3  1 visit Iraq d=30
#        4  4 visit Iraq d=5  | 5  2 consult Iraq d=1 | 6  Iraq visit 3 d=12 | 7  Iraq visit 2 d=40
S = np.array([1, 2, 3, 1, 4, 2, 0, 0]); R = np.array([0, 0, 0, 0, 0, 1, 0, 0]); O = np.array([0, 0, 0, 0, 0, 0, 3, 2])
T = np.array([10, 20, 20, 30, 5, 1, 12, 40])
IDX = KGIndex(S, R, O, T, n_ent=5, n_rel=2)


def test_group_by_slot():
    assert sorted(IDX.group("subject", 0, 0).tolist()) == [0, 1, 2, 3, 4]          # (?, visit, Iraq)
    assert sorted(IDX.group("object", 0, 0).tolist()) == [6, 7]                      # (Iraq, visit, ?)
    assert IDX.group("timestamp", 0, 0).tolist() == [] and IDX.group("subject", 4, 0).tolist() == []


def test_first_and_last_with_ties_and_anchor_exclusion():
    # after day 5, first: the earliest valid date is 10 (the anchor's own fact at day 5 is not valid anyway)
    assert lookup(IDX, "subject", 0, 0, 4, 5, "after", "first").tolist() == [0]
    # before day 25, last: latest valid date 20 holds facts 1 and 2 (entities 2 and 3), ordered by entity id
    assert lookup(IDX, "subject", 0, 0, 4, 25, "before", "last").tolist() == [1, 2]
    # similarity tie-break puts the more similar fact first
    sims = lambda f: np.array([{1: 0.2, 2: 0.9}[int(x)] for x in f])
    assert lookup(IDX, "subject", 0, 0, 4, 25, "before", "last", tie_break="similarity", sims=sims).tolist() == [2, 1]
    # the anchor entity's facts never answer, even when they satisfy the date condition
    assert lookup(IDX, "subject", 0, 0, 4, 0, "after", "first").tolist() == [0]    # fact 4 (anchor, day 5) is skipped


def test_no_cue_nearest_and_similarity_order():
    assert lookup(IDX, "subject", 0, 0, 4, 12, "after", None).tolist() == [1, 2]     # nearest after day 12 is day 20
    assert lookup(IDX, "subject", 0, 0, 4, 25, "before", None).tolist() == [1, 2]    # nearest before day 25 is day 20
    sims = lambda f: np.array([{0: 0.1, 1: 0.5, 2: 0.4}[int(x)] for x in f])
    # all valid facts before day 25 (facts 0, 1, 2) ordered by similarity: 1 (0.5), 2 (0.4), 0 (0.1)
    assert lookup(IDX, "subject", 0, 0, 4, 25, "before", None, sims=sims, no_cue_order="similarity").tolist() == [1, 2, 0]


def test_empty_when_nothing_valid():
    assert lookup(IDX, "subject", 0, 0, 4, 100, "after", "first").tolist() == []
    assert lookup(IDX, "object", 0, 0, 4, 0, "before", "last").tolist() == []


def test_apply_lookup_keeps_the_rest_in_order():
    assert apply_lookup([9, 7, 5, 3], [5, 8], k=4).tolist() == [5, 8, 9, 7]
    assert apply_lookup([1, 2], [], k=30).tolist() == [1, 2]
    assert apply_lookup(np.arange(40), [39], k=30).tolist() == [39] + list(range(29))


def test_question_cue_and_inputs():
    assert question_cue("After X, who was the first to visit Iraq?") == "first"
    assert question_cue("Who visited Iraq last before X did?") == "last"
    assert question_cue("Who visited Iraq before X did?") is None
    e2i = {"Iraq": 0, "Japan": 1}; r2i = {"visit": 0}
    anc = {"status": "resolved", "type": "after", "relation": "visit", "anchor": "Japan", "date": "1970-01-11"}
    assert resolve_inputs({"answer_slot": "subject", "topic_entity": "Iraq"}, anc, e2i, r2i) == ("subject", 0, 0, 1, 10, "after")
    for bad in ({"answer_slot": "timestamp", "topic_entity": "Iraq"}, {"answer_slot": "subject", "topic_entity": "Peru"}):
        assert resolve_inputs(bad, anc, e2i, r2i) is None
    assert resolve_inputs({"answer_slot": "subject", "topic_entity": "Iraq"}, dict(anc, type="month"), e2i, r2i) is None
    assert resolve_inputs({"answer_slot": "subject", "topic_entity": "Iraq"}, dict(anc, status="no_anchor_entity"), e2i, r2i) is None
    assert resolve_inputs({"answer_slot": "subject", "topic_entity": "Iraq"}, None, e2i, r2i) is None


def test_lookup_window_for_period_constraints():
    from tear.rerank.kgexec import lookup_window
    sims = lambda f: np.array([{0: 0.1, 1: 0.2, 2: 0.9, 3: 0.3, 4: 0.5}[int(x)] for x in f])
    # (?, visit, Iraq) inside days 8..25: facts 0 (10), 1 (20), 2 (20)
    assert lookup_window(IDX, "subject", 0, 0, 8, 25, "first", sims=sims).tolist() == [0]
    assert lookup_window(IDX, "subject", 0, 0, 8, 25, "last", sims=sims).tolist() == [2, 1]      # tie on day 20: similarity
    assert lookup_window(IDX, "subject", 0, 0, 8, 25, None, sims=sims).tolist() == [2, 1, 0]      # no cue: all by similarity
    assert lookup_window(IDX, "subject", 0, 0, 0, 100, "first", anchor=4, sims=sims).tolist() == [0]  # anchor's fact (day 5) skipped
    assert lookup_window(IDX, "subject", 0, 0, 50, 60, "first", sims=sims).tolist() == []


def test_period_helpers():
    from tear.rerank.kgexec import resolve_period_anchor, resolve_stated_period
    e2i = {"Iraq": 0, "Japan": 1}; r2i = {"visit": 0}
    slot = {"answer_slot": "subject", "topic_entity": "Iraq"}
    anc = {"status": "resolved", "type": "month", "relation": "visit", "anchor": "Japan", "date": "1970-01-11"}
    sl, topic, rel, a, lo, hi = resolve_period_anchor(slot, anc, e2i, r2i)
    assert (sl, topic, rel, a, lo, hi) == ("subject", 0, 0, 1, 0, 30)                  # January 1970
    assert resolve_period_anchor(slot, dict(anc, type="after"), e2i, r2i) is None
    sl, topic, lo, hi, cue = resolve_stated_period(slot, None, "Who was the first to visit Iraq in 1970?", e2i)
    assert (sl, topic, lo, hi, cue) == ("subject", 0, 0, 364, "first")
    assert resolve_stated_period(slot, None, "Who visited Iraq in 1970?", e2i) is None                # no first/last cue
    assert resolve_stated_period(slot, anc, "Who was the first to visit Iraq in 1970?", e2i) is None  # grounded anchor present
