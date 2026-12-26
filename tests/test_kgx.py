import numpy as np

from tear.rerank.kgx import KGIndexX, kgx_list, order_ties, period_supplement_head

# entities 0 = Iraq (topic), 1..4 others; relations 0 = visit, 1 = consult
#  fact: 0  1 visit Iraq d=10 | 1  2 visit Iraq d=20 | 2  3 visit Iraq d=20 | 3  1 visit Iraq d=30 | 4  4 consult Iraq d=20
#        5  Iraq visit 3 d=12 | 6  Iraq visit 2 d=40
S = np.array([1, 2, 3, 1, 4, 0, 0]); R = np.array([0, 0, 0, 0, 1, 0, 0]); O = np.array([0, 0, 0, 0, 0, 3, 2])
T = np.array([10, 20, 20, 30, 20, 12, 40])
IDX = KGIndexX(S, R, O, T, n_ent=5, n_rel=2)
E2I = {"Iraq": 0}; R2I = {"visit": 0, "consult": 1}
F = {"r_id": R}


def test_facts_with_opposite_side_and_period():
    assert sorted(IDX.facts_with("subject", 0, 15, 25).tolist()) == [1, 2, 4]       # topic is the object, answer is the subject
    assert sorted(IDX.facts_with("object", 0, 0, 100).tolist()) == [5, 6]
    assert IDX.facts_with("timestamp", 0, 0, 100).tolist() == [] and IDX.facts_with("subject", 0, 50, 60).tolist() == []


def test_order_ties_is_the_kg_listing_order():
    assert order_ties([7, 3, 5], True).tolist() == [3, 5, 7] and order_ties([7, 3, 5], False).tolist() == [7, 5, 3]


def test_period_supplement_head_by_similarity():
    femb = np.zeros((7, 2), np.float32); femb[:, 0] = [0.1, 0.2, 0.9, 0.3, 0.5, 0.0, 0.0]
    h = period_supplement_head(IDX, femb, np.array([1.0, 0.0]), "subject", 0, 15, 25, k=2)
    assert h.tolist() == [2, 4]                                                       # the two most similar facts of days 15-25
    assert period_supplement_head(IDX, femb, np.array([1.0, 0.0]), "subject", 0, 50, 60).tolist() == []


def _lists(q, slot, anchor=None, **flags):
    femb = np.zeros((7, 2), np.float32); femb[:, 0] = [0.1, 0.2, 0.9, 0.3, 0.5, 0.0, 0.0]
    qemb = np.array([[1.0, 0.0]], np.float32)
    base = np.array([6, 5, 4, 3, 2, 1, 0])
    return kgx_list(base, 0, q, {"answer_slot": slot, "topic_entity": "Iraq"}, anchor, IDX, femb, qemb, E2I, R2I, F, k=5, **flags)


def test_kgx_list_rules_and_flags():
    # R2: stated period, no cue -> the most similar facts of the period lead
    assert _lists("Who visited Iraq on 1970-01-21?", "subject").tolist()[:3] == [2, 4, 1]       # day 20: facts 1, 2, 4 by similarity
    # a date-free question without a cue keeps the base list
    assert _lists("Who visited Iraq?", "subject").tolist() == [6, 5, 4, 3, 2]
    # R3: first / last without a date: the group of the top-1 fact's relation (visit): first = day 10 (fact 0)
    assert _lists("Who was the first to visit Iraq?", "subject").tolist()[0] == 0
    assert _lists("Who was the last to visit Iraq?", "subject").tolist()[0] == 3
    # R1 on the tie of day 20: last -> the last-listed fact of the period variants; with the flag off nothing changes
    assert _lists("Who was the first to visit Iraq?", "subject", ties=False, e1=False, e2=False, f1=False).tolist() == [6, 5, 4, 3, 2]


def test_kgx_list_explicit_before_date():
    # explicit 'before 1970-01-25' (day 24): facts of the topic before it, most similar first (facts 0, 1, 2, 4 -> fact 2)
    out = _lists("Who visited Iraq before 1970-01-25?", "subject")
    assert out.tolist()[0] == 2
