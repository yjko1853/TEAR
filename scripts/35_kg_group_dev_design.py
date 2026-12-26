"""Design of the KG-lookup rule on the MultiTQ dev sample only (results/prereg_kg_group.md; same idea as
scripts/14_ground_anchors.py --dev_design and scripts/31_date_window_dev_design.py).

Input: the dev pool of logs/build_kg_group_dev.sh (cache/multitq_orig/*_dev*, rerank_dev/). Criterion: LLM-free Hit@1 of
the dev sample (the answer is read off the top-1 fact, exact match) of the list that the lookup head produces on top of
the tear_window_date list of the main setting with the stated-period extension, against that list unchanged.
Each design choice is varied alone against the final setting.

  .venv/bin/python -I scripts/35_kg_group_dev_design.py   ->  results/kg_group/dev_design.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.evaluation.hits import read_answer_from_fact  # noqa: E402
from tear.data.multitq import stage_query  # noqa: E402
from tear.rerank.kgexec import (KGIndex, apply_lookup, lookup, lookup_window, question_cue, resolve_inputs,  # noqa: E402
                                resolve_period_anchor, resolve_stated_period)
from tear.temporal import date_to_days, explicit_period, period_bounds  # noqa: E402
from tear.text import exact_match  # noqa: E402

D = ROOT / "cache" / "multitq_orig"
TAG = "rule_v2_ground_exact_anydate"
FINAL = dict(tie="similarity", no_cue="nearest", date="grounded", exclude_anchor=True, cue_source="text", scope="all")
VARIANTS = [("final", {}),
            ("tie: answer entity id", dict(tie="entity_id")),
            ("tie: rank in the main list, then similarity", dict(tie="base_rank")),
            ("no cue: similarity over all valid facts", dict(no_cue="similarity")),
            ("no cue: keep the list (lookup only with first/last)", dict(scope="cue_only")),
            ("anchor date: earliest of the event's days", dict(date="earliest")),
            ("anchor date: latest of the event's days", dict(date="latest")),
            ("anchor date: narrowest (after: latest, before: earliest)", dict(date="narrowest")),
            ("anchor entity not excluded", dict(exclude_anchor=False)),
            ("cue from the dataset's type label", dict(cue_source="label"))]


def load():
    qs = json.load(open(D / "questions_dev.json"))
    slots = json.load(open(D / "slots_rule_v2_dev.json")); anchors = json.load(open(D / "anchors_dev.json"))
    voc = json.load(open(D / "vocab.json")); ents, rels, tss = voc["entities"], voc["relations"], voc["timestamps"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    F = np.load(D / "facts.npz")
    idx = KGIndex(F["s_id"], F["r_id"], F["o_id"], F["t_days"], len(ents), len(rels))
    femb = np.load(D / "fact_emb.npy", mmap_mode="r"); qemb = np.load(D / "q_emb_dev.npy")
    order = json.load(open(D / "rerank_dev" / "question_order.json"))["question_ids"]
    assert [str(q["quid"]) for q in qs] == [str(x) for x in order]
    base = np.load(D / "rerank_dev" / f"tear_window_date_{TAG}_top30_ids.npy")
    return qs, slots, anchors, ents, rels, tss, e2i, r2i, F, idx, femb, qemb, base


def scope():
    """Separate variants for questions the main rule does not touch (equal_multi with a same-period anchor or a stated
    period, first_last without a date): the relation of a period or dateless question comes from the anchor (same-period
    anchors) or from the relation of the top-ranked fact of the main list. Kept apart from the main rule."""
    qs, slots, anchors, ents, rels, tss, e2i, r2i, F, idx, femb, qemb, base = load()
    rows = []
    cfgs = [("S1 same-period anchor (relation from grounding), equal_multi", "anchor"),
            ("S2 stated period (relation of the top-1 fact), with first/last cue", "stated"),
            ("S3 no date (relation of the top-1 fact), first_last", "dateless")]
    for name, kind in cfgs:
        acc = {}
        for i, q in enumerate(qs):
            k = str(q["quid"]); slot = slots.get(k, {}).get("answer_slot", "subject"); text = stage_query(q)
            c = acc.setdefault(q["qtype"], dict(n=0, applicable=0, changed=0, base=0, new=0, gain=0, loss=0))
            c["n"] += 1
            b_hit = bool(exact_match(read_answer_from_fact(slot, int(base[i, 0]), F, ents, tss, text), q["answers"])); c["base"] += b_hit
            new_hit = b_hit; head = []
            sims = lambda f, i=i: (femb[np.asarray(f)] @ qemb[i]) if len(f) else np.zeros(0)
            cue = question_cue(text)
            if kind == "anchor":
                inp = resolve_period_anchor(slots.get(k), anchors.get(k), e2i, r2i)
                if inp is not None:
                    c["applicable"] += 1
                    sl, topic, rel, anc, lo, hi = inp
                    head = lookup_window(idx, sl, topic, rel, lo, hi, cue, anchor=anc, sims=sims)
            elif kind == "stated":
                inp = resolve_stated_period(slots.get(k), anchors.get(k), text, e2i)
                if inp is not None:
                    c["applicable"] += 1
                    sl, topic, lo, hi, cue_ = inp
                    head = lookup_window(idx, sl, topic, int(F["r_id"][base[i, 0]]), lo, hi, cue_, sims=sims)
            elif kind == "dateless":
                topic = (slots.get(k) or {}).get("topic_entity")
                if cue is not None and q["qtype"] == "first_last" and not explicit_period(text) and slot in ("subject", "object") and topic in e2i:
                    c["applicable"] += 1
                    head = lookup_window(idx, slot, e2i[topic], int(F["r_id"][base[i, 0]]), -10**9, 10**9, cue, sims=sims)
            if len(head):
                c["changed"] += 1
                new = apply_lookup(base[i], head)
                new_hit = bool(exact_match(read_answer_from_fact(slot, int(new[0]), F, ents, tss, text), q["answers"]))
                c["gain"] += (not b_hit) and new_hit; c["loss"] += b_hit and (not new_hit)
            c["new"] += new_hit
        for qt, c in acc.items():
            if c["applicable"]:
                rows.append({"setting": name, "qtype": qt, **c, "hit1_base": c["base"] / c["n"], "hit1_new": c["new"] / c["n"]})
    tab = pd.DataFrame(rows)
    tab.to_csv(ROOT / "results" / "kg_group" / "dev_scope.csv", index=False)
    pd.set_option("display.width", 250)
    print(tab.round(3).to_string(index=False))


def main():
    if "--scope" in sys.argv[1:]:
        return scope()
    qs, slots, anchors, ents, rels, tss, e2i, r2i, F, idx, femb, qemb, base = load()

    def hit(i, slot_, fid):
        return bool(exact_match(read_answer_from_fact(slot_, int(fid), F, ents, tss, qs[i]["question"]), qs[i]["answers"]))

    rows = []
    for name, over in VARIANTS:
        cfg = dict(FINAL, **over)
        acc = {}
        for i, q in enumerate(qs):
            k = str(q["quid"]); slot = slots.get(k, {}).get("answer_slot", "subject")
            c = acc.setdefault(q["qtype"], dict(n=0, applicable=0, changed=0, base=0, new=0, gain=0, loss=0, ties=0, multi_date=0))
            c["n"] += 1
            b_hit = hit(i, slot, base[i, 0]); c["base"] += b_hit
            new_hit = b_hit
            inp = resolve_inputs(slots.get(k), anchors.get(k), e2i, r2i)
            cue = question_cue(q["question"]) if cfg["cue_source"] == "text" else \
                ("first" if "first" in q["qtype"] else "last" if "last" in q["qtype"] else None)
            if inp is not None and not (cfg["scope"] == "cue_only" and cue is None):
                c["applicable"] += 1
                sl, topic, rel, anc, day, op = inp
                g = idx.group(sl, topic, rel)
                adays = sorted({int(d) for d, e in zip(idx.td[g], idx.answer_entity(sl, g)) if e == anc})
                c["multi_date"] += len(adays) > 1
                if cfg["date"] != "grounded" and adays:
                    day = {"earliest": adays[0], "latest": adays[-1],
                           "narrowest": adays[-1] if op == "after" else adays[0]}[cfg["date"]]
                bank = {int(f): r for r, f in enumerate(base[i])}
                if cfg["tie"] == "base_rank":
                    sims = lambda f, i=i: np.array([-bank.get(int(x), 99) + 1e-3 * float(femb[int(x)] @ qemb[i]) for x in f])
                else:
                    sims = lambda f, i=i: (femb[np.asarray(f)] @ qemb[i]) if len(f) else np.zeros(0)
                head = lookup(idx, sl, topic, rel, anc, day, op, cue,
                              tie_break="entity_id" if cfg["tie"] == "entity_id" else "similarity", sims=sims,
                              no_cue_order=cfg["no_cue"], exclude_anchor=cfg["exclude_anchor"])
                if len(head):
                    c["changed"] += 1
                    c["ties"] += len(head) > 1
                    new = apply_lookup(base[i], head)
                    new_hit = hit(i, slot, new[0])
                    c["gain"] += (not b_hit) and new_hit; c["loss"] += b_hit and (not new_hit)
            c["new"] += new_hit
        tot = {k: sum(v[k] for v in acc.values()) for k in next(iter(acc.values()))}
        for qt, c in list(acc.items()) + [("ALL", tot)]:
            rows.append({"setting": name, "qtype": qt, **c, "hit1_base": c["base"] / c["n"], "hit1_new": c["new"] / c["n"]})
        print(name, {qt: round(c["new"] / c["n"], 3) for qt, c in acc.items()}, flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(ROOT / "results" / "kg_group" / "dev_design.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(tab[tab.qtype.isin(["after_first", "before_last", "before_after", "ALL"])]
          [["setting", "qtype", "n", "applicable", "changed", "base", "new", "gain", "loss", "ties", "multi_date", "hit1_base", "hit1_new"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
