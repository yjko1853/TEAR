"""Cause breakdown of TEAR+GC(+DR) misses on the 439 valid MultiTQ paraphrases (memo for review 8; not a project file).
Run from the repository root:  .venv/bin/python -I <this file>
Scoring as paper/derived/paraphrase_judged_subset.py (LLM-free Hit@1, exact, top-1 of the saved top-30 lists).
Cause of each question = first input of the GC lookup that differs between the two wordings, in this order (A, D, E, B, C, F, G, H, I):
 A  anchor phrase found in the original but not in the paraphrase (no record in cache/multitq_para/anchors.json);
    sub-form by paper/derived/paraphrase_miss_forms.py form()
 B  phrase found, anchor not resolved (status != resolved), by status
 C  resolved, but another anchor entity
 D  another topic entity (slots_rule_v2.json topic_entity)
 E  another answer slot (slots_rule_v2.json answer_slot)
 F  another anchor relation
 G  another anchor type (after/before/day/...) or another reference date
 H  another first/last cue (kgexec.question_cue)
 I  all of the above identical (difference from the dense pool / similarity ordering)
 Z  no anchor record in the original either (not attributable to grounding)
"""
import csv, json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from tear.evaluation.hits import llmfree_rows  # noqa: E402
from tear.rerank.kgexec import question_cue  # noqa: E402
from tear.data.multitq import stage_query  # noqa: E402

TAG = "rule_v2_ground_exact_anydate"
D0, Dp = Path("cache/multitq_orig"), Path("cache/multitq_para")
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else None


def load(D):
    q = {str(x["quid"]): x for x in json.load(open(D / "questions.json"))}
    order = [str(x) for x in json.load(open(D / "rerank" / "question_order.json"))["question_ids"]]
    return (q, {k: i for i, k in enumerate(order)}, json.load(open(D / "slots_rule_v2.json")), np.load(D / "facts.npz"),
            json.load(open(D / "vocab.json")), json.load(open(D / "anchors.json")))


q0, pos0, s0, F0, v0, a0 = load(D0); qp, posp, sp, Fp, vp, ap = load(Dp)
P = json.load(open("cache/multitq_para_src/paraphrases.json"))
judge = {r["quid"]: r["same_meaning"].strip().lower() for r in csv.DictReader(open("results/paraphrase_judge.csv"))}
valid = [k for k, q in qp.items() if q["paraphrase_valid"]]
assert len(valid) == 439


def form(text):  # = paper/derived/paraphrase_miss_forms.py
    t = text.lower()
    if "preceding" in t:
        return "preceding"
    if re.search(r",\s*following", t):
        return "following mid-sentence"
    if "same" in t:
        return "same period without preposition"
    return "other"


def hits(s):
    t0 = np.load(D0 / "rerank" / f"{s}_{TAG}_top30_ids.npy", mmap_mode="r")[:, 0]
    tp = np.load(Dp / "rerank" / f"{s}_{TAG}_top30_ids.npy", mmap_mode="r")[:, 0]
    h0 = [x[4] for x in llmfree_rows([t0[pos0[k]] for k in valid], valid, q0, s0, F0, v0["entities"], v0["timestamps"], s)]
    hp = [x[4] for x in llmfree_rows([tp[posp[k]] for k in valid], valid, qp, sp, Fp, vp["entities"], vp["timestamps"], s)]
    return dict(zip(valid, h0)), dict(zip(valid, hp))


def cause(k):
    """Upstream first: the anchor resolver (tear/labeling/anchor.py) restricts the anchor to partners of the topic in the
    slot layout and picks the relation by question-fact similarity, so topic and slot are checked before the anchor."""
    o, p = a0.get(k), ap.get(k)
    so, spp = s0[k], sp[k]
    if o is None:
        return "Z no anchor phrase in the original", ""
    if p is None:
        return "A anchor phrase not found", form(P[k]["paraphrase"])
    if so.get("topic_entity") != spp.get("topic_entity"):
        t = stage_query(qp[k])
        sub = ("leading Following/Prior to" if re.match(r"\s*(following|prior to)\b", t, re.I) else
               "In which ..., read as leading phrase" if re.match(r"\s*in which\b[^,?]*,", t, re.I) else "other")
        return "D other topic entity", f"{sub}: {so.get('topic_entity')} -> {spp.get('topic_entity')}"
    if so.get("answer_slot") != spp.get("answer_slot"):
        return "E other answer slot", f"{so.get('answer_slot')} -> {spp.get('answer_slot')}"
    if p.get("status") != "resolved":
        return "B found, not resolved", f"{p.get('status')} (orig {o.get('status')}); phrase {o.get('phrase')!r} -> {p.get('phrase')!r}"
    if o.get("status") != "resolved":
        return "Z' not resolved in the original", ""
    if o.get("anchor") != p.get("anchor"):
        sub = "same phrase" if o.get("phrase") == p.get("phrase") else "phrase changed"
        return "C other anchor entity", f"{sub}: {o.get('anchor')} ({o.get('anchor_source')}) -> {p.get('anchor')} ({p.get('anchor_source')})"
    if o.get("relation") != p.get("relation"):
        return "F other anchor relation", f"{o.get('relation')} -> {p.get('relation')}"
    if o.get("type") != p.get("type") or o.get("date") != p.get("date"):
        return "G other anchor type or date", f"{o.get('type')} {o.get('date')} -> {p.get('type')} {p.get('date')}"
    c0, cp = question_cue(stage_query(q0[k])), question_cue(stage_query(qp[k]))
    if c0 != cp:
        return "H other first/last cue", f"{c0} -> {cp}"
    return "I same inputs", ""


rows = []
for s, name in (("kgx0_tear_window_date", "TEAR+GC"), ("kgx0_tear_window_date_dr", "TEAR+GC+DR")):
    h0, hp = hits(s)
    print(f"\n== {name}: orig {np.mean([h0[k] for k in valid]):.4f}  para {np.mean([hp[k] for k in valid]):.4f}")
    lost = [k for k in valid if h0[k] and not hp[k]]; gained = [k for k in valid if not h0[k] and hp[k]]
    print(f"lost {len(lost)}  gained {len(gained)}  net {len(gained) - len(lost)}")
    for lab, keys in (("lost", lost), ("gained", gained), ("all valid", valid)):
        c = Counter(cause(k)[0] for k in keys)
        print(f"-- {lab} ({len(keys)})")
        for kk in sorted(c):
            print(f"   {kk:40s} {c[kk]:4d}  {c[kk] / len(keys):.3f}")
            rows.append({"setting": name, "set": lab, "cause": kk, "n": c[kk], "share": c[kk] / len(keys)})
    sub = Counter(cause(k)[1] for k in lost if cause(k)[0].startswith("A"))
    print("   A sub-forms (lost):", dict(sub))
    for L in "BCDE":
        print(f"   {L} details (lost):", Counter(cause(k)[1].split(":")[0] if L in "CD" else cause(k)[1] for k in lost if cause(k)[0].startswith(L)))
    print("   C sources (lost):", Counter(cause(k)[1].split(") -> ")[-1] for k in lost if cause(k)[0].startswith("C")))
    js = Counter((cause(k)[0][0], judge.get(k)) for k in lost)
    print("   judged same meaning by cause (lost):", dict(sorted(js.items())))
    if name == "TEAR+GC+DR":
        for k in lost:
            c, d = cause(k)
            rows.append({"setting": name, "set": "lost-detail", "cause": c, "n": k, "share": d})
if OUT:
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["setting", "set", "cause", "n", "share"]); w.writeheader(); w.writerows(rows)

# judged-same subset (first judge) and both-judges subset, TEAR+GC+DR
j2 = {r["quid"]: r["same_meaning"].strip().lower() for r in csv.DictReader(open("results/paraphrase_judge_qwen8.csv"))}
h0, hp = hits("kgx0_tear_window_date_dr")
for lab, keep in (("judge1 same", lambda k: judge.get(k) == "yes"), ("both same", lambda k: judge.get(k) == "yes" and j2.get(k) == "yes")):
    ks = [k for k in valid if keep(k)]
    lo = [k for k in ks if h0[k] and not hp[k]]; ga = [k for k in ks if not h0[k] and hp[k]]
    print(f"\n{lab}: n {len(ks)} lost {len(lo)} gained {len(ga)}", dict(sorted(Counter(cause(k)[0][0] for k in lo).items())))
