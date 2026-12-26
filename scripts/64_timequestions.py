"""TimeQuestions (Jia et al., CIKM 2021; human-written or human-rephrased questions over Wikidata) with the KG release
of TimeR4 (external/TimeR4/datasets/TimeQuestions): a development-split feasibility check of the TEAR rules that can
transfer to year-level interval facts (review MAJOR point: no human-written questions). The test split is not touched
by any mode here; see results/timeq_dev_log.md for the go / stop criterion written before the first dev run.

  --prepare      cache/timeq/: facts.npz (s_id, p_id, o_id, start, end; years, 1 = unknown start, 2916 = open end),
                 vocab.json (entity ids / labels, predicate ids / labels), sentences.txt, questions_dev.json
  (then)         .venv/bin/python scripts/02_encode_facts.py --dataset timeq
                 .venv/bin/python scripts/03_search.py --dataset timeq --questions questions_dev.json --suffix _dev
  --dev          linking, answer reading and the rules on the dev pool -> results/timeq_dev_*.csv
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from tear.paths import CACHE, EXTERNAL, RESULTS  # noqa: E402
from tear.utils.io import load_json, save_json  # noqa: E402

SRC = EXTERNAL / "TimeR4/datasets/TimeQuestions"
D = CACHE / "timeq"
UNK_START, OPEN_END = 1, 2916
# Source datasets whose questions were written by people seeking information (H1 in research_notes/사람작성_질문_조사.md);
# the others were written from generated queries or templates and rephrased by crowd workers (H2/H3).
H1 = {"ComQA (NAACL 2019)", "WebQuestions (EMNLP 2013)", "ComplexQuestions (COLING 2016)"}


def time_text(st: int, en: int) -> str:
    if st == UNK_START and en == OPEN_END:
        return ""
    if st == en:
        return f"in {st}"
    if st == UNK_START:
        return f"until {en}"
    if en == OPEN_END:
        return f"from {st}"
    return f"from {st} to {en}"


def norm_value(v: str) -> str:
    v = v.strip().lstrip("+")
    try:
        x = float(v)
        return repr(int(x)) if x == int(x) else repr(x)
    except ValueError:
        return v.lower()


def gold_of(answers, qid2ent):
    """Entity answers -> entity ids (those in the KG); date values -> years; other values -> normalised literals."""
    ents, years, lits = set(), set(), set()
    for a in answers:
        if a["AnswerType"] == "Entity":
            e = qid2ent.get(a.get("WikidataQid"))
            if e is not None:
                ents.add(e)
        else:
            v = a["AnswerArgument"]
            m = re.match(r"^([+-]?\d{1,4})-\d\d-\d\dT", v)
            if m:
                years.add(int(m.group(1)))
            else:
                lits.add(norm_value(v))
    return sorted(ents), sorted(years), sorted(lits)


def prepare_questions(split, qid2ent):
    qs = []
    for x in json.load(open(SRC / f"questions/{split}.json", encoding="utf-8")):
        ge, gy, gl = gold_of(x["Answer"], qid2ent)
        qs.append({"qid": x["Id"], "question": x["Question"], "types": x["Temporal question type"],
                   "signals": x["Temporal signal"], "source": x["Data source"], "h1": x["Data source"] in H1,
                   "answer_types": sorted({a["AnswerType"] for a in x["Answer"]}),
                   "gold_ents": ge, "gold_years": gy, "gold_lits": gl, "n_answers": len(x["Answer"])})
    save_json(qs, D / f"questions_{split}.json")
    print(f"{split} questions={len(qs)}")


def prepare(split):
    if split == "test":       # after the registration: the fact files already exist
        voc = load_json(D / "vocab.json")
        prepare_questions("test", {k: i for i, k in enumerate(voc["entity_ids"]) if re.fullmatch(r"Q\d+", k)})
        return
    D.mkdir(parents=True, exist_ok=True)
    lab = [l.rstrip("\n").split("\t") for l in open(SRC / "kg/full.txt", encoding="utf-8")]
    ids = [l.rstrip("\n").split("\t") for l in open(SRC / "kg/full_id.txt", encoding="utf-8")]
    assert len(lab) == len(ids)
    ent, ent_lab, pred, pred_lab = {}, [], {}, []
    S, P, O, ST, EN, sents = [], [], [], [], [], []
    for (sl, pl, ol, a, b), (si, pi, oi, a2, b2) in zip(lab, ids):
        assert (a, b) == (a2, b2)
        for x, xl in ((si, sl), (oi, ol)):
            if x not in ent:
                ent[x] = len(ent); ent_lab.append(xl)
        if pi not in pred:
            pred[pi] = len(pred); pred_lab.append(pl)
        S.append(ent[si]); P.append(pred[pi]); O.append(ent[oi]); ST.append(int(a)); EN.append(int(b))
        sents.append(f"{sl} {pl} {ol} {time_text(int(a), int(b))}".strip())
    np.savez(D / "facts.npz", s_id=np.array(S, np.int32), p_id=np.array(P, np.int32), o_id=np.array(O, np.int32),
             start=np.array(ST, np.int32), end=np.array(EN, np.int32))
    save_json({"entity_ids": list(ent), "entities": ent_lab, "predicate_ids": list(pred), "predicates": pred_lab},
              D / "vocab.json")
    with open(D / "sentences.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(sents) + "\n")
    prepare_questions("dev", {k: v for k, v in ent.items() if re.fullmatch(r"Q\d+", k)})
    print(f"facts={len(S)} entities={len(ent)} predicates={len(pred)}")
    print("examples:", sents[:3])


# ----------------------------------------------------------------------------------------------------------- dev
import unicodedata  # noqa: E402

ROMAN = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6", "vii": "7", "viii": "8", "ix": "9", "x": "10"}
STOP = {"the", "of", "a", "an", "s", "and", "in", "on", "at", "for", "to", "de", "la", "le"}
TIME_Q = re.compile(r"\b(?:when|since|on what date|what date|what year|which year)\s*[?.]?$|^(?:give|tell|provide|state|mention|name)(?: me| us)? (?:the )?(?:date|time|year|end time|start time|point|period)|^(?:what|which) (?:is|was|are|were) (?:the )?(?:date of birth|date of death|publication date|point in time|start time|end time)|^(when\b|since when|from when|(?:in |during |for )?(?:what|which) (?:year|years|date|day|time|"
                    r"decade|century)\b|on (?:what|which) (?:date|day)|at what time|(?:what|which) (?:is|was) the "
                    r"(?:start|end|starting|ending|point in|finish)(?: and (?:end|finish))? (?:time|date)|"
                    r"(?:what|which) (?:is|was) the date)", re.I)
END_CUE = re.compile(r"\b(end|ended|ending|finish|finished|stop|stopped|leave|left|until|dissolved|abolished|"
                     r"retire|retired)\b", re.I)
YEAR = re.compile(r"(?<![\d.])(?:\d{1,2}[-/]\d{1,2}[-/](\d{4})|(\d{4})-\d{1,2}-\d{1,2}|(1[0-9]{3}|20[0-2][0-9]))(?![\d])")
YEAR_REL = re.compile(r"\b(before|prior to|after|since|following|until|till|between|from)\s+(?:the\s+)?(?:year\s+)?$",
                      re.I)
CONNECTIVE = re.compile(r"\b(before|prior to|after|following|since|during|while|when|until|till)\b", re.I)
ORD = {"first": 1, "1st": 1, "earliest": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4,
       "fifth": 5, "5th": 5, "last": -1, "latest": -1, "final": -1, "most recent": -1, "newest": -1, "recent": -1}
ORD_RX = re.compile(r"\b(most recent|first|1st|earliest|second|2nd|third|3rd|fourth|4th|fifth|5th|last|latest|final|"
                    r"newest|recent)\b", re.I)
EVENT_START = {"start time", "point in time", "inception", "date of birth", "publication date", "work period (start)",
               "date of first performance", "date of official opening"}
EVENT_END = {"end time", "point in time", "date of death", "dissolved, abolished or demolished date",
             "work period (end)"}
NARROW = {"start time", "end time", "point in time"}
NEG, POS = -10 ** 6, 10 ** 6


def stems(text: str) -> list[str]:
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    out = []
    for w in re.sub(r"[^\w\s]", " ", t).split():
        w = ROMAN.get(w, w)
        if len(w) > 3 and w.endswith("s"):
            w = w[:-1]
        out.append(w)
    return out


class Linker:
    """Entities whose label stems all occur, in order and contiguous, in the question: first among the entities of the
    top-50 retrieved facts, then (for spans not covered) among all KG labels with an exact n-gram match. Labels made only
    of frequent question words or digits are never linked: one-word labels whose stem is in more than 0.3% of the dev
    questions ('time', 'position', 'victor'), longer labels whose words are all in more than 2% ('start time')."""

    def __init__(self, labels, is_q, common, very_common):
        self.labels, self.is_q, self.common, self.very = labels, is_q, common, very_common
        self.lab_stems = [tuple(stems(x)) for x in labels]
        self.index = collections.defaultdict(list)
        for e, t in enumerate(self.lab_stems):
            if is_q[e] and self.linkable(t):
                self.index[t].append(e)
        self.maxw = min(12, max(len(t) for t in self.index))

    def linkable(self, t):
        if not t or len(" ".join(t)) < 3:
            return False
        content = [w for w in t if w not in STOP]
        if not content or all(w.isdigit() for w in content):
            return False
        if len(content) == 1:
            return content[0] not in self.common
        return not all(w in self.very or w.isdigit() for w in content)

    def spans(self, qst, ents):
        out = []
        for e in ents:
            t = self.lab_stems[e]
            if not self.linkable(t):
                continue
            for i in range(len(qst) - len(t) + 1):
                if tuple(qst[i:i + len(t)]) == t:
                    out.append((i, i + len(t), e)); break
        return out

    def link(self, question, pool_ents):
        qst = stems(question)
        cand = self.spans(qst, [e for e in pool_ents if self.is_q[e]])
        for i in range(len(qst)):
            for j in range(i + 1, min(len(qst), i + self.maxw) + 1):
                for e in self.index.get(tuple(qst[i:j]), ())[:3]:
                    cand.append((i, j, e))
        # keep the longest non-overlapping spans; pool entities first among equal spans
        pool_set = set(pool_ents)
        cand.sort(key=lambda m: (-(m[1] - m[0]), m[2] not in pool_set, m[0]))
        taken, out = [], []
        for i, j, e in cand:
            if any(i < b and a < j for a, b in taken):
                if any((a, b) == (i, j) for a, b in taken) and e in pool_set:
                    out.append((i, j, e))      # same span, several pool entities (homonyms): keep all
                continue
            taken.append((i, j)); out.append((i, j, e))
        return qst, sorted(out)


def interval(st, en):
    a = np.where(st == UNK_START, NEG, st).astype(np.int64)
    b = np.where(en == OPEN_END, POS, en).astype(np.int64)
    return a, b


def window_mask(kind, y1, y2, a, b, untimed, after_mode):
    if kind == "overlap":
        m = (a <= y2) & (b >= y1)
    elif kind == "before":
        m = a < y1
    else:   # after
        m = (b > y2) if after_mode == "end" else (a >= y2)
    return m | untimed


def stated_years(question, qst_spans_chars):
    """[(kind, y1, y2)] for years written in the question outside entity mentions."""
    out = []
    for m in YEAR.finditer(question):
        if any(a <= m.start() < b for a, b in qst_spans_chars):
            continue
        y = int(next(g for g in m.groups() if g))
        pre = question[:m.start()]
        r = YEAR_REL.search(pre[-25:])
        rel = r.group(1).lower() if r else ""
        if rel in ("before", "prior to", "until", "till"):
            out.append(("before", y, y))
        elif rel in ("after", "since", "following"):
            out.append(("after", y, y))
        else:
            out.append(("overlap", y, y))
    # 'between Y1 and Y2' / 'from Y1 to Y2' -> one overlap range
    rng = re.search(r"\b(?:between|from)\s+(\d{4})\s+(?:and|to|-)\s+(\d{4})\b", question)
    if rng:
        y1, y2 = sorted((int(rng.group(1)), int(rng.group(2))))
        out = [c for c in out if not (c[1] in (y1, y2))] + [("overlap", y1, y2)]
    return out


def char_spans(question, qst, spans):
    """Map token spans of the stemmed question back to character offsets (approximate, by token order)."""
    toks = [(m.start(), m.end()) for m in re.finditer(r"\w+", question)]
    out = []
    for i, j, e in spans:
        if j - 1 < len(toks):
            out.append((toks[i][0], toks[j - 1][1]))
    return out


def run_dev(args):
    from tear.evaluation.significance import mcnemar, paired_bootstrap
    import pandas as pd
    f = np.load(D / "facts.npz"); voc = load_json(D / "vocab.json")
    S, P, O = f["s_id"].astype(np.int64), f["p_id"].astype(np.int64), f["o_id"].astype(np.int64)
    A, B = interval(f["start"], f["end"])
    untimed_all = (f["start"] == UNK_START) & (f["end"] == OPEN_END)
    labels, plabels = voc["entities"], voc["predicates"]
    is_q = np.array([bool(re.fullmatch(r"Q\d+", x)) for x in voc["entity_ids"]])
    lit_norm = [norm_value(x) for x in labels]
    sp = args.split
    qs = load_json(D / f"questions_{sp}.json")
    ids = np.load(D / f"top1000_{sp}_ids.npy"); sims = np.load(D / f"top1000_{sp}_scores.npy").astype(np.float32)
    qemb = np.load(D / f"q_emb_{sp}.npy"); femb = np.load(D / "fact_emb.npy", mmap_mode="r")
    by_s = collections.defaultdict(list); by_o = collections.defaultdict(list)
    for i, (s, o) in enumerate(zip(S, O)):
        by_s[int(s)].append(i); by_o[int(o)].append(i)
    ev_pred = {i for i, p in enumerate(plabels) if p == "significant event"}
    dev_qs = load_json(D / "questions_dev.json")      # word frequencies always from the dev questions (frozen)
    df_ = collections.Counter(w for q in dev_qs for w in set(stems(q["question"])))
    linker = Linker(labels, is_q, {w for w, c in df_.items() if c > 0.003 * len(dev_qs)},
                    {w for w, c in df_.items() if c > 0.02 * len(dev_qs)})
    K = 15
    rows, tops, diag = [], collections.defaultdict(list), []
    for qi, q in enumerate(qs):
        if q["n_answers"] == 0:
            continue
        text = q["question"]
        cand = ids[qi]; sc = sims[qi].copy()
        pool_ents = list(dict.fromkeys(int(x) for f_ in cand[:50] for x in (S[f_], O[f_])))
        qst, spans = linker.link(text, pool_ents)
        qents = {e for _, _, e in spans}
        cs = char_spans(text, qst, spans)
        is_time = bool(TIME_Q.search(text))
        end_cue = bool(END_CUE.search(text))
        a, b, unt = A[cand], B[cand], untimed_all[cand]
        # ---- stated years
        win_date = np.ones(len(cand), bool); n_date = 0
        sy = stated_years(text, cs)
        if args.date_mode == "single" and len(sy) > 1:
            sy = []
        for kind, y1, y2 in sy:
            win_date &= window_mask(kind, y1, y2, a, b, unt, args.after_mode); n_date += 1
        # ---- anchored constraint: connective (not question-initial) + an entity mentioned after it
        win_ag = np.ones(len(cand), bool); ag_info = None
        for m in CONNECTIVE.finditer(text):
            if m.start() < 6 and m.group(1).lower() == "when":
                continue
            after_tok = len(re.findall(r"\w+", text[:m.end()]))
            anc = [e for i, j, e in spans if i >= after_tok]
            main = [e for i, j, e in spans if j <= after_tok]
            if not anc:
                continue
            if YEAR.match(text[m.end():].strip()):
                continue    # 'before 1990' is a stated year
            e = anc[0]
            fs = np.array(sorted(set(by_s[e]) | set(by_o[e])), np.int64)
            fs = fs[~untimed_all[fs]]
            if not len(fs):
                continue
            ra = rb = None
            if args.anchor_mode == "event_then_best":
                evs = fs[np.isin(P[fs], list(ev_pred)) & (S[fs] == e)]
                es, ee = (EVENT_START, EVENT_END) if args.event_types == "wide" else (NARROW, NARROW)
                st_ = [int(A[x]) for x in evs if labels[O[x]] in es and A[x] != NEG]
                en_ = [int(B[x]) for x in evs if labels[O[x]] in ee and B[x] != POS]
                if st_ or en_:
                    ra = min(st_ or en_); rb = max(en_ or st_)
            if ra is None:
                if main:   # prefer facts of the anchor that also hold a main-clause entity
                    both = fs[np.isin(S[fs], main) | np.isin(O[fs], main)]
                    fs = both if len(both) else fs
                best = fs[int(np.argmax(np.asarray(femb[fs]) @ qemb[qi]))]
                ra, rb = int(A[best]), int(B[best])
                ra = rb if ra == NEG else ra; rb = ra if rb == POS else rb
            c = m.group(1).lower()
            kind = "before" if c in ("before", "prior to", "until", "till") else (
                "after" if c in ("after", "following", "since") else "overlap")
            win_ag &= window_mask(kind, ra, rb, a, b, unt, args.after_mode)
            ag_info = (c, labels[e], ra, rb)
            break
        # ---- rankings over the pool
        qe_arr = np.array(sorted(qents), np.int64)
        atc_pen = unt if is_time else (np.isin(S[cand], qe_arr) & np.isin(O[cand], qe_arr))

        def order(mask, atc=False):
            s2 = sc * np.where(atc_pen, args.lam1, 1.0).astype(np.float32) if atc else sc.copy()
            s2[~mask] -= 10.0
            return cand[np.argsort(-s2, kind="stable")]
        rank = {"none": cand, "atc": order(np.ones(len(cand), bool), True), "date": order(win_date),
                "ag": order(win_ag), "date_ag": order(win_date & win_ag), "date_ag_atc": order(win_date & win_ag, True)}
        # ---- ordinal: group of (fixed entity, side, predicate) read from the KG, chosen by start year
        om = ORD_RX.search(text)
        qst_set = set(qst)

        def overlap(e):
            t = [w for w in linker.lab_stems[e] if w not in STOP]
            return sum(w in qst_set for w in t) / len(t) if t else 0.0

        def apply_ord(base):
            if not om or any(a_ <= om.start() < b_ for a_, b_ in cs):
                return base, None
            k = ORD[om.group(1).lower()]
            if args.ord_pivot == "qent":
                piv = next((x for x in base[:10] if S[x] in qents or O[x] in qents), None)
                if piv is None:
                    return base, None
                side_s = S[piv] in qents
            else:   # the first of the top-5 with a known start; the side mentioned more in the question stays fixed
                piv = next((x for x in base[:5] if A[x] != NEG), None)
                if piv is None:
                    return base, None
                os_, oo = overlap(int(S[piv])), overlap(int(O[piv]))
                if max(os_, oo) == 0:
                    return base, None
                side_s = os_ > oo
            e, p = (S[piv], P[piv]) if side_s else (O[piv], P[piv])
            grp = np.array([x for x in (by_s[int(e)] if side_s else by_o[int(e)]) if P[x] == p], np.int64)
            ga, gb = A[grp], B[grp]
            keep = ga != NEG
            for kind, y1, y2 in sy:    # the stated window also restricts the group
                keep &= window_mask(kind, y1, y2, ga, gb, untimed_all[grp], args.after_mode)
            grp, ga = grp[keep], ga[keep]
            if len(grp) < 2:
                return base, None
            o_ = np.lexsort((grp, ga))
            pick = grp[o_[k - 1]] if 0 < k <= len(grp) else (grp[o_[-1]] if k == -1 else None)
            if pick is None:
                return base, None
            return np.concatenate([[pick], base[base != pick]]), (om.group(1).lower(), plabels[p], len(grp))
        rank["final"], ord_info = apply_ord(rank["date_ag"])
        rank["final_atc"], _ = apply_ord(rank["date_ag_atc"])
        o1, _ = apply_ord(cand)
        rank["ord_only"] = o1
        # ---- reading and scoring
        gold_e, gold_y, gold_l = set(q["gold_ents"]), set(q["gold_years"]), set(q["gold_lits"])

        def read(fid):
            if is_time:
                y = int(B[fid]) if (end_cue and B[fid] != POS) else (int(A[fid]) if A[fid] != NEG else int(B[fid]))
                return ("y", y)
            s_, o_ = int(S[fid]), int(O[fid])
            e = s_ if (o_ in qents and s_ not in qents) else o_
            return ("e", e)

        def correct(r):
            if r[0] == "y":
                return r[1] in gold_y
            return r[1] in gold_e or lit_norm[r[1]] in gold_l

        def covered(top):
            for x in top:
                if int(S[x]) in gold_e or int(O[x]) in gold_e or lit_norm[int(O[x])] in gold_l:
                    return True
                if gold_y and (int(A[x]) in gold_y or int(B[x]) in gold_y):
                    return True
            return False
        row = {"qid": q["qid"], "h1": q["h1"], "type": q["types"][0], "source": q["source"], "is_time": is_time,
               "n_links": len(qents), "date_rule": n_date > 0, "ag_rule": ag_info is not None,
               "ord_rule": ord_info is not None,
               "gold_time": bool(gold_y) and not gold_e and not gold_l}
        for nm, r in rank.items():
            row[f"hit_{nm}"] = correct(read(int(r[0])))
            row[f"cov_{nm}"] = covered(r[:K])
        rows.append(row)
        if ag_info or ord_info:
            diag.append({"qid": q["qid"], "question": text, "ag": ag_info, "ord": ord_info,
                         "links": [labels[e] for e in qents], "hit_none": row["hit_none"], "hit_final": row["hit_final"]})
    df = pd.DataFrame(rows)
    tag = f"_{args.tag}" if args.tag else ""
    df.to_csv(RESULTS / f"timeq_{sp}_rows{tag}.csv", index=False)
    save_json(diag, RESULTS / f"timeq_{sp}_diag{tag}.json")
    names = ["none", "atc", "date", "ag", "ord_only", "date_ag", "final", "final_atc"]
    out = []
    for gname, m in (("all", np.ones(len(df), bool)), ("H1", df.h1.values), ("H2/H3", ~df.h1.values),
                     *[(f"type={t}", (df.type == t).values) for t in ("Explicit", "Implicit", "Temp.Ans", "Ordinal")]):
        for nm in names:
            out.append({"group": gname, "n": int(m.sum()), "setting": nm, "hit1": df[f"hit_{nm}"][m].mean(),
                        "cov15": df[f"cov_{nm}"][m].mean()})
    tab = pd.DataFrame(out)
    tab.to_csv(RESULTS / f"timeq_{sp}_summary{tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print(tab.pivot_table(index="group", columns="setting", values="hit1", sort=False).round(4)[names].to_string())
    print(tab.pivot_table(index="group", columns="setting", values="cov15", sort=False).round(4)[names].to_string())
    sig = []
    for gname, m in (("all", np.ones(len(df), bool)), ("H1", df.h1.values), ("H2/H3", ~df.h1.values)):
        for nm in names[1:]:
            bs = paired_bootstrap(df.hit_none[m].values, df[f"hit_{nm}"][m].values)
            mc = mcnemar(df.hit_none[m].values, df[f"hit_{nm}"][m].values)
            sig.append({"group": gname, "run": nm, "vs": "none", "n": int(m.sum()), "diff": bs["diff"],
                        "ci_low": bs["ci_low"], "ci_high": bs["ci_high"], "mcnemar_p": mc["p_value"],
                        "none_wrong_run_right": mc["n01"], "none_right_run_wrong": mc["n10"]})
            if nm in ("final", "final_atc"):
                print(f"{nm} - none ({gname}, n={int(m.sum())}): {bs['diff']:+.4f} [{bs['ci_low']:+.4f}, "
                      f"{bs['ci_high']:+.4f}] McNemar p={mc['p_value']:.2g}")
    pd.DataFrame(sig).to_csv(RESULTS / f"timeq_{sp}_significance{tag}.csv", index=False)
    print("rules fired: date", df.date_rule.mean().round(3), "ag", df.ag_rule.mean().round(3), "ord",
          df.ord_rule.mean().round(3), "| time-question rule vs gold:",
          ((df.is_time == df.gold_time).mean()).round(3), "| linked >=1:", (df.n_links > 0).mean().round(3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--after_mode", choices=["start", "end"], default="end")
    ap.add_argument("--anchor_mode", choices=["event_then_best", "best"], default="event_then_best")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--date_mode", choices=["all", "single"], default="single",
                    help="stated years: every one restricts the window, or only a question with a single one")
    ap.add_argument("--event_types", choices=["wide", "narrow"], default="narrow",
                    help="anchor dates from 'significant event' facts: wide (also birth, death, inception, publication) "
                         "or narrow (start time, end time, point in time)")
    ap.add_argument("--ord_pivot", choices=["qent", "overlap"], default="qent")
    ap.add_argument("--lam1", type=float, default=0.8, help="ATC factor (fixed a priori in the paper)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.prepare:
        prepare(args.split)
    elif args.dev:
        run_dev(args)


if __name__ == "__main__":
    main()
