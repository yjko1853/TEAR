"""Markdown tables of the experiment-4 section, read from results/kg_reader/*.csv (no number is typed by hand).
Usage: .venv/bin/python -I scripts/48_kg_reader_tables.py results/kg_reader > tables.md
Rows of a list a reader has not read completely are absent from the CSVs and are skipped here."""
import sys
import pandas as pd

R = sys.argv[1].rstrip("/") + "/"
S = pd.read_csv(R + "summary.csv"); P = pd.read_csv(R + "paired.csv")
F = pd.read_csv(R + "vs_first_fact.csv"); V = pd.read_csv(R + "vs_timer4.csv"); B = pd.read_csv(R + "between_readers.csv")
NAME = {"none": "재랭킹 없음", "hardwindow": "Hard window", "tear_window": "TEAR+window",
        "hardwindow_date": "Hard window(기간 확장)", "tear_window_date": "TEAR+window(기간 확장)",
        "kgp_tear_window_date": "첫 단계 GC", "kgx0_tear_window_date": "TEAR+GC",
        "kgx_tear_window_date": "TEAR+GC(KG 순서)", "kgp_hardwindow_date": "Hard window+첫 단계 GC",
        "kgx0_hardwindow_date": "Hard window+GC"}
KGP, FIN, R1 = "kgp_tear_window_date", "kgx0_tear_window_date", "kgx_tear_window_date"
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def f4(x): return "%.4f" % x
def f3(x): return "%.3f" % x
def sg(x, d=4):
    s = ("%+." + str(d) + "f") % x
    if float(s) == 0: return ("%." + str(d) + "f") % 0
    return s.replace("-", "−")
def ci(lo, hi, d=4):
    f = "%." + str(d) + "f"
    return "[" + (f % lo).replace("-", "−") + ", " + (f % hi).replace("-", "−") + "]"
def pv(p):
    if pd.isna(p): return "해당 없음"
    if p < 1e-300: return "10⁻³⁰⁰ 미만"
    if p >= 0.01: return "%.2f" % p
    if p >= 0.0001: return "%.4f" % p
    m, e = ("%.1e" % p).split("e")
    return f"{m} × 10{str(int(e)).translate(SUP)}"
def n_(x): return f"{int(x):,}"
def one(df, **kw):
    m = pd.Series(True, index=df.index)
    for k, v in kw.items(): m &= df[k] == v
    r = df[m]
    return None if len(r) == 0 else r.iloc[0]
def table(head, rows):
    print("| " + " | ".join(head) + " |"); print("|" + "---|" * len(head))
    for r in rows: print("| " + " | ".join(r) + " |")
    print()


# ---- T1: rates
print("### T1 조건별 정답률\n")
rows = []
for sysname, panel, sets in [("7B", 6000, ["none", "tear_window", "hardwindow_date", "tear_window_date", "kgp_hardwindow_date",
                                           "kgx0_hardwindow_date", KGP, FIN, R1]),
                             ("14B", 1200, ["none", "tear_window", "hardwindow_date", "tear_window_date", KGP, FIN])]:
    for s in sets:
        a = one(S, panel=panel, system=sysname, setting=s, group_type="all")
        w = one(S, panel=panel, system=sysname, setting=s, group_type="reweighted", group="test distribution")
        if a is None: continue
        big = s.startswith("kg")
        rows.append([sysname, n_(panel), NAME[s], f4(a.strict) + (" " + ci(a.strict_ci_low, a.strict_ci_high) if big else ""),
                     f4(w.strict) + (" " + ci(w.strict_ci_low, w.strict_ci_high) if big else ""),
                     f4(a["list"]) + (" " + ci(a.list_ci_low, a.list_ci_high) if big else ""),
                     f4(w["list"]) + (" " + ci(w.list_ci_low, w.list_ci_high) if big else "")])
for panel in (6000, 1200):
    for s in ["tear_window_date", KGP, FIN, R1, "hardwindow_date", "kgp_hardwindow_date", "kgx0_hardwindow_date"]:
        a = one(S, panel=panel, system="first fact", setting=s, group_type="all")
        w = one(S, panel=panel, system="first fact", setting=s, group_type="reweighted", group="test distribution")
        if a is None: continue
        rows.append(["1위 사실(독해기 없음)", n_(panel), NAME[s], f4(a.strict) + " " + ci(a.strict_ci_low, a.strict_ci_high),
                     f4(w.strict) + " " + ci(w.strict_ci_low, w.strict_ci_high), "해당 없음", "해당 없음"])
for panel in (6000, 1200):
    a = one(S, panel=panel, system="TimeR4", group_type="all")
    w = one(S, panel=panel, system="TimeR4", group_type="reweighted", group="test distribution")
    rows.append(["TimeR4(미세조정 검색기, GPT-3.5 재작성, 미세조정 독해기)", n_(panel), "공개 예측",
                 f4(a.strict) + " " + ci(a.strict_ci_low, a.strict_ci_high), f4(w.strict) + " " + ci(w.strict_ci_low, w.strict_ci_high),
                 f4(a["list"]) + " " + ci(a.list_ci_low, a.list_ci_high), f4(w["list"]) + " " + ci(w.list_ci_low, w.list_ci_high)])
table(["시스템", "문항 수", "조건", "strict, 표본 평균", "strict, 재가중", "list, 표본 평균", "list, 재가중"], rows)

# ---- T2: paired, strict
print("### T2 대응 비교(strict)\n")
rows = []
pairs = [("tear_window_date", KGP), (KGP, FIN), ("tear_window_date", FIN), ("tear_window", FIN), ("none", FIN),
         ("tear_window", KGP), ("none", KGP), (FIN, R1), ("kgp_hardwindow_date", KGP), ("kgx0_hardwindow_date", FIN),
         ("hardwindow_date", "kgx0_hardwindow_date"), ("hardwindow_date", "tear_window_date")]
for b, s in pairs:
    for rd, panel, lab in [("7B", 6000, "7B(6,000문항)"), ("14B", 1200, "14B(1,200문항)"), ("first fact", 6000, "1위 사실(6,000문항)")]:
        a = one(P, panel=panel, reader=rd, measure="strict", baseline=b, setting=s, group_type="all")
        w = one(P, panel=panel, reader=rd, measure="strict", baseline=b, setting=s, group_type="reweighted", group="test distribution")
        if a is None: continue
        rows.append([f"{NAME[s]} − {NAME[b]}", lab, sg(a["diff"]), ci(a.ci_low, a.ci_high), pv(a.mcnemar_p),
                     f"{n_(a.gains)} / {n_(a.losses)}", sg(w["diff"]) + " " + ci(w.ci_low, w.ci_high)])
table(["비교", "답을 낸 주체", "차이", "95% 구간", "McNemar p", "새로 맞힌 문항 / 새로 틀린 문항", "재가중 차이와 95% 구간"], rows)

# ---- T3: reader vs first fact of the same list
print("### T3 독해기와 같은 목록의 1위 사실\n")
rows = []
for s in [KGP, FIN]:
    for rd, panel, lab in [("7B", 6000, "7B(6,000문항)"), ("14B", 1200, "14B(1,200문항)")]:
        for gt, g, gl in [("reweighted", "test distribution", "전체, 재가중(등록된 판정 기준)"), ("all", "all", "전체, 표본 평균"),
                          ("reweighted", "Multiple", "다중, 재가중"), ("reweighted", "Single", "단일, 재가중")]:
            x = one(F, panel=panel, reader=rd, reader_setting=s, fact_setting=s, measure="strict", group_type=gt, group=g)
            if x is None: continue
            cnt = "해당 없음" if pd.isna(x.reader_only) else f"{n_(x.reader_only)} / {n_(x.fact_only)}"
            rows.append([NAME[s], lab, gl, f4(x.first_fact), f4(x.reader_value), sg(x["diff"]), ci(x.ci_low, x.ci_high), cnt])
table(["목록", "독해기", "집단", "1위 사실", "독해기", "차이", "95% 구간", "독해기만 맞힌 문항 / 1위 사실만 맞힌 문항"], rows)

# ---- T4: against TimeR4
print("### T4 TimeR4 공개 예측과의 비교\n")
rows = []
for sysname, panel, lab in [("7B", 6000, "7B(6,000문항)"), ("14B", 1200, "14B(1,200문항)"), ("first fact", 6000, "1위 사실(6,000문항)"),
                            ("first fact", 1200, "1위 사실(1,200문항)")]:
    for s in ["tear_window_date", KGP, FIN]:
        for m, ml in ([("strict", "strict"), ("list", "list")] if sysname != "first fact" else
                      [("exact_vs_strict", "1위 사실 대 strict"), ("exact_vs_list", "1위 사실 대 list")]):
            w = one(V, panel=panel, system=sysname, setting=s, measure=m, group_type="reweighted", group="test distribution")
            a = one(V, panel=panel, system=sysname, setting=s, measure=m, group_type="all")
            if w is None: continue
            rows.append([lab, NAME[s], ml, f4(w.ours), f4(w.timer4), sg(w["diff"]) + " " + ci(w.ci_low, w.ci_high),
                         sg(a["diff"]) + " " + ci(a.ci_low, a.ci_high), pv(a.mcnemar_p), f"{n_(a.ours_only)} / {n_(a.timer4_only)}"])
table(["답을 낸 주체", "조건", "척도", "본 연구, 재가중", "TimeR4, 재가중", "재가중 차이와 95% 구간(등록된 판정 기준)",
       "표본 평균 차이와 95% 구간", "McNemar p", "본 연구만 맞힌 문항 / TimeR4만 맞힌 문항"], rows)

# ---- T5, T6: by group
GR = [("qtype", "after_first", "after_first"), ("qtype", "before_last", "before_last"), ("qtype", "equal_multi", "equal_multi"),
      ("qtype", "before_after", "before_after"), ("qtype", "equal", "equal"), ("qtype", "first_last", "first_last"),
      ("qlabel", "Multiple", "다중(Multiple)"), ("qlabel", "Single", "단일(Single)"), ("answer_type", "entity", "개체 답"),
      ("answer_type", "time", "시간 답")]
for rd, panel in [("7B", 6000), ("14B", 1200)]:
    print(f"### T{5 if rd == '7B' else 6} 유형별 결과, {rd}, {panel}\n")
    top = FIN if one(S, panel=panel, system=rd, setting=FIN, group_type="all") is not None else KGP
    rows = []
    for gt, g, gl in GR:
        def v(system, setting, col="strict"):
            x = one(S, panel=panel, system=system, setting=setting, group_type=gt, group=g)
            return None if x is None else x[col]
        d = 3 if gt == "qtype" else 4
        fx = (lambda z: "해당 없음" if z is None else ("%." + str(d) + "f") % z)
        n = one(S, panel=panel, system="first fact", setting=KGP, group_type=gt, group=g).n
        t = one(S, panel=panel, system="TimeR4", group_type=gt, group=g)
        ds = one(V, panel=panel, system=rd, setting=top, measure="strict", group_type=gt, group=g)
        dl = one(V, panel=panel, system=rd, setting=top, measure="list", group_type=gt, group=g)
        row = [gl, n_(n), fx(v(rd, "tear_window_date")), fx(v(rd, KGP))]
        if top == FIN: row.append(fx(v(rd, FIN)))
        row += [fx(v("first fact", top)), fx(t.strict), sg(ds["diff"], d) + " " + ci(ds.ci_low, ds.ci_high, d),
                fx(v(rd, top, "list")), fx(t["list"]), sg(dl["diff"], d) + " " + ci(dl.ci_low, dl.ci_high, d)]
        rows.append(row)
    head = ["구분", "n", f"{rd} TEAR+window(기간 확장), strict", f"{rd} 첫 단계 GC, strict"]
    if top == FIN: head.append(f"{rd} TEAR+GC, strict")
    head += [f"{NAME[top]}의 1위 사실", "TimeR4, strict", "strict 차이", f"{rd} {NAME[top]}, list", "TimeR4, list", "list 차이"]
    table(head, rows)

# ---- between readers on the 1,200 questions
print("### 두 독해기, 1,200문항\n")
rows = []
for s in ["tear_window_date", KGP, FIN]:
    for gt, g, gl in [("all", "all", "표본 평균"), ("reweighted", "test distribution", "재가중")]:
        x = one(B, panel=1200, setting=s, measure="strict", group_type=gt, group=g)
        if x is None: continue
        rows.append([NAME[s], gl, f4(x.r7b), f4(x.r14b), sg(x["diff"]) + " " + ci(x.ci_low, x.ci_high)])
table(["목록", "값", "7B", "14B", "14B − 7B와 95% 구간"], rows)

# ---- list measure, main pairs
print("### 대응 비교(list)\n")
rows = []
for b, s_ in [("tear_window_date", KGP), (KGP, FIN), ("tear_window_date", FIN), (FIN, R1)]:
    for rd, panel, lab in [("7B", 6000, "7B(6,000문항)"), ("14B", 1200, "14B(1,200문항)")]:
        a = one(P, panel=panel, reader=rd, measure="list", baseline=b, setting=s_, group_type="all")
        w = one(P, panel=panel, reader=rd, measure="list", baseline=b, setting=s_, group_type="reweighted", group="test distribution")
        if a is None: continue
        rows.append([f"{NAME[s_]} − {NAME[b]}", lab, sg(a["diff"]), ci(a.ci_low, a.ci_high), pv(a.mcnemar_p),
                     f"{n_(a.gains)} / {n_(a.losses)}", sg(w["diff"]) + " " + ci(w.ci_low, w.ci_high)])
table(["비교", "독해기", "차이", "95% 구간", "McNemar p", "새로 맞힌 문항 / 새로 틀린 문항", "재가중 차이와 95% 구간"], rows)

# ---- Multiple / Single reweighted for main pairs (strict)
print("### 다중·단일 재가중 차이(strict)\n")
rows = []
for b, s_ in [("tear_window_date", KGP), (KGP, FIN), ("tear_window_date", FIN)]:
    for rd, panel, lab in [("7B", 6000, "7B"), ("14B", 1200, "14B"), ("first fact", 6000, "1위 사실(6,000)")]:
        r = [f"{NAME[s_]} − {NAME[b]}", lab]
        for g in ("Multiple", "Single"):
            w = one(P, panel=panel, reader=rd, measure="strict", baseline=b, setting=s_, group_type="reweighted", group=g)
            r.append("없음" if w is None else sg(w["diff"]) + " " + ci(w.ci_low, w.ci_high))
        rows.append(r)
table(["비교", "주체", "다중, 재가중", "단일, 재가중"], rows)

# ---- post hoc: changed lists
import os
if os.path.exists(R + "posthoc_changed_lists.csv"):
    C = pd.read_csv(R + "posthoc_changed_lists.csv"); G = pd.read_csv(R + "posthoc_reader_given_first_fact.csv")
    print("### 사후: 목록이 바뀐 문항\n")
    rows = []
    for old_, new_ in [("tear_window_date", KGP), (KGP, FIN), ("tear_window_date", FIN)]:
        for panel, sy, lab in [(6000, "first fact", "1위 사실"), (6000, "7B", "7B"), (1200, "first fact", "1위 사실"), (1200, "7B", "7B"), (1200, "14B", "14B")]:
            for part, pl in [("top-15 changed", "바뀐 문항"), ("top-15 unchanged", "바뀌지 않은 문항")]:
                x = one(C, panel=panel, old=old_, new=new_, system=sy, part=part)
                if x is None: continue
                rows.append([f"{NAME[old_]} → {NAME[new_]}", n_(panel), pl, n_(x.n), lab, f4(x.strict_old), f4(x.strict_new),
                             f"{n_(x.gains)} / {n_(x.losses)}"])
    table(["목록의 변화", "문항 수", "구분", "n", "답을 낸 주체", "이전 목록", "새 목록", "새로 맞힌 문항 / 새로 틀린 문항"], rows)
    rows = []
    for old_, new_ in [("tear_window_date", KGP), (KGP, FIN), ("tear_window_date", FIN)]:
        for panel, rd in [(6000, "7B"), (1200, "7B"), (1200, "14B")]:
            for part in ["top-15 changed", "all"]:
                a = one(G, panel=panel, old=old_, new=new_, reader=rd, part=part, first_fact="first fact right")
                b = one(G, panel=panel, old=old_, new=new_, reader=rd, part=part, first_fact="first fact wrong")
                if a is None: continue
                rows.append([f"{NAME[old_]} → {NAME[new_]}", n_(panel), rd, part, n_(a.n), f4(a.reader_strict), n_(b.n), f4(b.reader_strict)])
    table(["목록의 변화", "문항 수", "독해기", "구분", "1위 사실이 맞은 문항", "독해기 strict", "1위 사실이 틀린 문항", "독해기 strict"], rows)

# ---- T8: ATC and TR on top of the lookup with the hard window (7B, 6,000 questions)
HWF = "kgx0_hardwindow_date"
if one(S, panel=6000, system="7B", setting=HWF, group_type="all") is not None:
    print("### T8 Hard window+GC 대 TEAR+GC, 7B, 6000\n")
    rows = []
    for gt, g, gl in [("all", "all", "전체, 표본 평균"), ("reweighted", "test distribution", "전체, 재가중"),
                      ("reweighted", "Multiple", "다중, 재가중"), ("reweighted", "Single", "단일, 재가중")] + GR:
        d = 3 if gt == "qtype" else 4
        f = (lambda z: ("%." + str(d) + "f") % z)
        x = one(P, panel=6000, reader="7B", measure="strict", baseline=HWF, setting=FIN, group_type=gt, group=g)
        y = one(P, panel=6000, reader="first fact", measure="strict", baseline=HWF, setting=FIN, group_type=gt, group=g)
        l = one(P, panel=6000, reader="7B", measure="list", baseline=HWF, setting=FIN, group_type=gt, group=g)
        rows.append([gl, n_(x.n), f(x.base), f(x.with_setting), sg(x["diff"], d) + " " + ci(x.ci_low, x.ci_high, d),
                     sg(l["diff"], d) + " " + ci(l.ci_low, l.ci_high, d),
                     f(y.base), f(y.with_setting), sg(y["diff"], d) + " " + ci(y.ci_low, y.ci_high, d)])
    table(["구분", "n", "7B Hard window+GC, strict", "7B TEAR+GC, strict", "strict 차이", "list 차이",
           "Hard window+GC의 1위 사실", "TEAR+GC의 1위 사실", "1위 사실의 차이"], rows)
    print("### T9 Hard window 대응 비교(list와 첫 단계)\n")
    rows = []
    for b, s_ in [("kgp_hardwindow_date", KGP), (HWF, FIN), ("hardwindow_date", HWF), ("kgp_hardwindow_date", HWF)]:
        for m in ("strict", "list"):
            a = one(P, panel=6000, reader="7B", measure=m, baseline=b, setting=s_, group_type="all")
            w = one(P, panel=6000, reader="7B", measure=m, baseline=b, setting=s_, group_type="reweighted", group="test distribution")
            if a is None: continue
            mu = one(P, panel=6000, reader="7B", measure=m, baseline=b, setting=s_, group_type="reweighted", group="Multiple")
            si = one(P, panel=6000, reader="7B", measure=m, baseline=b, setting=s_, group_type="reweighted", group="Single")
            rows.append([f"{NAME[s_]} − {NAME[b]}", m, sg(a["diff"]) + " " + ci(a.ci_low, a.ci_high), pv(a.mcnemar_p), f"{n_(a.gains)} / {n_(a.losses)}",
                         sg(w["diff"]) + " " + ci(w.ci_low, w.ci_high), sg(mu["diff"]) + " " + ci(mu.ci_low, mu.ci_high), sg(si["diff"]) + " " + ci(si.ci_low, si.ci_high)])
    table(["비교", "척도", "차이와 95% 구간", "McNemar p", "새로 맞힌 문항 / 새로 틀린 문항", "재가중", "다중, 재가중", "단일, 재가중"], rows)
    print("### T10 Hard window 목록의 TimeR4 비교와 1위 사실 비교\n")
    rows = []
    for s_ in ["kgp_hardwindow_date", HWF]:
        for m in ("strict", "list"):
            w = one(V, panel=6000, system="7B", setting=s_, measure=m, group_type="reweighted", group="test distribution")
            if w is None: continue
            rows.append([NAME[s_], m, f4(w.ours), f4(w.timer4), sg(w["diff"]) + " " + ci(w.ci_low, w.ci_high)])
    table(["목록", "척도", "7B, 재가중", "TimeR4, 재가중", "차이"], rows)
    rows = []
    for s_ in ["kgp_hardwindow_date", HWF]:
        for gt, g in [("reweighted", "test distribution"), ("all", "all"), ("reweighted", "Multiple"), ("reweighted", "Single")]:
            x = one(F, panel=6000, reader="7B", reader_setting=s_, fact_setting=s_, measure="strict", group_type=gt, group=g)
            if x is None: continue
            rows.append([NAME[s_], g, f4(x.first_fact), f4(x.reader_value), sg(x["diff"]) + " " + ci(x.ci_low, x.ci_high)])
    table(["목록", "집단", "1위 사실", "7B", "차이"], rows)
