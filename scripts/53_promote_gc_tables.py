"""Markdown tables of the experiment-5 section (TR-promote under group completion), read from
results/promote_gc_reader/*.csv, results/promote_gc/*.csv and results/promote_gc_reader/dev_prompt/*.csv (no number is
typed by hand).
Usage: .venv/bin/python -I scripts/53_promote_gc_tables.py > tables.md"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "promote_gc_reader"
S = pd.read_csv(R / "summary.csv"); P = pd.read_csv(R / "paired.csv"); F = pd.read_csv(R / "vs_first_fact.csv")
V = pd.read_csv(R / "vs_timer4.csv")
LL = pd.read_csv(ROOT / "results" / "promote_gc" / "llmfree_multitq_orig.csv")
LP = pd.read_csv(ROOT / "results" / "promote_gc" / "pairs_multitq_orig.csv")
CV = pd.read_csv(ROOT / "results" / "promote_gc" / "coverage_multitq_orig.csv")
OLD, NEW, HW = "kgx0_tear_window_date", "kgx0_tear_window_promote_date", "kgx0_hardwindow_date"
NAME = {"tear_window_date": "TEAR+window(기간 확장)", "tear_window_promote_date": "TEAR-promote+window(기간 확장)",
        "kgp_tear_window_date": "첫 단계 GC", "kgp_tear_window_promote_date": "TEAR-promote+첫 단계 GC", OLD: "TEAR+GC",
        NEW: "TEAR-promote+GC", HW: "Hard window+GC"}
TYPES = ["equal", "before_after", "first_last", "equal_multi", "after_first", "before_last"]
GR = [("qtype", t, t + " 유형") for t in TYPES] + [("qlabel", "Single", "단일(Single), 표본 평균"), ("qlabel", "Multiple", "다중(Multiple), 표본 평균"),
                                                  ("answer_type", "entity", "개체 답"), ("answer_type", "time", "시간 답")]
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
def dc(x, d=4): return sg(x["diff"], d) + " " + ci(x.ci_low, x.ci_high, d)


# ---- E1: rates
print("### E1 조건별 정답률\n")
rows = []
for sysname, panel, sets in [("7B", 6000, [OLD, HW, NEW]), ("14B", 1200, [OLD, NEW]), ("first fact", 6000, [OLD, HW, NEW]),
                             ("first fact", 1200, [OLD, HW, NEW]), ("TimeR4", 6000, ["released"]), ("TimeR4", 1200, ["released"])]:
    for s in sets:
        a = one(S, panel=panel, system=sysname, setting=s, group_type="all"); w = one(S, panel=panel, system=sysname, setting=s, group="test distribution")
        if a is None: continue
        lab = {"first fact": "1위 사실(독해기 없음)", "TimeR4": "TimeR4 공개 예측"}.get(sysname, sysname)
        rows.append([lab, n_(panel), NAME.get(s, "공개 예측"), f4(a.strict) + " " + ci(a.strict_ci_low, a.strict_ci_high),
                     f4(w.strict) + " " + ci(w.strict_ci_low, w.strict_ci_high),
                     "해당 없음" if sysname == "first fact" else f4(a["list"]) + " " + ci(a.list_ci_low, a.list_ci_high),
                     "해당 없음" if sysname == "first fact" else f4(w["list"]) + " " + ci(w.list_ci_low, w.list_ci_high)])
table(["시스템", "문항 수", "목록", "strict, 표본 평균", "strict, 재가중", "list, 표본 평균", "list, 재가중"], rows)

# ---- E2: paired comparisons
print("### E2 대응 비교\n")
rows = []
for base, panel, rd, lab in [(OLD, 6000, "7B", "7B(6,000문항)"), (HW, 6000, "7B", "7B(6,000문항)"), (OLD, 1200, "14B", "14B(1,200문항)"),
                             (OLD, 1200, "7B", "7B(1,200문항)"), (OLD, 6000, "first fact", "1위 사실(6,000문항)"),
                             (HW, 6000, "first fact", "1위 사실(6,000문항)")]:
    for ms in (["strict"] if rd == "first fact" else ["strict", "list"]):
        x = one(P, panel=panel, reader=rd, measure=ms, baseline=base, setting=NEW, group_type="all")
        if x is None: continue
        w = one(P, panel=panel, reader=rd, measure=ms, baseline=base, setting=NEW, group="test distribution")
        rows.append([f"TEAR-promote+GC − {NAME[base]}", lab, ms, f4(x.base), f4(x.with_setting), sg(x["diff"]), ci(x.ci_low, x.ci_high),
                     pv(x.mcnemar_p), f"{n_(x.gains)} / {n_(x.losses)}", dc(w)])
table(["비교", "시스템", "척도", "기준 목록의 값", "TEAR-promote+GC의 값", "차이", "95% 구간", "McNemar p", "새로 맞힘 / 새로 틀림", "재가중 차이"], rows)

# ---- E3: by type, 7B
print("### E3 유형별 결과, 7B, 6000\n")
rows = []
for gt, g, gl in [("all", "all", "전체, 표본 평균"), ("reweighted", "test distribution", "전체, 재가중")] + GR:
    d = 3 if gt == "qtype" else 4
    f = (lambda z: ("%." + str(d) + "f") % z)
    x = one(P, panel=6000, reader="7B", measure="strict", baseline=OLD, setting=NEW, group_type=gt, group=g)
    h = one(P, panel=6000, reader="7B", measure="strict", baseline=HW, setting=NEW, group_type=gt, group=g)
    l = one(P, panel=6000, reader="7B", measure="list", baseline=OLD, setting=NEW, group_type=gt, group=g)
    y = one(P, panel=6000, reader="first fact", measure="strict", baseline=OLD, setting=NEW, group_type=gt, group=g)
    rows.append([gl, n_(x.n), f(x.base), f(x.with_setting), dc(x, d), f(h.base), dc(h, d), dc(l, d), f(y.base), f(y.with_setting)])
table(["구분", "n", "TEAR+GC", "TEAR-promote+GC", "차이(TEAR+GC 대비)", "Hard window+GC", "차이(Hard window+GC 대비)", "list 차이(TEAR+GC 대비)",
       "TEAR+GC의 1위 사실", "TEAR-promote+GC의 1위 사실"], rows)

# ---- E4: by type, 14B
if one(P, panel=1200, reader="14B", measure="strict", baseline=OLD, setting=NEW, group_type="all") is not None:
    print("### E4 유형별 결과, 14B, 1200\n")
    rows = []
    for gt, g, gl in [("all", "all", "전체, 표본 평균"), ("reweighted", "test distribution", "전체, 재가중")] + GR:
        d = 3 if gt == "qtype" else 4
        f = (lambda z: ("%." + str(d) + "f") % z)
        x = one(P, panel=1200, reader="14B", measure="strict", baseline=OLD, setting=NEW, group_type=gt, group=g)
        l = one(P, panel=1200, reader="14B", measure="list", baseline=OLD, setting=NEW, group_type=gt, group=g)
        s7 = one(P, panel=1200, reader="7B", measure="strict", baseline=OLD, setting=NEW, group_type=gt, group=g)
        y = one(P, panel=1200, reader="first fact", measure="strict", baseline=OLD, setting=NEW, group_type=gt, group=g)
        rows.append([gl, n_(x.n), f(x.base), f(x.with_setting), dc(x, d), dc(l, d), dc(s7, d), f(y.with_setting)])
    table(["구분", "n", "14B TEAR+GC", "14B TEAR-promote+GC", "strict 차이", "list 차이", "같은 문항의 7B strict 차이", "TEAR-promote+GC의 1위 사실"], rows)
    print("### E4b 14B 대 TimeR4와 1위 사실, 재가중\n")
    rows = []
    for rd, panel in (("7B", 6000), ("14B", 1200)):
        for ms in ("strict", "list"):
            x = one(V, panel=panel, system=rd, setting=NEW, measure=ms, group="test distribution")
            rows.append([rd, n_(panel), "TimeR4 공개 예측", ms, f4(x.ours), f4(x.timer4), dc(x)])
        x = one(F, panel=panel, reader=rd, reader_setting=NEW, fact_setting=NEW, measure="strict", group="test distribution")
        rows.append([rd, n_(panel), "같은 목록의 1위 사실", "strict", f4(x.reader_value), f4(x.first_fact), dc(x)])
    table(["독해기", "문항 수", "비교 대상", "척도", "TEAR-promote+GC의 독해기", "비교 대상의 값", "차이"], rows)

# ---- E5: first fact on all test questions
print("### E5 1위 사실, 시험 세트 전체\n")
rows = []
for g, gl in [("all", "전체")] + [(t, t + " 유형") for t in TYPES] + [("Single", "단일(Single)"), ("Multiple", "다중(Multiple)"), ("entity", "개체 답"), ("time", "시간 답")]:
    v = lambda s: float(one(LL, setting=s, group=g).llmfree_hit1)
    x = one(LP, baseline=OLD, setting=NEW, group=g); b = one(LP, baseline="tear_window_date", setting="tear_window_promote_date", group=g)
    rows.append([gl, n_(x.n), f4(b.base), f4(b["var"]), f4(x.base), f4(x["var"]), dc(x), f"{n_(x.gains)} / {n_(x.losses)}", f4(v(HW))])
table(["구분", "n", "TEAR+window(기간 확장)", "TEAR-promote+window(기간 확장)", "TEAR+GC", "TEAR-promote+GC", "차이(GC 적용 목록 사이)", "새로 맞힘 / 새로 틀림",
       "Hard window+GC"], rows)
print("### E5b 정답이 상위 15개 안에 있는 비율, 시험 세트 전체\n")
rows = []
for g, gl in [("all", "전체")] + [(t, t + " 유형") for t in TYPES]:
    c = lambda s: f4(float(one(CV, setting=s, k=15, group=g).coverage))
    rows.append([gl, c(OLD), c(NEW), c(HW)])
table(["구분", "TEAR+GC", "TEAR-promote+GC", "Hard window+GC"], rows)

# ---- E6: dev prompt exploration
dp = R / "dev_prompt"
if (dp / "summary.csv").exists():
    DS = pd.read_csv(dp / "summary.csv"); DP = pd.read_csv(dp / "paired.csv")
    VN = {"v3": "v3(논문의 프롬프트)", "v3a": "v3+기준 날짜 줄", "v3o": "v3+순위 안내 줄", "v3ao": "v3+두 줄", "head": "조회 사실만 제시",
          "heada": "조회 사실만+기준 날짜 줄"}
    vs = [v for v in VN if (DS.variant == v).any()]
    G = [("all", "all", "전체(유형 균등)")] + [("qtype", t, t + " 유형") for t in TYPES] + [("qlabel", "Single", "단일(Single)"), ("qlabel", "Multiple", "다중(Multiple)"),
         ("lookup head", "with a head", "조회 사실이 있는 문항"), ("lookup head", "no head", "조회 사실이 없는 문항")]
    print("### E6 dev 프롬프트 탐색, strict\n")
    rows = []
    for gt, g, gl in G:
        ff = one(DS, variant="first fact (no LLM)", group_type=gt, group=g)
        if ff is None: continue
        rows.append([gl, n_(ff.n)] + [f3(one(DS, variant=v, group_type=gt, group=g).strict) for v in vs] + [f3(ff.strict)])
    table(["구분", "n"] + [VN[v] for v in vs] + ["1위 사실(독해기 없음)"], rows)
    print("### E7 dev 프롬프트 탐색, v3 대비 차이\n")
    rows = []
    for v in vs[1:]:
        for gt, g, gl in [G[0], G[7], G[8]] + G[1:7]:
            x = one(DP, measure="strict", baseline="v3", variant=v, group_type=gt, group=g)
            l = one(DP, measure="list", baseline="v3", variant=v, group_type=gt, group=g)
            if x is None: continue
            rows.append([VN[v], gl, n_(x.n), f3(x.base), f3(x.with_variant), dc(x, 3), pv(x.mcnemar_p), f"{n_(x.gains)} / {n_(x.losses)}", dc(l, 3)])
    table(["변형", "구분", "n", "v3", "변형", "strict 차이", "McNemar p", "새로 맞힘 / 새로 틀림", "list 차이"], rows)
