# TimeQuestions dev feasibility check (log)

Written 2026-12-25 00:20 KST, before any dev result was computed (fact encoding had just started). Session
`tear-final-review`. Plan: `research_notes/사람작성_질문_조사.md`, plan A.

## Purpose

Decide, on the development split only, whether the TEAR rules that can transfer to year-level Wikidata interval facts
change the top-ranked fact for human-written or human-rephrased questions enough to justify a registered test run. The
test split (3,237 questions) is not prepared, encoded or searched in this phase.

## Fixed before the first dev run

- Data: TimeR4's TimeQuestions release (KG 240,597 facts; dev 3,236 questions). Questions without any answer are left
  out of every measure.
- Retriever: all-mpnet-base-v2, exact inner-product top-1000, facts verbalised as "s p o [in Y | from Y1 to Y2 | from Y |
  until Y]" (scripts/64_timequestions.py --prepare).
- Groups: H1 = ComQA, WebQuestions, ComplexQuestions (questions people wrote to obtain information); the rest = H2/H3.
- Measure: LLM-free Hit@1, the answer read off the top-ranked fact with one reading rule shared by every setting
  (time questions: a year of the fact; other questions: the fact's side that is not the linked topic entity, else the
  object), correct if it is among the gold answers (entity id, year, or literal value). Coverage@15 as a secondary
  measure.
- Free on dev: entity linking, the reading rule, the year parser, the anchor connectives and Allen families, the
  ordinal group lookup, and whether ATC is usable (rule labels judged against answer-bearing facts).
- Go / stop rule, applied once to the final dev design:
  - **Go** (write a registration, then run the test split once) if the final setting beats no reranking on dev
    LLM-free Hit@1 by at least +0.020 overall **and** by more than 0 on the H1 dev questions.
  - **Stop** otherwise: no test run, nothing added to the manuscript; the dev result is recorded in
    `TEAR_작업_히스토리.md`.
  - Dev numbers are optimistic (the rules are designed on them); a go decision promises nothing about the test.

## Log

- 2026-12-25 00:20 fact encoding started (logs/timeq_encode.log).
- 00:32 dev pool searched (logs/timeq_search_dev.log). First design (v1): final − none +0.0200 overall, +0.0108 H1.
- Dev design steps (each run on the whole dev split, results/timeq_dev_*_{v1,tmp,v2}.csv): only a question with one
  stated year gets a year window (several years usually belong to different sub-questions: +0.0025); anchor dates from
  'significant event' start / end / point-in-time facts only (birth and death dates of a person anchor gave wrong
  anchor intervals); 'after' keeps candidates that end after the anchor; ATC's answer-slot rule added in the form that
  fits this KG (time questions: facts without a year; other questions: facts with both sides linked in the question),
  with λ1 = 0.8 as in the paper; the ordinal pivot must hold a linked entity (the alternative, label overlap, was no
  better). Label filter for linking and the time-question pattern were set by reading dev questions.
- Final dev design (`--tag frozen`, identical to v2): LLM-free Hit@1 none 0.345 → final_atc 0.393, +0.0481
  [+0.0400, +0.0565]; H1 (927) 0.131 → 0.162, +0.0313 [+0.0205, +0.0431]; H2/H3 +0.0550. Without ATC (final) +0.0222 /
  +0.0108. Coverage@15 falls slightly (0.730 → 0.720). 175 questions gained, 21 lost; most losses are questions about a
  year the KG does not hold for that (s, r, o) (TimeR4's KG keeps one interval per triple for 92.8% of the facts).
- **Go** (both conditions met). 00:35 registration written: `results/prereg_timeq.md`.
