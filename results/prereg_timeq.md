# Pre-registration: transferable TEAR rules on TimeQuestions (test split)

Registered 2026-12-25 00:35 KST, session `tear-final-review`, before the test questions were prepared, encoded or
searched. Dev design and go decision: `results/timeq_dev_log.md`. Plan: `research_notes/사람작성_질문_조사.md` (plan A).

## Question

Do the TEAR rules that can work on year-level Wikidata interval facts raise the LLM-free Hit@1 of the top-ranked fact on
questions that people wrote or rephrased, and do they do so on the questions people wrote to obtain information (H1)?

## Frozen design

- Code: `scripts/64_timequestions.py`, SHA-256 `4a687c4569f82fce56d7e65cd8f99753cde42676b0c0f51a32a4a6e8b6568ab8`, run with
  its defaults (`--date_mode single --event_types narrow --ord_pivot qent --after_mode end --anchor_mode
  event_then_best --lam1 0.8`). Fact files: `cache/timeq/sentences.txt` SHA-256 `ecdfacf0…f353e`, `facts.npz`
  `a73495a6…06d7`; fact embeddings `cache/timeq/fact_emb.npy` (all-mpnet-base-v2, as for the dev pool).
- Data: TimeR4's TimeQuestions release, test split (3,237 questions); questions without any answer are left out
  (expected 3,203). Groups by source dataset: H1 = ComQA, WebQuestions, ComplexQuestions; H2/H3 = the rest.
- Pool: exact top-1000 of all-mpnet-base-v2 per question; every setting reorders the same pool (the ordinal rule may
  put one KG fact first, as group completion does).
- Settings:
  - `none`: retriever order.
  - `atc`: ATC's answer-slot rule with λ1 = 0.8 (fixed a priori in the paper): a candidate that cannot hold the answer
    in its answer slot is multiplied by λ1 (time questions: a fact without a year; other questions: a fact whose both
    sides are entities linked in the question).
  - `date`: the year a question states (one stated year only) as a window; `ag`: an event-anchored constraint
    ('after Andrew Johnson', 'during World War II') resolved in the KG to the anchor's interval, as a window; windowed-out
    candidates move behind the others (−10), facts without any year are never windowed out.
  - `ord_only`, `date_ag`, `final` (= date + ag + ordinal group lookup): first / last / n-th questions read the group of
    facts with the pivot's entity, side and relation from the KG and put the fact with the requested start year first.
  - `final_atc`: `final` with ATC — the full transferable TEAR.
- Reading rule (all settings): time questions (question-form rule) read a year of the top fact (the end year with an
  end cue), other questions the side of the top fact that is not a linked question entity, else the object. Correct
  if among the gold entities, years or literal values. Coverage@15: a gold answer in any top-15 fact.
- Not tested: TR (92.8% of the facts are the only interval of their (s, r, o), so there is no group to represent), DR
  (its cues come from ICEWS relation names), an LLM reader.

## Primary comparisons and reporting rule

- (P1) `final_atc` vs `none`, all test questions; (P2) the same on the H1 test questions. Paired bootstrap over
  questions (10,000 resamples, seed 0) for the 95% interval of the difference in LLM-free Hit@1, McNemar test.
- If the P1 interval excludes 0, we write that the transferable rules raise LLM-free Hit@1 on TimeQuestions; otherwise
  that they do not. If the P2 interval includes 0, we write that the gain is not confirmed on the questions people wrote
  to obtain information. Component settings, coverage@15, H2/H3 and question types are reported descriptively.
- Whatever the outcome, the results go into a new final section of the supplementary material and one or two sentences
  of the main text (scope of the evidence). The test split is run once; any later change is logged below as a deviation
  with its reason, and the registered numbers stay the reported ones.
- Expectation: smaller gains than on dev (+0.048 overall, +0.031 on H1), where the rules were designed.

## Log

- 2026-12-25 00:35 registered.
- 2026-12-25 00:36 test split prepared (3,237; 3,203 with an answer), encoded and searched (logs/timeq_search_test.log),
  scored once with the frozen script (hash checked before the run; logs/timeq_test_registered.log;
  results/timeq_test_{rows,summary,significance,diag}_registered.csv/json). No deviation.
  - (P1) final_atc vs none, all 3,203: LLM-free Hit@1 0.355 → 0.403, +0.0481 [+0.0397, +0.0568], McNemar p = 5e-26.
  - (P2) H1 (871): 0.135 → 0.169, +0.0333 [+0.0195, +0.0471], p = 7e-6. H2/H3 (2,332): +0.0536 [+0.0429, +0.0648].
  - Without ATC (final): +0.0256 all, +0.0149 H1. Components (all): atc +0.022, date +0.024, ag −0.001, ord_only +0.003.
  - Coverage@15 0.750 → 0.743 (all); H1 0.557 → 0.575.
  - Reporting per the rule: the transferable rules raise LLM-free Hit@1 on TimeQuestions, also on the questions people
    wrote to obtain information.
