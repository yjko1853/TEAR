# Pre-registration: stated-period window ("in 2014", "on 22 February 2010") - post-hoc extension

Registered 2026-11-21 21:15, before any reranked list of this extension existed. **This is a post-hoc extension, not
part of the pre-registered main setting.** It was added after the 2026-11-12 review of the manuscript
(`reports/TEAR_KBS_리뷰_2026-11-12.md`, Section 2.1), which found that the main setting does not use a date that follows
"in" or "on". The result is reported in the paper whatever it shows, as an extension that is labelled as such; no
number of the registered main setting changes. Later changes are listed as deviations with their reason.

## Why it exists, and what was known beforehand

The window of the main setting is built from `before` / `after` dates, event anchors that grounding resolves in the
KG, and "in the same day/month/year as X" (`tear/temporal.py`: `extract_target_dates_v2`, `same_period`;
`tear/rerank/features.py`: `equal_window`). A date written directly after "in" or "on" ("Who visited China on 22
February 2010?", "Who was the first to visit Kuwait in 2012?") is none of these, so it enters neither the window nor
TR's valid candidates. In the test set 12,449 questions (22.8%) are of this kind: 11,288 single `equal` questions with
an entity answer and 1,161 `equal_multi` questions without an event anchor. Table 4's `equal` column is therefore the
same for None, Distance penalty, Hard window and TR (0.353), and the same for TEAR and TEAR+window (0.430).

What was already known when this was registered (stated so that nobody reads the extension as blind):

- The reviewer estimated the effect with a regular expression written and checked on test questions
  (`reports/리뷰_2026-11-12_검증스크립트/`). On 2026-11-21 these scripts were re-run unchanged on the cached top-1000
  pools and reproduce the review: LLM-free Hit@1 of Hard window 0.319 -> 0.397 and of TEAR+window 0.502 -> 0.632 on
  MultiTQ (all-mpnet-base-v2 pool; the `equal` type 0.430 -> 0.813, `equal_multi` 0.249 -> 0.399); bge-base pool
  0.367 -> 0.403 and 0.616 -> 0.681; ICEWS18 0.268 -> 0.308 and 0.472 -> 0.539. So the direction and rough size of the
  LLM-free effect are known. The reader effect, the coverage of the extension computed by the code registered here,
  and every paired statistic are not.
- The rule registered here is **not** that regular expression. It is written and fixed on the MultiTQ dev split
  (below). The test split is used only to evaluate the fixed rule once.

## The rule (fixed on the dev split before any test run)

`tear.temporal.explicit_period(question)` returns the period a question states: a day, a month or a year.

- It reads a date that directly follows "in" or "on": `2010-02-22` (day and month may be one digit, as in
  `2010-04-9`), `22.02.2010` (day first), `22 February 2010` / `the 21st of November 2015`, `Feb 22, 2010` /
  `Jun 4th, 2008` (day); `February 2010` / `Sep, 2013` / `February of 2015` / `July, the year of 2007` / `2010-02` /
  `the year 2010-09` (month); `2010` / `the year 2014` (year). Month names may be abbreviated ("Sep", "Sep.", "Sept").
- A question with a `before` / `after` constraint (word match) gets no period: its dates bound the constraint or date
  the reference event ("Who visited Japan after Iran on 9 April 2005?"). "In the same month as X" is not a stated period
  (it is the existing same-period anchor).
- A period is a window: the fact's date must lie inside it. Under the extension the window of a question is the
  existing window (before/after dates, same-period and grounded anchors) **and** the stated period. TR's valid candidates
  (the facts among which the earliest/latest representative is chosen) use the same combined window.
- Nothing is tuned: the window is hard (-10 outside, as in the main setting), lambda1 = lambda2 = 0.8, the candidate
  pools, the answer-slot labels, the anchors and the ATC mask are those of the main setting.

Dev design (`scripts/31_date_window_dev_design.py` -> `results/date_window_dev_design.csv`; MultiTQ dev, 57,979
questions, no retriever and no test question; criterion as for the anchors: the period must contain a fact that has a
gold answer as subject or object):

| setting | period found for year-mentioning equal / equal_multi entity questions | gold in a fact inside the period | questions without a stated date that get a period |
|---|---|---|---|
| **final** | 13,031 of 13,031 | 13,031 (100%) | 0 |
| dotted date read month-first | 12,954 | 12,951 | 0 |
| no "the year (of)" before the year | 12,884 | 12,884 | 0 |
| no before/after guard | 13,031 | 13,031 | 14 (before_after) |

The first version of the rule (written from the dev forms before the table above) missed 15 questions with a one-digit
day in an ISO date (`2010-04-9`) and "the year 2010-09" / "November, year 2008", and fired in 14 `before_after`
questions ("After Colombia on 30 Apr 2014, ..."); the final rule fixes both. These are the only changes made after the
first dev run.

New rerankers (same registry as the TR-promote variants; the existing rerankers and their arrays are untouched, and the
check that the existing arrays are byte-identical is part of the run):

- `hardwindow_date`: Hard window with the combined window (`F["window_date"]`).
- `tear_window_date`: ATC x lambda1, TR (with `F["tr_date"]`) x lambda2, combined hard window = TEAR+window with the
  stated period.
- Code: `tear/temporal.py: explicit_period`, `tear/rerank/features.py: build_features(date_window=True)`,
  `tear/rerank/core.py: DATE`, `scripts/05_rerank.py --date_window --rerankers hardwindow_date,tear_window_date`,
  tag `rule_v2_ground_exact_anydate`, outputs `results/date_window/`.

## Runs

1. **LLM-free Hit@1 and coverage@15** (answer read off the top-1 fact; coverage as in Table 3), all questions, per type:
   MultiTQ test (54,584; all-mpnet-base-v2 top-1000 pool), the second retriever's pool (bge-base-en-v1.5, 54,584), and
   the 6,000 generated ICEWS18 questions. Settings: none, hardwindow, tear_window (existing) against hardwindow_date,
   tear_window_date. Paired McNemar and bootstrap (10,000 draws, seed 0) of each extension against its unextended
   counterpart.
2. **Reader** (Qwen2.5-7B-Instruct-4bit, MLX; prompt v3, 48 new tokens, k = 15, greedy, batch 1; the code and shuffled
   order of the other settings): MultiTQ 6,000-question sample, hardwindow_date and tear_window_date, **only the
   questions whose top-15 list differs from the unextended counterpart's** (the dry run of
   `scripts/14_reuse_across_settings.py`-style reuse decides; the review's estimate is about 1,008 questions: `equal`
   639, `equal_multi` 369). Every other question's prediction is copied from the unextended setting, because the input is
   identical. Where the extension's list equals the list of another setting already read, that output is reused. Run with
   `caffeinate -dims`, resumable.
3. **Not run**: a reader on the bge pool or on ICEWS18, the second reader (Llama), TimelineKGQA (its questions state no
   in/on dates). The paper says so.

## Measures

- LLM-free exact Hit@1 and coverage@15 per question type and for all questions; the share of questions the rule touches.
- Reader exact Hit@1 of the first answer and reader+date (date cut chosen by the gold answer type, as in Table 3), on the
  6,000 sample and re-weighted to the test distribution of types, per type and for the affected questions alone; paired
  McNemar (continuity-corrected) and bootstrap against the unextended counterpart, against None and between the two
  extensions; list-level any-match as in script 27. Statistics as in
  `scripts/27_hardwindow_reader_report.py` and `scripts/28_tr_promote_report.py`.
- Attribution on `equal` entity questions (the review's third point): LLM-free Hit@1 of None / Hard window / ATC /
  TEAR+window with and without the stated period.
- Coverage@15 of the extension on the `equal` type against the fine-tuned list's 0.835 (Table 3 / Section 5.1).

## What is written whatever the result

- Table 3 and Table 4 get two rows marked as a post-hoc extension (Hard window + date, TEAR+window + date), separate from
  the registered main setting; a supplementary table gives the per-type and per-pool numbers; Section 3.2, the
  limitations, Sections 5.1 and 5.6, the abstract and the conclusion say that the extension is post hoc. The main
  setting's numbers are not replaced.
- Reader decision rule (TEAR+window + date minus TEAR+window, reader+date, 6,000-question sample, paired bootstrap):
  - 95% interval above 0: the paper says the stated-period window improves the reader as well, and by how much.
  - interval contains 0: the paper says the gain is on the retrieval side (LLM-free Hit@1, coverage) and not
    established on the reader.
  - interval below 0: the paper reports the loss and does not recommend the extension for a reader pipeline.
  The same rule is applied to Hard window + date minus Hard window.
- Comparison with the fine-tuned retriever (Sections 5.1 and 5.6): if the extension's `equal` coverage@15 reaches the
  fine-tuned list's (0.835), the text says that the gap on `equal` questions in the main setting came from the unused
  in/on dates, and the reweighted-reading argument of Section 5.6 is restated for the extension from the reader results
  (the extension's reweighted reader+date next to the fine-tuned list's); otherwise the text keeps the main setting's
  account and adds the extension's coverage.
- ATC: if the gap between TEAR+window and the window without ATC on `equal` entity questions is larger with the stated
  period than without (the review found 0.458 vs 0.789 against 0.083 vs 0.201), Section 5 says so, with the remark that
  LLM-free Hit@1 favours ATC by construction (Section 4.4).

## Deviations

(none yet)

## Outcome, retrieval side (written 2026-11-21 21:50, after the LLM-free runs and before any reader output; nothing above was changed)

Runs: `logs/run_date_window.sh` (2026-11-21 21:14-21:19) and `scripts/32_date_window_report.py`; outputs in
`results/date_window/`. The twelve existing top-30 arrays of the main setting were regenerated with the new code
(`--date_window` on, all rerankers of the registry) and are byte-identical to the stored ones; the test suite (180
tests, 27 of them new) passes. On the test split the rule reads a period for 12,449 questions (equal 11,288 with an
entity answer, equal_multi 1,161), the same questions as the review's expression, and for no other.

- LLM-free Hit@1, MultiTQ (all-mpnet-base-v2 pool, 54,584): Hard window 0.3189 -> 0.3981 (+0.079 [0.077, 0.081];
  4,341 gains, 22 losses), TEAR+window 0.5015 -> 0.6334 (+0.132 [0.129, 0.135]; 7,259 gains, 59 losses). `equal` 0.430 ->
  0.818, `equal_multi` 0.249 -> 0.399; every other type is unchanged. Against None: +0.357 [0.353, 0.361]; against the
  distance penalty: +0.332 [0.328, 0.336]. The review's estimate (0.632) is within 0.002.
- Coverage@15: TEAR+window 0.756 -> 0.849, Hard window 0.670 -> 0.757; `equal` 0.661 -> 0.933 (fine-tuned list 0.835),
  `equal_multi` 0.635 -> 0.758.
- Second retriever (bge-base): TEAR+window 0.616 -> 0.682, Hard window 0.367 -> 0.404. ICEWS18 (6,000): 0.472 -> 0.539
  and 0.268 -> 0.308.
- Attribution, `equal` questions with an entity answer (11,288): Hard window 0.083 -> 0.462 and TEAR+window 0.201 -> 0.796
  with the stated period; ATC's share (TEAR+window minus Hard window) 0.118 -> 0.334 (bge 0.385 -> 0.481, ICEWS18 0.069
  -> 0.336); coverage@15 of these questions does not depend on ATC (0.9115 without and 0.9106 with it).
- Differences from the review's estimate that come from the rule fixed on the dev split: the rule reads the day or the
  month where the review's expression fell back to the month or the year, in 148 of the 12,449 questions ("In Oct, the
  year of 2014", "2013-07-2"), so the `equal` value is 0.818 instead of 0.813 (diagnostic of 2026-11-21; the rule was not
  changed after it).

## Outcome, reader (written 2026-11-21 23:57, after the runs; nothing above was changed)

Run: `logs/run_date_window_reader.sh`, 2026-11-21 21:20 - 23:51 (`caffeinate -dims`, resumable; no interruption): TEAR+window +
date 944 new outputs (21:20-22:43), Hard window + date 864 new outputs (22:43-23:51, 4.7 s/question), 5,056 and 5,079
outputs copied by lossless reuse (57 of the second from the first). Report: `scripts/33_date_window_reader_report.py` ->
`results/date_window/date_window_reader_{summary,significance}.csv`, `date_window_reader.md`. The 6,000-question sample holds
1,008 questions that state a period (the review's 1,008); the extension changes the top-15 list of 923 (Hard window) and 945
(TEAR+window) of them, 950 for at least one of the two. The main-setting rows recomputed by the report agree with Table 3
(none 0.3090, hard window 0.3582, TEAR+window 0.3855; re-weighted 0.4002, 0.4437, 0.4641).

Reader+date Hit@1 (sample, n = 6,000; re-weighted to the test distribution in brackets):

| | main setting | + date | difference (95% interval; gains / losses) |
|---|---|---|---|
| Hard window | 0.3582 (0.4437) | 0.4127 (0.5427) | +0.0545 [0.0483, 0.0608]; 360 / 33 |
| TEAR+window | 0.3855 (0.4641) | 0.4525 (0.5658) | +0.0670 [0.0602, 0.0738]; 431 / 29 |

- On the 1,008 questions that state a period: Hard window 0.259 -> 0.583, TEAR+window 0.245 -> 0.644. `equal` (1,000 sample
  questions) 0.487 -> 0.796 and 0.488 -> 0.790; `equal_multi` 0.146 -> 0.164 (+0.018 [0.003, 0.034], p = 0.034) and
  0.128 -> 0.228 (+0.100 [0.079, 0.122]).
- Decision rule: both intervals lie above 0, so the paper says that the stated period improves the reader as well as the
  top-ranked fact (Section 5.7, Tables 3 and 4 rows marked as post hoc, supplementary Section S17).
- Split of the reader gain of TEAR+window + date over no reranking (0.3090 -> 0.4525, +0.1435): the window with the period
  0.1037 (72%), ATC and TR 0.0398 [0.0288, 0.0505] (main setting: 0.027). On `equal` questions ATC and TR add nothing for
  the reader (0.796 -> 0.790, -0.006 [-0.023, 0.011], p = 0.57) although they add 0.209 to the LLM-free answer (0.614 ->
  0.823); on `equal_multi` they add +0.064 [0.037, 0.090] (the main setting lost 0.018 there).
- Comparison with the fine-tuned retriever's lists (not given the rule): reader+date 0.3775 (0.4804); TEAR+window + date
  +0.0750 [0.0625, 0.0877] on the sample, +0.085 re-weighted, `equal` 0.683 -> 0.790 (+0.107 [0.082, 0.132]); Hard window +
  date +0.0352 [0.0242, 0.0462]. The ordering of the main setting (re-weighted 0.464 below 0.480) is reversed (0.566, 0.543), as
  a statement about the extension only.
- Not run (as registered): reader on the bge pool and ICEWS18, second reader, TimelineKGQA.
- Deviations: none in the runs. The reader count differs from the registration's estimate only because the estimate was the
  number of sample questions that state a period (1,008) and the lists that change are 950. Added after the runs, outside the
  registered measures: any-match, the LLM-free answer on the same sample questions and the two subsets ("stated period",
  "changed list") in the report.
