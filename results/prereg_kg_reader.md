# Pre-registration: the 7B and the 14B reader on the KG-lookup lists

Registered 2026-12-14 20:04, before any reader output on a KG-lookup list existed (the directory `results/kg_reader/`
did not exist). The result is reported whatever it shows (report `reports/TEAR_강한시스템_결합실험_2026-12.md`, separate
section; history file; CSVs under `results/kg_reader/`). Later changes are listed at the end as deviations with their
reason. The manuscript and the supplementary material are not edited by this experiment, and neither are
`tear/rerank/kgexec.py` or any file of the session that designs the lookup rules.

Requested on 2026-12-14 by the session that edits the manuscript, after the author decided to take the KG lookup into
the method of the paper. No download, no paid API, no account.

## Question

The KG lookup (`results/prereg_kg_group.md`, a post hoc extension) puts the facts that a direct lookup in the knowledge
graph returns at the head of the reranked list. Its registered results are LLM-free: the answer read off the first fact.
No reader has read these lists. (1) What do the manuscript's 7B reader and the 14B reader answer on the list
`kgp_tear_window_date` (TEAR+window, stated period, lookup with the period variants)? (2) How does that compare, on the
same questions, with the same reader on the lists without the lookup, with the answer of the first fact of the same list
(no LLM), and with the released predictions of TimeR4?

## What was known before the run (so that nobody reads this as blind)

- **This is post hoc three times over.** The stated-period window is a post hoc extension of the registered main
  setting; the lookup is a post hoc extension designed after a descriptive estimate on test questions had been seen;
  and this experiment was designed after the results of both and of the stronger-reader experiments were known.
- LLM-free Hit@1 of the lists on the test set (all-mpnet pool, 54,584 questions): `tear_window_date` 0.633,
  `kg_tear_window_date` 0.775, `kgp_tear_window_date` 0.794 (`results/prereg_kg_group.md`, Outcome). These values need no
  reader and can be recomputed from the rank arrays at any time; they count as known for both samples.
- Computed by the requesting session on 2026-12-14 (its scratch script `verify_exp3_hybrid.py`; history entry
  12-14 10:10), on the 1,200 questions of `sample_stronger_reader.json`: the answer of the first fact of
  `kgp_tear_window_date` is correct in 0.763 of the questions, 0.789 re-weighted to the test distribution (Multiple
  types 0.713). That is +0.131 [0.098, 0.163] above TimeR4's released predictions under the strict rule and +0.160
  [0.130, 0.190] above the 14B reader on `tear_window_date`; it is also above TimeR4's value under the list rule (0.740).
  The same analysis: at least one of the rule answer and the 14B reader (on `tear_window_date`) is right in 0.858
  (re-weighted), and in no question type was the 14B reader on `tear_window_date` above the rule answer.
- Stronger-reader experiments, same 1,200 questions, re-weighted strict / list: 14B `tear_window_date` 0.6287 / 0.6617,
  14B `tear_window` 0.5436 / 0.5686, 14B `none` 0.4682 / 0.4860; 7B `tear_window_date` 0.5565 / 0.6010, 7B `tear_window`
  0.4650 / 0.4956; TimeR4's released predictions 0.6582 / 0.7397 (`results/stronger_reader_date/summary.csv`).
- 6,000-question sample (the manuscript's reader sample), 7B reader, reader+date: `tear_window` 0.386, `tear_window_date`
  0.453; re-weighted 0.464 and 0.566. Re-weighted strict / list computed by the requesting session: TimeR4 0.6514 /
  0.7313, 7B `tear_window` 0.4641 / 0.5024, 7B `tear_window_date` 0.5658 / 0.6127.
- Counted before registration, from the rank arrays only (no reader output involved): the top-15 list of
  `kgp_tear_window_date` differs from that of `tear_window_date` in 2,452 of the 6,000 questions (after_first 787,
  before_last 761, equal_multi 528, before_after 376) and in 486 of the 1,200 (164, 147, 107, 68); none of the changed
  lists equals a list a reader has already read. For the other 3,548 and 714 questions the reader's answer is the one
  already read and already scored, so the result can move only through the changed questions. `equal`, `first_last`
  and time answers are unchanged by construction.
- No guess of the outcome was recorded by the requesting session. Mine, recorded and not tested: readers lost accuracy
  against the first fact on lists that ATC and TR had sorted (7B 0.374 against 0.447 with `tear_window`), so both readers
  may stay below the first fact of the lookup list, the 7B reader by more.

## Setting (the reader experiments with one more list)

- Runs, in this order, one reader at a time:
  1. 7B: `mlx-community/Qwen2.5-7B-Instruct-4bit` (the default model of `scripts/07_read_with_llm.py`), the 6,000
     questions of `cache/multitq_orig/sample_6000.json`, prompt v3, k = 15, batch 1, 48 new tokens, greedy: exactly the
     manuscript's reader runs (`logs/run_date_window_reader.sh`).
  2. 14B: `mlx-community/Qwen2.5-14B-Instruct-4bit`, the 1,200 questions of `cache/multitq_orig/sample_stronger_reader.json`
     (a subset of the 6,000), prompt v3, k = 15, batch 1, 256 new tokens, greedy: exactly the stronger-reader experiments.
  3. Optional, only after 1 and 2 are scored and reported and if time allows: 7B, 6,000 questions,
     `kgp_hardwindow_date` (3,164 lists differ from `hardwindow_date`; 3,043 remain to be read after the copies).
- List: `cache/multitq_orig/rerank/kgp_tear_window_date_rule_v2_ground_exact_anydate_top30_ids.npy`, written on
  2026-12-14 08:50 by the lookup experiment and not changed here. The prompt is not edited.
- Copies (`scripts/14_reuse_across_settings.py`; greedy decoding makes them lossless): where the top-15 list of a
  question equals a list the same reader has already read, the prediction is copied. Sources for the 7B reader:
  `tear_window_date`, `hardwindow_date` (`results/qwen_ground_date/`), then `tear_window`, `hardwindow`, `none`
  (`results/qwen_ground/`); for the 14B reader: `tear_window_date`, `hardwindow_date`
  (`results/stronger_reader_date/pred/`), then `tear_window`, `hardwindow`, `none` (`results/stronger_reader/pred/`). Only
  the remaining questions are read: 2,452 for the 7B reader (about 5.25 s each in the stated-period run, so about 3.6 h
  awake) and 486 for the 14B reader (about 15 s each, about 2 h awake). Predictions `results/kg_reader/pred/`.
- Nothing is read again on the lists without the lookup; their values come from the existing prediction files.

## Measures

- **strict** (primary): reader+date, the manuscript's reader measure (first answer of the first bracketed list, exact
  match after normalisation, time answers cut to the unit the question asks for).
- **list** (secondary): the rule of the TimeR4 repository (`tear.evaluation.hits.score_reader_record`, `hit_any_lenient`:
  a gold answer is contained in the joined answer list).
- **first fact** (no LLM): the answer slot of the first fact of the same list, exact match with the date cut (the
  manuscript's LLM-free Hit@1), on the same questions.
- Each as the sample mean (type-balanced) and re-weighted to the type distribution of the test set (bootstrap within
  type, 10,000 draws, seed 0). Paired comparisons: McNemar with continuity correction and the paired bootstrap
  (10,000 draws, seed 0). Groups: all, question type, Multiple / Single, entity / time answers.

## Comparisons and decision rules (fixed now)

The 7B reader on the 6,000 questions is the primary reader (it is the manuscript's); the 14B reader on the 1,200
questions is secondary. Every rule is applied to each reader separately.

- **(a) The lookup list against the list without it**: `kgp_tear_window_date` - `tear_window_date`, strict, sample mean.
  Interval above 0: "the lookup list raises the reader's accuracy"; interval contains 0: "no change detected"; interval
  below 0: "the lookup list lowers the reader's accuracy". The re-weighted difference is given next to it; if it falls
  on the other side of the rule, both are stated. `kgp_tear_window_date` - `tear_window` (the registered main setting)
  and - `none` are reported with their intervals, without a decision.
- **(b) The reader against the first fact of the same list**: reader (strict) - first fact, re-weighted difference.
  Interval above 0: "the reader answers more questions than the first fact of the lookup list"; contains 0: "not
  distinguishable at this sample size"; below 0: "the reader answers fewer questions than the first fact of the lookup
  list". The sample difference with McNemar is given next to it.
- **(c) Against TimeR4's released predictions** (retriever fine-tuned on MultiTQ, GPT-3.5 question rewriting,
  fine-tuned Llama-2 reader; not run here): reader with `kgp_tear_window_date` - TimeR4, re-weighted difference, strict
  and list separately. Interval contains 0: "not distinguishable from TimeR4 at this sample size"; below 0: "lower than
  TimeR4"; above 0: "higher than TimeR4". "Not distinguishable" is not a claim of equality. The first fact against
  TimeR4 is reported on both samples as a descriptive value (its 1,200-question value is already known).
- **(d)** Values by question type, Multiple / Single and answer type: descriptive.
- **(e)** 14B against 7B on the same 1,200 questions and the same list, and the difference of their gains from (a):
  descriptive.
- **(f) Optional run 3**: `kgp_tear_window_date` - `kgp_hardwindow_date`, 7B, strict, sample mean. Interval above 0:
  "ATC and TR add to the lookup with the hard window for the 7B reader"; contains 0: "no addition detected"; below 0:
  "ATC and TR lower the accuracy". If run 3 is not carried out, the report says so.

No accuracy and no difference of a reader on `kgp_tear_window_date` (or `kgp_hardwindow_date`) is computed before that
reader's prediction file is complete (6,000 and 1,200 rows). A reader's file may be scored once it is complete, also
while the other reader is still running; the run of the other reader is fixed above and cannot be changed by what is
seen. Values of the lists without the lookup, of TimeR4 and of the first facts are known and may be computed at any time.

## Outputs

`scripts/46_kg_reader_report.py` -> `results/kg_reader/`: `per_question_6000.csv`, `per_question_1200.csv`,
`summary.csv`, `paired.csv`, `vs_first_fact.csv`, `vs_timer4.csv`, `summary.md`. Driver `logs/run_kg_reader.sh`, log
`logs/kg_reader.log`.

## Limits stated beforehand

- One dataset; two readers of one family, both 4-bit; the 14B reader on 1,200 questions only; prompts not tuned to the
  lookup lists; output budgets differ between the readers (48 and 256 new tokens).
- The lookup and the stated period are post hoc extensions; the lookup applies to questions with a grounded event anchor
  or a stated period, and leaves `equal`, `first_last` and time answers unchanged.
- The comparison with TimeR4 is between complete systems on a sample, with TimeR4's released predictions; the strict
  rule is ours and the list rule is TimeR4's, and neither is called the fair one.
- A reader below the first fact does not show that a reader is useless for other lists or other readers; a reader above
  it does not show that the lookup needs a reader.

## Log of fixed values and deviations

- 2026-12-14 20:05: run started (`caffeinate -is bash logs/run_kg_reader.sh`, log `logs/kg_reader.log`, start
  20:05:53; no other reader running, AC power). 7B: 3,548 predictions copied from `tear_window_date`, 2,452 to read
  (about 3.6 h awake at 5.25 s per question); then 14B: 714 to copy, 486 to read (about 2 h awake at about 15 s per
  question). The run resumes from the prediction files if interrupted.
- 2026-12-14 20:06: the time stamp of the registration was first written as 20:10 from a guess and corrected, before
  the run started, to the time of the file (20:04). Nothing else was changed.
- 2026-12-14 20:14: `scripts/46_kg_reader_report.py` written while the 7B run was going and checked with
  `--known_only` (no reader output on a `kgp_` list is read; output to a scratch directory). On the 1,200 questions
  it reproduces every value of `results/stronger_reader_date/summary.csv` (154 rows, strict and list with their
  intervals, largest difference 0.0) and the values listed above for the first fact of `kgp_tear_window_date`
  (sample 0.7633, re-weighted 0.7889, Multiple 0.7128; +0.1307 [0.0979, 0.1633] against TimeR4 strict; +0.1602
  [0.1302, 0.1901] against the 14B reader on `tear_window_date`). On the 6,000 questions it reproduces TimeR4
  0.6514 / 0.7313, 7B `tear_window` 0.4641 / 0.5024 and 7B `tear_window_date` 0.5658 / 0.6127. Further values known
  from this check, without a reader: first fact of `kgp_tear_window_date` on the 6,000 questions 0.7727, re-weighted
  0.7923 (Multiple 0.7378, Single 0.8144), +0.1409 [0.1264, 0.1556] against TimeR4 strict and +0.0610 [0.0481, 0.0742]
  against TimeR4 list; first fact of `kgp_hardwindow_date` 0.6808, re-weighted 0.6562. TimeR4 alignment: 54,584 rows,
  question text and gold answers differ in 0. No reader output on a lookup list was scored.

## Addition registered 2026-12-14 20:50: the lists `kgx0_tear_window_date` and, optionally, `kgx_tear_window_date`

Requested by the session that edits the manuscript while the 7B run on `kgp_tear_window_date` was going: the
follow-up rules of the lookup (`results/prereg_kgx.md`, registered and run on the test set 20:18-20:35) produced two
new lists, and the manuscript's final setting is to be `kgx0_tear_window_date` (rules R2 and R3, without the tie rule
R1, which follows a convention of the benchmark's gold answers); `kgx_tear_window_date` (with R1) is reported as a
separate row. The readers are therefore also to read `kgx0_tear_window_date`. Everything registered above stays as it
is and is carried out as written; nothing in this addition changes it.

State when this was written: the 7B reader had 4017 of the 6,000 predictions on `kgp_tear_window_date` (3,548 of them
copies); the 14B run had not started; no accuracy of any reader on a lookup list had been computed; no reader output on
`kgx0_` or `kgx_` lists existed.

Known before this addition (so that it is not read as blind):

- **This step was added after the result of the follow-up rules was known**: LLM-free Hit@1 on the test set (all-mpnet)
  `kgp_tear_window_date` 0.794, `kgx0_tear_window_date` 0.822, `kgx_tear_window_date` 0.833; R2 and R3 alone
  (`kgp` -> `kgx0`) +0.0280 [0.0266, 0.0293], by type equal +0.073, before_after +0.016, first_last +0.008; R1 alone
  (`kgx0` -> `kgx`) +0.0115 [0.0105, 0.0124] (`results/prereg_kgx.md`, Outcome). The first-fact values of the two
  lists on the reader samples need no reader and are logged below when the scoring script is checked.
- Counted from the rank arrays only: the top-15 list of `kgx0_tear_window_date` differs from that of
  `kgp_tear_window_date` in 822 of the 6,000 questions (equal 517, before_after 285, first_last 17, after_first 2,
  before_last 1; the first fact differs in 134) and in 162 of the 1,200 (equal 97, before_after 59, first_last 5,
  before_last 1; the first fact differs in 31). None of these lists equals a list without the lookup. The list of
  `kgx_tear_window_date` differs from `kgx0_tear_window_date` in 155 of the 6,000 and 31 of the 1,200.

Runs added (same readers, prompt v3, k = 15, batch 1, greedy, 48 new tokens for the 7B reader and 256 for the 14B
reader; started by `logs/run_kg_reader_kgx0.sh`, which waits until the run registered above has finished both readers):

4. 7B, 6,000 questions, `kgx0_tear_window_date`: predictions copied where the top-15 list equals
   `kgp_tear_window_date` (`results/kg_reader/pred/`) or a list without the lookup; 822 questions are read (about
   1.3 h awake).
5. 14B, 1,200 questions, `kgx0_tear_window_date`: the same; 162 questions are read (about 0.7 h awake).
6. Optional, after 4 and 5: 7B, 6,000 questions, `kgx_tear_window_date`; 155 questions are read (about 15 min).

The requesting session offered to let the 14B reader skip `kgp_tear_window_date` to save time. That is not done: the
questions whose list `kgx0` changes are disjoint from those `kgp` changed, so the 14B reader reads 648 questions
either way (486 + 162), and run 2 stays as registered.

Measures: as above (strict, list, first fact; sample mean and re-weighted; McNemar and paired bootstrap; groups).

Comparisons and decision rules for the added lists (each reader separately; the 7B reader on the 6,000 questions is
primary, the 14B reader on the 1,200 questions secondary):

- **(g) Follow-up rules**: `kgx0_tear_window_date` - `kgp_tear_window_date`, strict, sample mean. Interval above 0:
  "the follow-up rules raise the reader's accuracy"; contains 0: "no change detected"; below 0: "the follow-up rules
  lower the reader's accuracy". The re-weighted difference is given next to it.
- **(h) Final list against the list without the lookup**: `kgx0_tear_window_date` - `tear_window_date`, strict,
  sample mean, the wording of (a) with "the final lookup list". Against `tear_window` and `none`: reported.
- **(i) Reader against the first fact of `kgx0_tear_window_date`**: re-weighted difference, the wording of (b).
- **(j) Against TimeR4's released predictions**: reader with `kgx0_tear_window_date` - TimeR4, re-weighted, strict and
  list separately, the wording of (c); for the 14B reader on the 1,200 questions and for the 7B reader on the 6,000.
- **(k)** By question type, Multiple / Single, answer type, 14B against 7B on the 1,200 questions: descriptive.
- **(l) Optional run 6**: `kgx_tear_window_date` - `kgx0_tear_window_date`, 7B, strict, sample mean. Interval above
  0: "the listing-order tie rule raises the 7B reader's accuracy"; contains 0: "no change detected"; below 0: "it
  lowers the accuracy". If run 6 is not carried out, the report says so.

When values are computed: the results on `kgp_tear_window_date` are scored once the runs registered above are complete
(as registered there), which may be before or during runs 4 to 6, and an interim entry is written to the history file
at the request of the manuscript session. Runs 4 to 6 are fixed here and their driver is written before any result on
`kgp_tear_window_date` is scored, so nothing in them can depend on those results. No accuracy of a reader on
`kgx0_tear_window_date` is computed before both of its prediction files are complete (6,000 and 1,200 rows), and none
on `kgx_tear_window_date` before that file is complete.

Optional run 3 of the registration above (`kgp_hardwindow_date`, 7B) now comes after runs 4 to 6 and is carried out
only if time allows; the report says whether it was. No `kgx0_hardwindow_date` list exists, so the share of ATC and
TR under the final list cannot be measured with a reader here.

`scripts/46_kg_reader_report.py` is extended by the two lists (logged below with its check).

## Log (continued)

- 2026-12-14 20:51: `caffeinate -is bash logs/run_kg_reader_kgx0.sh` started in the waiting state (log
  `logs/kg_reader_kgx0.log`, 20:51:35). It starts runs 4 to 6 by itself once `logs/run_kg_reader.sh` has finished and
  both `kgp_tear_window_date` files are complete; otherwise it stops without reading. The driver was written and
  started before any reader result on a lookup list was scored (7B: 4,031 of 6,000 predictions at 20:52).
- 2026-12-14 20:52: `scripts/46_kg_reader_report.py` extended by `kgx0_tear_window_date` and `kgx_tear_window_date`
  (lists, pairs, the decisions (g) to (l); a reader's lookup setting is scored only when its file is complete for the
  whole sample, 6,000 for the 7B reader and 1,200 for the 14B reader, and `kgx0_tear_window_date` only when both files
  are complete). The scoring of the lists registered above is not changed. A second `--known_only` check is running.
- 2026-12-14 20:59: second `--known_only` check of the extended script (scratch directory; no reader output on a lookup
  list is read). Every row of the first check is unchanged in all five CSVs (largest difference 0.0). Values of the
  added lists known from this check, without a reader: first fact of `kgx0_tear_window_date` on the 6,000 questions
  0.7898, re-weighted 0.8223 (Multiple 0.7378, Single 0.8564), +0.1709 [0.1572, 0.1850] against TimeR4 strict and
  +0.0910 [0.0786, 0.1034] against TimeR4 list; on the 1,200 questions 0.7825, re-weighted 0.8218 (Multiple 0.7128,
  Single 0.8658), +0.1636 [0.1317, 0.1948] and +0.0820 [0.0545, 0.1103]. `kgx0` - `kgp`, first fact: 6,000 questions
  +0.0172 [0.0140, 0.0205] (103 gains, 0 losses; equal 0.823 -> 0.903, before_after 0.769 -> 0.784, first_last 0.848
  -> 0.856), re-weighted +0.0300 [0.0244, 0.0358]; 1,200 questions +0.0192 (23 / 0), re-weighted +0.0329. First fact of
  `kgx_tear_window_date`: 0.8055, re-weighted 0.8329 (6,000); 0.7983, re-weighted 0.8324 (1,200).
- 2026-12-15 10:53: runs 1 and 2 finished (`logs/kg_reader.log`). Run 1 (7B, 6,000 questions): 3,548 predictions copied,
  2,452 read, 2026-12-14 20:05:54 to 2026-12-15 08:20:16. Run 2 (14B, 1,200 questions): 714 copied, 486 read, 08:20:17
  to 10:53:16. The computer slept with the lid closed from 20:25:51 to 21:58:16 and from 23:20:50 to about 08:06 (only
  short maintenance wakes in between), so the wall-clock speeds in the log (17.97 and 18.87 s per question) include
  sleep; the runs continued from where they were after each wake and were not restarted. Checks before scoring: 7B
  file 6,000 rows, 6,000 distinct questions, all of the sample, no empty output, 5,829 outputs with a bracketed list
  (33 of the 2,452 newly read without one); 14B file 1,200 rows, 1,200 distinct, no empty output, 1,197 with a
  bracketed list (2 of the 486 newly read without one); every copied prediction equals its source (3,548 of 3,548;
  714 of 714).
- 2026-12-15 10:53:36: `logs/run_kg_reader_kgx0.sh` left the waiting state and started run 4 (7B,
  `kgx0_tear_window_date`: 5,178 predictions copied from `kgp_tear_window_date`, 822 to read).
- 2026-12-15 10:53: `scripts/46_kg_reader_report.py` started on the complete `kgp_tear_window_date` files (both readers).
  The `kgx0_` and `kgx_` reader outputs are incomplete and are left out by the script.

## Outcome of runs 1 and 2 (written 2026-12-15 11:01; `kgp_tear_window_date`; nothing above was changed)

Scored by `scripts/46_kg_reader_report.py` at 10:54-10:59, after both files were complete; values from
`results/kg_reader/{summary,paired,vs_first_fact,vs_timer4,between_readers}.csv`. At that time the 7B reader had 5,179
of 6,000 predictions on `kgx0_tear_window_date` and the 14B reader none; the script left both out, so no reader accuracy
on `kgx0_` or `kgx_` lists is known here. strict = reader+date, list = TimeR4's rule; brackets are 95% intervals.

| reader, questions | list | strict, sample | strict, re-weighted | list, sample | list, re-weighted |
|---|---|---|---|---|---|
| 7B, 6,000 | `tear_window_date` | 0.4525 | 0.5658 | 0.4958 | 0.6127 |
| 7B, 6,000 | `kgp_tear_window_date` | 0.4803 [0.4677, 0.4930] | 0.5889 [0.5766, 0.6009] | 0.5310 [0.5183, 0.5437] | 0.6408 [0.6291, 0.6523] |
| 14B, 1,200 | `tear_window_date` | 0.5400 | 0.6287 | 0.5642 | 0.6617 |
| 14B, 1,200 | `kgp_tear_window_date` | 0.5700 [0.5417, 0.5975] | 0.6491 [0.6223, 0.6755] | 0.5975 [0.5692, 0.6250] | 0.6835 [0.6586, 0.7077] |
| first fact of `kgp_tear_window_date`, 6,000 / 1,200 | no reader | 0.7727 / 0.7633 | 0.7923 / 0.7889 | | |
| TimeR4 released, 6,000 / 1,200 | | 0.5482 / 0.5525 | 0.6514 / 0.6582 | 0.6155 / 0.6217 | 0.7313 / 0.7397 |

- **(a)** 7B: +0.0278 [0.0210, 0.0350] (McNemar p = 1.1e-14; 314 gains, 147 losses; re-weighted +0.0231
  [0.0176, 0.0285]) -> **"the lookup list raises the reader's accuracy"**. 14B: +0.0300 [0.0142, 0.0467] (p = 4.7e-04;
  68 / 32; re-weighted +0.0204 [0.0095, 0.0317]) -> **the same wording**. Against `tear_window`: 7B +0.0948
  [0.0852, 0.1045], 14B +0.0883 [0.0675, 0.1092]; against `none`: 7B +0.1713 [0.1587, 0.1838], 14B +0.2017
  [0.1742, 0.2300].
- **(b)** 7B: 0.5889 against 0.7923, -0.2034 [-0.2167, -0.1907] -> **"the reader answers fewer questions than the
  first fact of the lookup list"**. 14B: 0.6491 against 0.7889, -0.1397 [-0.1694, -0.1102] -> **the same wording**.
  The guess recorded before the run (both readers stay below the first fact) held. Of the first fact's 4,636 hits on
  the 6,000 questions the 7B reader misses 2,054 and adds 300 of its own; the 14B reader misses 316 of 916 and adds 84.
- **(c)** 7B, 6,000 questions: strict -0.0625 [-0.0780, -0.0471] -> **"lower than TimeR4"**; list -0.0905
  [-0.1046, -0.0768] -> **"lower than TimeR4"**. 14B, 1,200 questions: strict -0.0091 [-0.0439, 0.0256] -> **"not
  distinguishable from TimeR4 at this sample size"** (no claim of equivalence); list -0.0562 [-0.0853, -0.0277] ->
  **"lower than TimeR4"**.
- **(d)** strict by type, `tear_window_date` -> `kgp_tear_window_date` (first fact of the lookup list; TimeR4):
  7B, 6,000: after_first 0.209 -> 0.306 (0.726; 0.337), before_last 0.194 -> 0.211 (0.768; 0.290), equal_multi 0.228 ->
  0.233 (0.702; 0.314), before_after 0.662 -> 0.710 (0.769; 0.609), equal 0.790 unchanged (0.823; 0.828), first_last
  0.632 unchanged (0.848; 0.911); Multiple 0.210 -> 0.250, Single 0.695 -> 0.711; entity 0.384 -> 0.420, time 0.699
  unchanged. 14B, 1,200: after_first 0.260 -> 0.290 (0.685; 0.355), before_last 0.280 -> 0.310 (0.755; 0.295),
  equal_multi 0.470 -> 0.545 (0.685; 0.285), before_after 0.720 -> 0.765 (0.770; 0.620), equal 0.825 unchanged (0.830;
  0.825), first_last 0.685 unchanged (0.855; 0.935); Multiple 0.337 -> 0.382, Single 0.743 -> 0.758.
- **(e)** 14B against 7B on the 1,200 questions, same list: +0.1100 [0.0833, 0.1375], re-weighted +0.0785
  [0.0500, 0.1071]; difference of the gains of (a): +0.0058 [-0.0133, 0.0250].
- Deviations of runs 1 and 2: none in the settings. The runs were stretched by lid-closed sleep (log above).

## Addition registered 2026-12-15 11:02: optional runs on the Hard-window lists (`kgp_hardwindow_date`, `kgx0_hardwindow_date`)

State when this was written: runs 1 and 2 are scored (outcome above); run 4 is going (7B, 5265 of 6,000 predictions
on `kgx0_tear_window_date`); no reader accuracy on a `kgx0_` or `kgx_` list has been computed; no reader output on a
Hard-window lookup list exists.

What changed since the addition of 2026-12-14 20:50: the session that edits the manuscript built
`kgx0_hardwindow_date` ("Hard window + GC") on 2026-12-14 at night, so the statement above that no such list exists
no longer holds, and the manuscript's final setting can now be compared with its Hard-window counterpart by a reader.
Known beforehand: first fact, test set, all-mpnet, `kgx0_hardwindow_date` 0.7876 against `kgx0_tear_window_date`
0.8219, difference +0.0343 [0.0326, 0.0360], Multiple -0.0043 (history file, entry of 12-14 21:35); the outcome of
runs 1 and 2 above (the readers follow the first fact of a lookup list in a minority of the changed questions).
Counted from the rank arrays only, 6,000 questions: `kgp_hardwindow_date` has 3,043 top-15 lists that no list read so
far has; `kgx0_hardwindow_date` equals `kgp_hardwindow_date` on those and has 295 more (3,338 in all).

Runs (7B only, prompt v3, k = 15, 48 new tokens, greedy; `logs/run_kg_reader_hw.sh`, which waits until
`logs/run_kg_reader_kgx0.sh` has finished; both are optional and carried out only as far as the time allows):

3. (as registered on 2026-12-14) 7B, 6,000 questions, `kgp_hardwindow_date`: 3,043 questions read, about 4.5 h awake.
7. 7B, 6,000 questions, `kgx0_hardwindow_date`: predictions copied from run 3 and the other lists, 295 read.

Decision rules: (f) as registered. **(m)** `kgx0_tear_window_date` - `kgx0_hardwindow_date`, 7B, strict, sample
mean: interval above 0 "ATC and TR add to the final lookup list with the hard window for the 7B reader"; contains 0
"no addition detected"; below 0 "ATC and TR lower the accuracy". Re-weighted difference, Multiple / Single and the
types are descriptive. A run that is not complete when the report is written is reported as not carried out, and its
file is not scored before it is complete.
- 2026-12-15 11:03 (log): `caffeinate -is bash logs/run_kg_reader_hw.sh` started in the waiting state (log
  `logs/kg_reader_hw.log`); it starts runs 3 and 7 after `logs/run_kg_reader_kgx0.sh` has finished and only if both
  `kgx0_tear_window_date` files are complete. `scripts/46_kg_reader_report.py` extended by `kgx0_hardwindow_date`
  (list, three pairs, decision (m)); a check run into a scratch directory compares its rows with the files of
  `results/kg_reader/` (the lists whose reader files are incomplete are left out by the script as before).
- 2026-12-15 11:09 (log): the check run of the extended script reproduced every row of the saved files of
  `results/kg_reader/` (532 / 924 / 672 / 1,008 / 168 rows of the five CSVs, largest difference 0.0); the new rows are
  first-fact rows of `kgx0_hardwindow_date`. The reader files of the `kgx0_`, `kgx_` and Hard-window lookup lists were
  incomplete or absent and were left out.

## Log (continued, 2026-12-15 afternoon)

- 2026-12-15 13:02: runs 4, 5 and 6 finished (`logs/kg_reader_kgx0.log`). Run 4 (7B, 6,000 questions,
  `kgx0_tear_window_date`): 5,178 predictions copied from `kgp_tear_window_date`, 822 read, 10:53:37 to 12:09:49
  (5.56 s per question). Run 5 (14B, 1,200 questions, `kgx0_tear_window_date`): 1,038 copied, 162 read, 12:09:49 to
  12:49:04 (14.49 s per question). Run 6 (optional; 7B, 6,000 questions, `kgx_tear_window_date`): 5,845 copied from
  `kgx0_tear_window_date`, 155 read, 12:49:05 to 13:02:03. No sleep in this interval. Checks before scoring: each file
  has all questions of its sample once, no empty output, gold answers equal to the question file; every copied
  prediction equals its source (5,178 / 5,178; 1,038 / 1,038; 5,845 / 5,845), and the questions without `copied_from`
  are exactly those whose top-15 list differs from the source list (822; 162; 155). Outputs with a closed bracketed
  list: 7B `kgx0` 5,796 of 6,000 (90 of the 822 newly read without one; the same 822 questions had 57 such outputs on
  `kgp`), 14B `kgx0` 1,197 of 1,200 (all 162 newly read with one), 7B `kgx` 5,798 (1 of the 155 newly read without).
  Every 7B output without a closed list starts with "[" and is a list cut at 48 new tokens; `parse_list` then splits
  at commas and `normalize` drops the punctuation, so strict still scores the first answer; under the list rule the
  answers after the cut are missing.
- 2026-12-15 13:02: run 3 started by `logs/run_kg_reader_hw.sh` (7B, `kgp_hardwindow_date`: 2,842 + 115 copied,
  3,043 to read); run 7 follows. Not complete at the time of scoring; left out by the script.
- 2026-12-15 13:02 to 13:10: `scripts/46_kg_reader_report.py` run on the complete files (log
  `logs/kg_reader_report_final.out`). Every row of the files saved at 10:59 is reproduced (532 / 924 / 672 / 1,008 /
  168 rows, largest difference 0.0); 98 / 644 / 140 / 196 / 28 rows are new. `scripts/47_kg_reader_posthoc.py` (not
  registered, descriptive) written after the scoring; it splits the questions by whether the top-15 list changed.

## Outcome of runs 4 to 6 (written 2026-12-15 13:11 to 13:15; `kgx0_tear_window_date`, `kgx_tear_window_date`; nothing above was changed)

Values from `results/kg_reader/{summary,paired,vs_first_fact,vs_timer4,between_readers}.csv`. strict = reader+date,
list = TimeR4's rule; brackets are 95% intervals. The reader values of `kgp_tear_window_date` were known when these
were computed (outcome of runs 1 and 2 above); the decision rules (g) to (l) were registered before that.

| reader, questions | list | strict, sample | strict, re-weighted | list, sample | list, re-weighted |
|---|---|---|---|---|---|
| 7B, 6,000 | `kgp_tear_window_date` | 0.4803 | 0.5889 | 0.5310 | 0.6408 |
| 7B, 6,000 | `kgx0_tear_window_date` | 0.4950 [0.4825, 0.5077] | 0.6152 [0.6033, 0.6265] | 0.5445 [0.5318, 0.5570] | 0.6650 [0.6543, 0.6754] |
| 7B, 6,000 | `kgx_tear_window_date` | 0.4968 [0.4843, 0.5095] | 0.6165 [0.6048, 0.6278] | 0.5440 [0.5315, 0.5563] | 0.6647 [0.6540, 0.6750] |
| 14B, 1,200 | `kgp_tear_window_date` | 0.5700 | 0.6491 | 0.5975 | 0.6835 |
| 14B, 1,200 | `kgx0_tear_window_date` | 0.5858 [0.5583, 0.6133] | 0.6729 [0.6479, 0.6977] | 0.6133 [0.5858, 0.6408] | 0.7101 [0.6885, 0.7316] |
| first fact of `kgx0_tear_window_date`, 6,000 / 1,200 | no reader | 0.7898 / 0.7825 | 0.8223 / 0.8218 | | |
| first fact of `kgx_tear_window_date`, 6,000 / 1,200 | no reader | 0.8055 / 0.7983 | 0.8329 / 0.8324 | | |
| TimeR4 released, 6,000 / 1,200 | | 0.5482 / 0.5525 | 0.6514 / 0.6582 | 0.6155 / 0.6217 | 0.7313 / 0.7397 |

- **(g)** `kgx0_tear_window_date` - `kgp_tear_window_date`, strict, sample. 7B: +0.0147 [0.0107, 0.0188] (McNemar
  p = 4.5e-12; 123 gains, 35 losses; re-weighted +0.0263 [0.0193, 0.0333]) -> **"the follow-up rules raise the
  reader's accuracy"**. 14B: +0.0158 [0.0067, 0.0250] (p = 0.0017; 26 / 7; re-weighted +0.0237 [0.0081, 0.0399]) ->
  **the same wording**. The accuracy on the Multiple types does not change (3 of the 822 changed lists belong to Multiple types; 1 of the
  162); re-weighted Single:
  7B +0.0370 [0.0272, 0.0470], 14B +0.0333 [0.0111, 0.0562]. First fact on the 6,000 questions: +0.0172
  [0.0140, 0.0205] (103 / 0), re-weighted +0.0300.
- **(h)** `kgx0_tear_window_date` - `tear_window_date`, strict, sample. 7B: +0.0425 [0.0343, 0.0508] (p = 1.8e-24;
  437 / 182; re-weighted +0.0494 [0.0406, 0.0584]) -> **"the final lookup list raises the reader's accuracy"**. 14B:
  +0.0458 [0.0275, 0.0650] (p = 2.8e-06; 94 / 39; re-weighted +0.0441 [0.0250, 0.0637]) -> **the same wording**.
  Against `tear_window` (the registered main setting): 7B +0.1095 [0.0993, 0.1197] (re-weighted +0.1511
  [0.1393, 0.1628]), 14B +0.1042 [0.0825, 0.1258] (re-weighted +0.1293 [0.1051, 0.1539]). Against `none`: 7B +0.1860
  [0.1730, 0.1988] (re-weighted +0.2150 [0.2004, 0.2294]), 14B +0.2175 [0.1892, 0.2467] (re-weighted +0.2046
  [0.1751, 0.2348]). The first fact gains +0.2638 [0.2525, 0.2753] over `tear_window_date` on the same 6,000
  questions (re-weighted +0.1940).
- **(i)** reader - first fact of `kgx0_tear_window_date`, re-weighted. 7B: 0.6152 against 0.8223, -0.2071
  [-0.2203, -0.1940] -> **"the reader answers fewer questions than the first fact of the lookup list"**. 14B: 0.6729
  against 0.8218, -0.1489 [-0.1785, -0.1194] -> **the same wording**. Sample means: 7B -0.2948 (reader only 297, first
  fact only 2,066), 14B -0.1967 (83 / 319). Multiple, re-weighted: 7B 0.2534 against 0.7378, 14B 0.3500 against
  0.7128; Single: 7B 0.7616 against 0.8564, 14B 0.8035 against 0.8658.
- **(j)** against TimeR4's released predictions, re-weighted. 7B, 6,000 questions: strict 0.6152 against 0.6514,
  -0.0362 [-0.0513, -0.0213] -> **"lower than TimeR4"**; list 0.6650 against 0.7313, -0.0663 [-0.0794, -0.0531] ->
  **"lower than TimeR4"**. 14B, 1,200 questions: strict 0.6729 against 0.6582, +0.0147 [-0.0197, 0.0497] -> **"not
  distinguishable from TimeR4 at this sample size"** (no claim of equivalence; the interval reaches from 0.020 below
  to 0.050 above); list 0.7101 against 0.7397, -0.0296 [-0.0578, -0.0015] -> **"lower than TimeR4"** (upper end
  -0.0015). Sample means, 14B: strict +0.0333 [-0.0008, 0.0667] (McNemar p = 0.06; 238 / 198), list -0.0083
  [-0.0392, 0.0225]. First fact of `kgx0_tear_window_date` against TimeR4 on the 6,000 questions: +0.1709
  [0.1572, 0.1850] against its strict value, +0.0910 [0.0786, 0.1034] against its list value.
- **(k)** strict by type, `tear_window_date` -> `kgp_tear_window_date` -> `kgx0_tear_window_date` (first fact of
  `kgx0_tear_window_date`; TimeR4). 7B, 6,000: after_first 0.209 -> 0.306 -> 0.306 (0.726; 0.337), before_last 0.194
  -> 0.211 -> 0.211 (0.768; 0.290), equal_multi 0.228 -> 0.233 -> 0.233 (0.702; 0.314), before_after 0.662 -> 0.710 ->
  0.724 (0.784; 0.609), equal 0.790 -> 0.790 -> 0.864 (0.903; 0.828), first_last 0.632 -> 0.632 -> 0.632 (0.856;
  0.911); Multiple 0.2103 -> 0.2500 -> 0.2500, Single 0.6947 -> 0.7107 -> 0.7400; entity 0.3840 -> 0.4196 -> 0.4386,
  time 0.6989 -> 0.6989 -> 0.6981. 14B, 1,200: after_first 0.260 -> 0.290 -> 0.290 (0.685; 0.355), before_last 0.280
  -> 0.310 -> 0.310 (0.755; 0.295), equal_multi 0.470 -> 0.545 -> 0.545 (0.685; 0.285), before_after 0.720 -> 0.765 ->
  0.810 (0.785; 0.620), equal 0.825 -> 0.825 -> 0.865 (0.915; 0.825), first_last 0.685 -> 0.685 -> 0.695 (0.870;
  0.935); Multiple 0.3367 -> 0.3817 -> 0.3817, Single 0.7433 -> 0.7583 -> 0.7900; entity 0.4806 -> 0.5194 -> 0.5399,
  time 0.7426 unchanged. 14B against 7B on the 1,200 questions, `kgx0_tear_window_date`: +0.1075 [0.0808, 0.1342],
  re-weighted +0.0702 [0.0424, 0.0983]; difference of the gains of (h): +0.0033 [-0.0175, 0.0242], of (g): -0.0025
  [-0.0117, 0.0067].
- **(l)** (optional run 6) `kgx_tear_window_date` - `kgx0_tear_window_date`, 7B, strict, sample: +0.0018
  [0.0002, 0.0035] -> **"the listing-order tie rule raises the 7B reader's accuracy"** by the registered interval rule.
  To be read with: 19 gains against 8 losses, McNemar p = 0.054, re-weighted +0.0013 [0.0001, 0.0026]; under the list
  rule -0.0005 [-0.0020, 0.0010] (9 / 12); the first fact gains +0.0157 [0.0127, 0.0190] (95 / 1) on the same
  questions, so the reader takes over about a ninth of it. The 14B reader did not read this list.
- (f), (m) (optional runs 3 and 7, Hard-window lists): not complete when this was written; nothing scored.
- Deviations of runs 4 to 6: none.
- Post hoc, not registered (`scripts/47_kg_reader_posthoc.py`, `results/kg_reader/posthoc_changed_lists.csv`): on the
  3,274 of the 6,000 questions whose top-15 list differs between `tear_window_date` and `kgx0_tear_window_date` the
  first fact goes from 0.2880 to 0.7715 and the 7B reader from 0.3400 to 0.4178; on the 648 of the 1,200 questions the
  first fact goes from 0.2778 to 0.7608, the 7B reader from 0.3133 to 0.3920 and the 14B reader from 0.4306 to 0.5154.
  The two stages differ: first stage (2,452 questions, 2,076 of them of Multiple types) first fact 0.1383 -> 0.7418,
  7B 0.2072 -> 0.2753; follow-up rules (822 questions, 819 of them of Single types) first fact 0.7348 -> 0.8601, 7B
  0.7360 -> 0.8431.
- 2026-12-15 13:18 (log): `scripts/48_kg_reader_tables.py` prints the tables of the report from the CSVs of
  `results/kg_reader/` (formatting only). Report section written: `reports/TEAR_강한시스템_결합실험_2026-12.md`, section 7.

## Log (continued, 2026-12-15 evening)

- 2026-12-15 17:33: optional runs 3 and 7 finished (`logs/kg_reader_hw.log`). Run 3 (7B, 6,000 questions,
  `kgp_hardwindow_date`): 2,957 predictions copied (2,842 from the reader files of `hardwindow_date` and
  `tear_window_date`, 115 from `kgp_tear_window_date`), 3,043 read, 13:02:16 to 17:09:25 (4.87 s per question). Run 7
  (7B, 6,000 questions, `kgx0_hardwindow_date`): 5,705 copied (4,821 from `kgp_hardwindow_date`, 594 from
  `kgx0_tear_window_date`, 290 from `kgp_tear_window_date`), 295 read, 17:09:25 to 17:33:29. No sleep during the runs.
  Checks before scoring: both files have the 6,000 questions once, no empty output, gold answers equal to the question
  file; for every row with `copied_from` the top-15 list equals the list of the named source and the prediction equals
  the source's prediction (0 differences in both files). Outputs without a closed bracketed list among the newly read:
  24 of 3,043 and 6 of 295, all lists cut at 48 new tokens.
- 2026-12-15 17:49 to 17:56: `scripts/46_kg_reader_report.py` run on the complete files (log
  `logs/kg_reader_report_hw.out`, unchanged script). Every row saved at 13:10 is reproduced (630 / 1,568 / 812 / 1,204 /
  196 rows, largest difference 0.0); 56 / 280 / 112 / 112 / 0 rows are new. `scripts/48_kg_reader_tables.py` extended
  by the tables of the Hard-window comparison (formatting only).

## Outcome of runs 3 and 7 (written 2026-12-15 18:16; `kgp_hardwindow_date`, `kgx0_hardwindow_date`, 7B only; nothing above was changed)

The reader values of `kgp_tear_window_date`, `kgx0_tear_window_date` and `kgx_tear_window_date` were known when these
were computed. strict = reader+date, list = TimeR4's rule; brackets are 95% intervals; 6,000 questions.

| list | 7B strict, sample | 7B strict, re-weighted | 7B list, sample | 7B list, re-weighted | first fact, sample / re-weighted |
|---|---|---|---|---|---|
| `hardwindow_date` | 0.4127 | 0.5427 | 0.4588 | 0.5921 | 0.2943 / 0.4061 |
| `kgp_hardwindow_date` | 0.4908 [0.4780, 0.5035] | 0.5968 [0.5847, 0.6091] | 0.5435 [0.5308, 0.5565] | 0.6514 [0.6397, 0.6629] | 0.6808 / 0.6562 |
| `kgx0_hardwindow_date` | 0.5098 [0.4972, 0.5225] | 0.6273 [0.6161, 0.6388] | 0.5577 [0.5450, 0.5702] | 0.6754 [0.6647, 0.6857] | 0.7632 / 0.7891 |
| `kgp_tear_window_date` | 0.4803 | 0.5889 | 0.5310 | 0.6408 | 0.7727 / 0.7923 |
| `kgx0_tear_window_date` | 0.4950 | 0.6152 | 0.5445 | 0.6650 | 0.7898 / 0.8223 |

- **(f)** `kgp_tear_window_date` - `kgp_hardwindow_date`, 7B, strict, sample: -0.0105 [-0.0215, 0.0007] (McNemar
  p = 0.07; 541 gains, 604 losses; re-weighted -0.0080 [-0.0189, 0.0029]) -> **"no addition detected"**. Under the list
  rule -0.0125 [-0.0235, -0.0020]. By type: first_last 0.682 -> 0.632 (-0.050 [-0.080, -0.020]), before_after 0.669 ->
  0.710 (+0.041 [0.016, 0.067]), after_first 0.321 -> 0.306, before_last 0.231 -> 0.211, equal_multi 0.246 -> 0.233,
  equal 0.796 -> 0.790 (these four intervals contain 0); time answers -0.0467 [-0.0697, -0.0238], entity answers
  -0.0004 [-0.0132, 0.0124]. First fact on the same questions: +0.0918 [0.0838, 0.1000].
- **(m)** `kgx0_tear_window_date` - `kgx0_hardwindow_date`, 7B, strict, sample: -0.0148 [-0.0252, -0.0045] (McNemar
  p = 0.0055; 457 gains, 546 losses; re-weighted -0.0121 [-0.0211, -0.0031]) -> **"ATC and TR lower the accuracy"**.
  Under the list rule -0.0132 [-0.0238, -0.0027] (re-weighted -0.0104 [-0.0196, -0.0011]). Re-weighted Multiple
  -0.0162 [-0.0347, 0.0020], Single -0.0105 [-0.0208, 0.0002]. By type: first_last 0.688 -> 0.632 (-0.056
  [-0.087, -0.026]); the other five intervals contain 0 (after_first 0.320 -> 0.306, before_last 0.231 -> 0.211,
  equal_multi 0.246 -> 0.233, before_after 0.714 -> 0.724, equal 0.860 -> 0.864); time answers 0.7456 -> 0.6981
  (-0.0475 [-0.0705, -0.0245]), entity answers -0.0058 [-0.0173, 0.0060]. The first fact goes the other way on the
  same questions: +0.0267 [0.0212, 0.0322] (re-weighted +0.0331 [0.0281, 0.0382]; first_last 0.688 -> 0.856, time
  answers 0.7441 -> 0.8789). So with group completion ATC and TR raise the accuracy of the first fact and lower that
  of the 7B reader, and the loss sits on first_last questions and time answers.
- Descriptive. Group completion on the Hard-window list: `kgx0_hardwindow_date` - `hardwindow_date` +0.0972
  [0.0873, 0.1070] (re-weighted +0.0846 [0.0748, 0.0946]); follow-up rules on it: `kgx0_hardwindow_date` -
  `kgp_hardwindow_date` +0.0190 [0.0142, 0.0240]. Reader against the first fact of `kgx0_hardwindow_date`,
  re-weighted: 0.6273 against 0.7891, -0.1618 [-0.1753, -0.1482]. Against TimeR4, re-weighted: strict -0.0241
  [-0.0390, -0.0087], list -0.0559 [-0.0695, -0.0422]. Without group completion the order was the other one for this
  reader: `hardwindow_date` 0.4127, `tear_window_date` 0.4525 (after_first 0.097 / 0.209, before_last 0.124 / 0.194,
  equal_multi 0.164 / 0.228, before_after 0.613 / 0.662, equal 0.796 / 0.790, first_last 0.682 / 0.632).
- Deviations of runs 3 and 7: none. The 14B reader did not read the Hard-window lookup lists.
