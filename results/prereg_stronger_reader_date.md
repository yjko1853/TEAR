# Pre-registration: the 14B reader on the stated-period lists, and a same-question comparison with TimeR4's released predictions

Registered 2026-12-14 08:32, before any output of the 14B reader on a stated-period list existed (the directory
`results/stronger_reader_date/` did not exist). The result is reported whatever it shows (report
`reports/TEAR_강한시스템_결합실험_2026-12.md`, separate section; history file; CSVs under
`results/stronger_reader_date/`). Later changes are listed at the end as deviations with their reason. The manuscript
and the supplementary material are not edited by this experiment.

Requested on 2026-12-14 by the session that edits the manuscript, on the user's wish to see whether an untrained
pipeline with TEAR reaches the range of a trained system ("60-70%"). No download, no paid API, no account.

## Question

The stronger-reader experiment (`results/prereg_stronger_reader.md`) read the lists of the registered main setting.
The manuscript also reports, as a post hoc extension, a window built from a period that the question states after
"in" / "on" (`results/prereg_date_window.md`; rerankers `tear_window_date`, `hardwindow_date`). (1) What does the 14B
reader answer on those lists? (2) On the same questions and under the same scoring rule, how does that compare with the
released predictions of TimeR4, a system with a fine-tuned retriever, a GPT-3.5 question rewriting step and a
fine-tuned reader?

## What was known before the run (so that nobody reads this as blind)

- **This is post hoc twice over.** The stated-period rule is itself a post hoc extension of the manuscript's registered
  setting, and this experiment was designed after the results of the stronger-reader experiment were seen.
- Stronger-reader experiment, same 1,200 questions, reader+date: 14B `none` 0.3683, `hardwindow` 0.4392, `tear_window`
  0.4817 (re-weighted 0.4682 / 0.5147 / 0.5436); 7B 0.3083 / 0.3475 / 0.3742 (re-weighted 0.4044 / 0.4344 / 0.4650).
- Values computed by the requesting session on 2026-12-14 from existing prediction files (its scratch script
  `same_rule_vs_timer4.py`; descriptive, post hoc). "strict" = reader+date, "list" = TimeR4's repository rule (below).
  On the 1,200 questions, re-weighted to the test distribution: TimeR4's released predictions strict 0.6582 /
  list 0.7397 (Multiple types, strict 0.3169); 14B `tear_window` 0.5436 / 0.5686 (Multiple 0.2904); 7B `tear_window`
  0.4650 / 0.4956; 7B `tear_window_date` 0.5565 / 0.6010. On the 6,000-question sample, re-weighted: TimeR4 0.6514 /
  0.7313; 7B `tear_window` 0.4641 / 0.5024; 7B `tear_window_date` 0.5658 / 0.6127.
- The 7B reader's result on the stated-period lists is in the manuscript (6,000 questions, reader+date 0.386 -> 0.453;
  re-weighted 0.464 -> 0.566), as are the LLM-free values of the lists (TEAR+window 0.502 -> 0.633 on the test set).
- Counted before registration, from the rank arrays only (no reader output involved): the top-15 list of
  `tear_window_date` differs from that of `tear_window` in 168 of the 1,200 questions (103 `equal`, 65 `equal_multi`),
  that of `hardwindow_date` from `hardwindow` in 168 (105 `equal`, 63 `equal_multi`). For the other 1,032 questions the
  14B reader's answer is the one already read and already scored, so the result can move only through those 168
  questions per setting.
- Guess of the requesting session, recorded and not tested: the 7B reader gained about 0.10 (re-weighted) from the
  stated period, so the 14B reader may reach about 0.63.

## Setting (the stronger-reader experiment with two more lists)

- Reader `mlx-community/Qwen2.5-14B-Instruct-4bit`, `scripts/07_read_with_llm.py --dataset multitq_orig --tag
  rule_v2_ground_exact_anydate --questions questions.json --sample sample_stronger_reader.json --prompt v3 --k 15
  --batch 1 --max_tokens 256`, greedy decoding: exactly the stronger-reader experiment (256 new tokens were fixed there
  by its format rule). The prompt is not edited.
- Questions: the 1,200 of `cache/multitq_orig/sample_stronger_reader.json` (200 per type).
- Settings, read in this order: `tear_window_date` (primary), `hardwindow_date` (secondary). Rank arrays
  `cache/multitq_orig/rerank/{tear_window_date,hardwindow_date}_rule_v2_ground_exact_anydate_top30_ids.npy`, written
  on 2026-11-21 by the stated-period extension and not changed here.
- Copies (`scripts/14_reuse_across_settings.py`; greedy decoding makes them lossless): where the top-15 list of a
  question equals a list the 14B reader has already read, the prediction is copied. Sources for `tear_window_date`:
  `tear_window`, `hardwindow`, `none` of `results/stronger_reader/pred/`; for `hardwindow_date`: `hardwindow`,
  `tear_window`, `none` of that directory, then `tear_window_date` of this experiment. Only the remaining questions are
  read (168, then at most 168; about 16 s each in the stronger-reader experiment, so about 1.5 h awake in all).
  Predictions `results/stronger_reader_date/pred/`.
- 7B values: existing predictions on the same questions (`results/qwen_ground/`, `results/qwen_ground_date/`, 48 new
  tokens); nothing is read again with the 7B reader.
- TimeR4: `external/TimeR4_results/unzipped/results/MultiTQ/finetuned_llama2/predictions.jsonl` (the authors' released
  predictions, 54,584 rows in the order of `cache/multitq/questions.json`). The alignment is checked by the report
  script: question text and gold answers of every row must equal those of the question file. Nothing of TimeR4 is run.
- No accuracy of the new settings is computed before both are complete or the run is abandoned. The report script
  refuses to score the new settings while a prediction is missing.

## Measures

- **strict** (primary): reader+date, the manuscript's main reader measure: exact match of the first answer of the first
  bracketed list, time answers cut to the granularity the question asks (`scripts/40_stronger_reader_report.py`).
- **list** (secondary): the rule of TimeR4's repository: a question counts as answered when some gold answer is a
  substring of the joined answer list after normalisation (`tear.evaluation.hits.score_reader_record`,
  `hit_any_lenient`; no date cut). The same code scores our outputs and TimeR4's.
- Both as the mean over the 1,200 questions (type-balanced) and re-weighted to the test set's type distribution.
  Intervals: paired bootstrap over questions for the sample mean, bootstrap with resampling within type for the
  re-weighted value; 10,000 draws, seed 0. McNemar test with continuity correction on the sample.
- Also reported: the LLM-free answer of the first fact of each list; values per question type, for Multiple and Single
  (re-weighted within the label), for entity and time answers; the share of outputs with a bracketed list; the number
  of copied predictions.

## Comparisons and decision rules

(a) Within the 14B reader, strict, all 1,200 questions (sample mean; the re-weighted difference is given next to it):
  - `tear_window_date` - `tear_window`: interval entirely above 0: "the stated period raises the 14B reader's accuracy";
    contains 0: "no change detected"; entirely below 0: "it lowers the accuracy".
  - `tear_window_date` - `hardwindow_date`: interval entirely above 0: "ATC and TR add to the hard window with the
    stated period for this reader"; contains 0: "no addition detected"; entirely below 0: "they lower the accuracy".
  - `tear_window_date` - `none`: reported with its interval (the total gain of the extended pipeline).
(b) The same three comparisons for the 7B reader and the difference of gains between the readers (14B - 7B, paired
  bootstrap): descriptive.
(c) Against TimeR4's released predictions on the same 1,200 questions: 14B `tear_window_date` - TimeR4, for strict and
  for list, sample mean and re-weighted. **Decision on the re-weighted difference, for each measure separately**: 95%
  interval contains 0: "not distinguishable from TimeR4 at this sample size"; entirely below 0: "lower than TimeR4";
  entirely above 0: "higher than TimeR4". "Not distinguishable" is not a claim of equality; the interval is reported
  and its width states what the sample can and cannot exclude. Values for Multiple and Single and per question type are
  reported in the same table and are descriptive. The table's heading states that TimeR4 uses a retriever fine-tuned on
  MultiTQ, question rewriting with GPT-3.5 and a fine-tuned reader, while our pipeline is untrained.
(d) The list-rule values of the 14B reader with `none`, `hardwindow` and `tear_window` (existing predictions) are given
  in the same table as (c), with their differences from TimeR4: descriptive.

## Outputs

`scripts/45_stronger_reader_date_report.py` -> `results/stronger_reader_date/`: `per_question.csv`, `summary.csv`,
`paired.csv`, `vs_timer4.csv`, `summary.md`. Driver `logs/run_stronger_reader_date.sh`, log
`logs/stronger_reader_date.log`.

## Limits stated beforehand

- One reader, 4-bit, one dataset, 1,200 type-balanced questions; the stated-period rule is a post hoc extension and
  changes only `equal` and `equal_multi` questions.
- The comparison with TimeR4 is between complete systems that differ in retriever, rewriting, reader and training, on
  a 1,200-question sample; it does not say which component accounts for a difference, and TimeR4 itself is not run.
- The strict rule is ours and the list rule is TimeR4's; a system tuned to one rule may lose under the other, which is
  why both are reported and neither is called the fair one.

## Log of fixed values and deviations

- 2026-12-14 08:33: run started (`caffeinate -is bash logs/run_stronger_reader_date.sh`, log
  `logs/stronger_reader_date.log`; no other reader running, AC power). To read: 168 questions for `tear_window_date`,
  then at most 168 for `hardwindow_date` (159 if the lists equal to `tear_window_date` are copied); expected about
  1.5 h awake at about 16 s per question. The run resumes from the prediction files if interrupted.
- 2026-12-14 08:34: the two time stamps above were first written as 08:45 and 08:50 from a wrong guess of the clock
  and corrected to the times of the file and of the log (`logs/stronger_reader_date.log`: start 08:33:06). Nothing
  else was changed.
- 2026-12-14 08:36: `scripts/45_stronger_reader_date_report.py` written while the run was going and checked with
  `--known_only` (the 14B `_date` settings left out, output to a scratch directory): it reproduces the values listed
  under "What was known before the run" (TimeR4 0.6582 / 0.7397, Multiple 0.3169; 14B `tear_window` 0.5436 / 0.5686;
  7B `tear_window_date` 0.5565 / 0.6010). TimeR4 alignment: 54,584 rows, question text and gold answers differ in 0.
  No output of the 14B reader on a stated-period list was scored.
- 2026-12-14 09:53: run finished (`logs/stronger_reader_date.log`: start 08:33:06, done 09:53:36; no sleep or wake
  event in `pmset -g log` in that interval, AC power). `tear_window_date`: 1,032 copied (all from `tear_window`; the
  stored `copied_from` field of 89 of them reads `none` because those `tear_window` predictions were themselves copies),
  168 read in 2,726 s (16.23 s per question). `hardwindow_date`: 1,032 copied from `hardwindow`, 9 from
  `tear_window_date`, 159 read in 2,090 s (13.15 s per question). 327 outputs were read in all. Both files: 1,200
  unique questions, all in the sample, no empty output, 1,198 outputs with a bracketed list. No restart, no deviation
  from the registered setting.
- 2026-12-14 09:54: first scoring of the two new settings (`scripts/45_stronger_reader_date_report.py`, unchanged since
  the `--known_only` check).

## Outcome (2026-12-14 09:54, `results/stronger_reader_date/`)

All values: 1,200 questions, 200 per type. "Re-weighted" = to the test type distribution, bootstrap within type.

Accuracy of the 14B reader (strict = reader+date / list = TimeR4's repository rule):

| setting | strict, sample | strict, re-weighted | list, sample | list, re-weighted |
|---|---|---|---|---|
| none | 0.3683 | 0.4682 | 0.3808 | 0.4860 |
| hardwindow | 0.4392 | 0.5147 | 0.4583 | 0.5391 |
| tear_window | 0.4817 | 0.5436 | 0.5017 | 0.5686 |
| hardwindow_date | 0.4925 | 0.6032 | 0.5150 | 0.6340 |
| tear_window_date | 0.5400 [0.5117, 0.5675] | 0.6287 [0.6018, 0.6552] | 0.5642 [0.5358, 0.5917] | 0.6617 [0.6369, 0.6864] |
| TimeR4, released predictions | 0.5525 | 0.6582 [0.6324, 0.6832] | 0.6217 | 0.7397 [0.7188, 0.7602] |

**(a) Registered decisions, 14B reader, strict, sample.**
- `tear_window_date` - `tear_window`: +0.0583 [0.0450, 0.0725], McNemar p = 2.5e-15, 73 gained / 3 lost ->
  **"the stated period raises the 14B reader's accuracy"**. Re-weighted +0.0852 [0.0664, 0.1046]. The change is
  confined to `equal` (0.575 -> 0.825) and `equal_multi` (0.370 -> 0.470), the only types whose lists change.
- `tear_window_date` - `hardwindow_date`: +0.0475 [0.0250, 0.0700], p = 8.5e-05, 130 / 73 -> **"ATC and TR add to the
  hard window with the stated period for this reader"**. Re-weighted +0.0255 [0.0045, 0.0469]; Multiple types
  +0.1217 [0.0849, 0.1596], Single types -0.0134 [-0.0397, 0.0124] (re-weighted within the group).
- `tear_window_date` - `none` (reported): +0.1717 [0.1442, 0.1983], p = 9.1e-31, 261 / 55; re-weighted
  +0.1605 [0.1327, 0.1891].
- Secondary pair `hardwindow_date` - `hardwindow`: +0.0533 [0.0408, 0.0667], 67 / 3.

**(b) 7B reader and difference of gains (descriptive).** `tear_window_date` - `tear_window`: 7B +0.0617
[0.0475, 0.0758] (78 / 4); 14B - 7B -0.0033 [-0.0150, 0.0083]. `tear_window_date` - `hardwindow_date`: 7B +0.0350
[0.0117, 0.0583]; 14B - 7B +0.0125 [-0.0142, 0.0392]. `tear_window_date` - `none`: 7B +0.1275 [0.1017, 0.1533];
14B - 7B +0.0442 [0.0167, 0.0725], re-weighted +0.0084 [-0.0203, 0.0372]. 7B accuracy with `tear_window_date`:
0.4358, re-weighted 0.5565.

**(c) Registered decisions against TimeR4's released predictions, re-weighted difference (14B `tear_window_date` -
TimeR4).**
- strict: 0.6287 against 0.6582, -0.0295 [-0.0647, 0.0049] -> **"not distinguishable from TimeR4 at this sample
  size"**. Sample: 0.5400 against 0.5525, -0.0125 [-0.0458, 0.0208], McNemar p = 0.50, 205 ours only / 220 TimeR4
  only. The interval reaches down to -0.065 and its upper end is 0.005; this is not a claim of equality.
- list: 0.6617 against 0.7397, -0.0781 [-0.1071, -0.0492] -> **"lower than TimeR4"**. Sample: 0.5642 against 0.6217,
  -0.0575 [-0.0883, -0.0267], p = 0.0003, 146 / 215.
- Multiple types, re-weighted: strict 0.3108 against 0.3169 (-0.0061 [-0.0581, 0.0439]); list 0.3188 against 0.3312
  (-0.0124 [-0.0644, 0.0394]). Single types: strict 0.7573 against 0.7963 (-0.0389 [-0.0825, 0.0050]); list 0.8003
  against 0.9050 (-0.1046 [-0.1400, -0.0695]).
- Per type, strict (ours / TimeR4): after_first 0.260 / 0.355; before_after 0.720 / 0.620; before_last 0.280 / 0.295;
  equal 0.825 / 0.825; equal_multi 0.470 / 0.285; first_last 0.685 / 0.935. Per type, list: 0.270 / 0.355; 0.785 /
  0.900; 0.285 / 0.295; 0.880 / 0.890; 0.480 / 0.355; 0.685 / 0.935. Time answers, strict: 0.743 / 0.963; entity
  answers 0.481 / 0.432.
- The two rules disagree because TimeR4's released answers often hold the gold answer in a position other than the
  first: its `before_after` value is 0.900 under the list rule and 0.620 under the strict rule. As registered, neither
  rule is called the fair one. The list rule is the one under which TimeR4's published figure (72.8) is reproduced.

**(d) List-rule values of the settings already read** are in the table above (`none` 0.4860, `hardwindow` 0.5391,
`tear_window` 0.5686 re-weighted). Other systems against TimeR4, re-weighted strict difference: 14B `tear_window`
-0.1146 [-0.1502, -0.0789]; 14B `hardwindow_date` -0.0550 [-0.0881, -0.0217]; 7B `tear_window_date` -0.1017
[-0.1368, -0.0662].

Descriptive, not tested: the answer of the first fact of the `tear_window_date` list, without a reader, is correct in
0.5217 of the questions (re-weighted 0.6274), against 0.5400 (0.6287) for the 14B reader on the same lists.

The guess recorded beforehand (about 0.63) is close to the result (0.6287); it was a guess and nothing was tuned
towards it.
