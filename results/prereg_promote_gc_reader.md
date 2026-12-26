# Pre-registration: TR-promote under group completion, read by the local readers (experiment 5)

Registered 2026-12-15 19:14, before the new lists were built on the test questions and before any value of them
(first fact or reader) was computed. The result is reported whatever it shows. Later changes are listed as deviations
with their reason. Requested by the manuscript session (`tear-final-review`) after the user's approval of 2026-12-15
("네, 확인해줘"); local models only, no paid API, no download.

## Question

With group completion (GC) the 7B reader answers fewer questions on the final list `kgx0_tear_window_date` ("TEAR+GC")
than on `kgx0_hardwindow_date` ("Hard window + GC"): 0.4950 against 0.5098 on the 6,000 sample (reader+date; registered
verdict (m) of `results/prereg_kg_reader.md`, -0.0148 [-0.0252, -0.0045]). The loss is on `first_last` questions (0.632
against 0.688) and on time answers, while the first fact of the list is better with ATC and TR (0.856 against 0.688 on
`first_last`). GC replaces only the head of the base list; where no lookup applies, and behind the head, the list is
the base list, so the down-weighting of TR (every non-representative of a group x lambda2) is still in it.
The registered experiment of 2026-10-31 (`results/prereg_tr_promote.md`, no GC, no stated-period window) found that the
promote form of TR (the representative is lifted to its group's best score, nothing is down-weighted) restores the 7B
reader on `first_last` (0.632 -> 0.714) and lowers it on `before_last` (0.194 -> 0.161).

Question: if TR's down-weighting in the base list is replaced by the promote form and GC is applied unchanged, does the
7B reader's accuracy on the final list rise?

## Lists (fixed before the run; no tuning)

- `tear_window_promote_date`: ATC (lambda1 = 0.8), then `promote_scores` over `tr_rep_date`, then the window with the
  stated period (score -10 outside `window_date`). `tr_rep_date` is to `tr_rep` what `tr_date` is to `tr`: the group
  representatives are chosen among the candidates that are valid for the before/after constraint and, when the question
  states a period with 'in' / 'on', inside that period; without a stated period it equals `tr_rep`. This is
  `tear_window_date` with the TR step replaced by the promote form of 2026-10-31; nothing else differs.
- `kgp_tear_window_promote_date`: the first-stage lookup on top of it (`tear.rerank.kgx.kgx_list` with every flag off).
- `kgx0_tear_window_promote_date`: the final lookup on top of it (`kgx_list(ties=False)`: the follow-up rules, without
  the listing-order tie rule R1). This is the list the readers read ("TEAR-promote+GC").
- The lookup code (`tear/rerank/kgexec.py`, `tear/rerank/kgx.py`) is used unchanged. Two of its rules take the relation
  of the first fact of the base list (stated period with a first/last cue; first/last question without a date), so a
  lookup head can differ from that of `kgx0_tear_window_date` where the promote form changes the first fact of the base.
- Code: additive changes `tear/rerank/features.py` (`tr_rep_date`, only with `date_window`) and `tear/rerank/core.py`
  (`tear_window_promote_date`); `scripts/49_promote_gc_lists.py` builds the three arrays (new names in
  `cache/multitq_orig/rerank/`, tag `rule_v2_ground_exact_anydate`) and stops unless (1) the features and the reranker
  reproduce the saved `tear_window_date` and `tear_window_promote` arrays exactly, (2) `tr_rep_date` equals `tr_rep` on
  every question without a stated period, (3) the lookup code on the saved `tear_window_date` reproduces the saved
  `kgp_tear_window_date` and `kgx0_tear_window_date` exactly. No existing array or output is replaced.

## Runs

1. **7B** (`mlx-community/Qwen2.5-7B-Instruct-4bit`, prompt v3, k = 15, 48 new tokens, greedy, batch 1; the reader of
   the main experiments), `cache/multitq_orig/sample_6000.json`, list `kgx0_tear_window_promote_date`. Where the top-15
   list is identical to a list this reader has already read (`kgx0_tear_window_date`, `kgp_tear_window_date`,
   `kgx_tear_window_date`, `kgx0_hardwindow_date`, `kgp_hardwindow_date`, `tear_window_date`, `hardwindow_date`,
   `tear_window_promote`, `tr_promote`, `tear_window`, `hardwindow`, `none`) the prediction is copied
   (`scripts/14_reuse_across_settings.py`: identical prompt, greedy decoding); the other questions are read.
2. **14B, optional** (`mlx-community/Qwen2.5-14B-Instruct-4bit`, 256 new tokens, otherwise the same),
   `cache/multitq_orig/sample_stronger_reader.json` (1,200), the same list, copies from the lists this reader has read.
   It is made after run 1 is scored, unless the point estimate of the primary difference (P) is zero or negative; in
   that case it is not made and the report says so. It is a secondary run: its verdict does not change (P).
3. First fact (no LLM): all 54,584 test questions, `scripts/50_promote_gc_llmfree.py` (the functions of
   `scripts/41_kgx_eval.py`), for the three new lists and their counterparts without promote.

Predictions: `results/promote_gc_reader/pred/`. Background, `caffeinate`, power connected; an interrupted run is
resumed from the prediction file. The number of questions to read (by type) and the expected time are written to the
log below and to the history file before the reader starts.

## Measures and decisions

Scoring is that of experiment 4 (`scripts/46_kg_reader_report.py`, run through `scripts/51_promote_gc_reader_report.py`,
which adds the new lists and pairs and writes to `results/promote_gc_reader/`; every row of `results/kg_reader/*.csv`
must be reproduced): strict = reader+date (first answer of the first list, exact match, time answers cut to the asked
granularity), list = TimeR4's repository rule; sample value and value re-weighted to the type distribution of the test
set; McNemar with continuity correction; paired bootstrap, 10,000 draws, seed 0.

- **(P) primary.** 7B, 6,000 questions, strict, sample: `kgx0_tear_window_promote_date` - `kgx0_tear_window_date`.
  95% interval above 0 -> "the promote form raises the 7B reader's accuracy on the final list"; below 0 -> "it lowers
  the accuracy"; containing 0 -> "no change confirmed".
- **(H) secondary.** The same reader and questions, `kgx0_tear_window_promote_date` - `kgx0_hardwindow_date`:
  interval above 0 -> "higher than Hard window + GC"; below 0 -> "lower than Hard window + GC"; containing 0 -> "not
  distinguishable from Hard window + GC at this sample size". No equivalence is claimed from the last case.
- **(T) by type, reported with intervals, no verdict words.** The six types (the hypothesis names `first_last`, where a
  gain is expected, and `before_last`, where the 2026-10-31 run lost), Multiple / Single, entity / time answers, the
  re-weighted value, the list rule, and the first fact of the same questions.
- **(L) first fact, all 54,584 test questions.** `kgx0_tear_window_promote_date` - `kgx0_tear_window_date`, paired
  (McNemar, bootstrap 10,000, seed 0), overall, by type, Multiple / Single. "Kept" when the difference is not below
  -0.01 overall and on each of `first_last`, `after_first`, `before_last` (the rule of 2026-10-31); otherwise "not
  kept", with the types named.
- **(14B) secondary, when run 2 is made.** 14B, 1,200 questions, strict: the difference of (P) with the same three
  phrases, labelled 14B.

What is written whatever the result:
- (P) raises and (L) kept: the promote form removes at least part of the reader loss that ATC and TR show under GC
  without lowering the first fact by more than 0.01; whether it reaches Hard window + GC is stated by (H). The choice of
  the reader setting for the manuscript is the manuscript session's and the user's.
- (P) raises and (L) not kept: a trade-off between the reader and the first fact, reported as such.
- (P) no change confirmed or lowers: the reader loss under GC is not removed by the promote form; reported as such with
  the by-type values.

## Known before the run

Everything of experiments 1 to 4 (`results/prereg_kg_reader.md`, including the values quoted above), the outcome of
`results/prereg_tr_promote.md` (reader and first fact of `tear_window_promote` and `tr_promote` without GC and without
the stated-period window; first fact, test set: `tear_window` 0.5015, `tear_window_promote` 0.5347), and the first-fact
accuracy of `kgx0_tear_window_date` (0.822 on the test set). No list of this registration existed and no value of one
had been computed. The accuracy of a reader on a new list is not computed before that reader's file is complete.

## Part B: prompt exploration on dev questions (exploratory, not a registered test)

Added by the manuscript session on its own judgement. After part A, on dev questions only (`questions_dev*.json`; no
test question is read), a stratified sample of at most 600 questions: does the 7B reader on the final list answer more
when (i) prompt v3 is unchanged, (ii) one line gives the grounded anchor event and its date, (iii) one more line says
that the facts are listed in order of relevance, (iv) for a question with a lookup head only the head facts are shown.
The details are fixed in the log before the reader starts. Reported as exploration on dev; no test run follows in this
experiment.

## Log

- 2026-12-15 19:16: lists built (`scripts/49_promote_gc_lists.py`, log `logs/promote_gc_lists.out`; no accuracy computed). The
  three checks passed: saved `tear_window_date` and `tear_window_promote` reproduced exactly; `tr_rep_date` equals
  `tr_rep` without a stated period and differs on 1,161 of the 12,449 questions with one; saved
  `kgp_tear_window_date` and `kgx0_tear_window_date` reproduced exactly. Counts
  (`results/promote_gc/changed_multitq_orig.csv`): the top-15 list of `kgx0_tear_window_promote_date` differs from
  that of `kgx0_tear_window_date` on 24,039 of the 54,584 test questions (first_last 10,457, after_first 6,218,
  before_last 6,206, equal_multi 1,154, before_after 3, equal 1; first fact differs on 1,028), on 3,352 of the 6,000
  sample (first_last 999, after_first 993, before_last 992, equal_multi 368, the other two types 0; first fact differs on
  166) and on 663 of the 1,200 (199 / 199 / 200 / 65; first fact differs on 41).
- 2026-12-15 19:16, plan of run 1 (`results/promote_gc/copy_plan_multitq_orig.csv`): 2,648 predictions are copies from
  `kgx0_tear_window_date`, 1,638 from the 2026-10-31 reading of `tear_window_promote`, 93 from
  `kgx0_hardwindow_date`; **1,621 questions are read** (after_first 638, before_last 623, equal_multi 347,
  first_last 13). Expected 2.2 to 2.5 hours of awake time at 4.9 to 5.6 s per question. Run 2 (14B) would read 659 of
  the 1,200 (after_first 199, before_last 200, first_last 195, equal_multi 65), about 2.7 to 3.5 hours at 14.5 to 18.9
  s per question.
- 2026-12-15 19:16, stated before the reader starts: 946 of the 1,000 first_last predictions are copies of the 2026-10-31 reading
  of `tear_window_promote` (40 more are copies from `kgx0_hardwindow_date`, 1 from `kgx0_tear_window_date`, 13 are
  read), because no lookup head applies to these questions and they state no period. The reader's first_last accuracy on
  that reading is known (0.714 on these 1,000 questions, against 0.632 for `kgx0_tear_window_date` and 0.688 for
  `kgx0_hardwindow_date`). So the first_last part of (P) and (T) is largely known in advance (about +0.08 on this
  type, about +0.013 on the 6,000 if nothing else changed). What the run adds is the three Multiple types, where 1,608
  questions are read and the direction is not known (2026-10-31, without GC: before_last -0.033, after_first -0.003).
  (P) stays as registered; this note is here so that the verdict is read with it.
- 2026-12-15 19:20, part B fixed before its reader starts (`scripts/52_dev_prompt_explore.py`; prompts prepared without a model,
  `results/promote_gc_reader/dev_prompt/prompts.json`): 360 dev questions, 60 per type, drawn with seed 16 from
  `cache/multitq_orig/questions_devx.json` (MultiTQ dev split; the sample on which the lookup rules were designed).
  List: the final lookup on `tear_window_date` (`kgx_list(ties=False)`, as on the test questions). Reader: 7B, k = 15,
  48 new tokens, greedy. Variants: `v3` (the paper's prompt); `v3a` = v3 plus one line after the question, 'Note: in
  this question "after <phrase>" means after <date>.' for a resolved before / after anchor and 'Note: in this question
  "the same <unit> as <phrase>" means <period>.' for a resolved same-day / month / year anchor (181 questions; the date is
  the grounded anchor date the lookup itself uses, no gold label); `v3o` = v3 plus the instruction line 'The facts are
  ranked by how well they fit the question, best first: when several facts fit, prefer the earlier one.'; `v3ao` = both;
  `head` = v3 with only the lookup head as facts when the question has one (282 questions have a head; 223 prompts
  differ from v3's); `heada` = head plus the anchor line. 1,479 distinct prompts, about 2 hours. Measures: strict and
  list as above, each variant against v3 on the same questions (McNemar, paired bootstrap 10,000, seed 0), by type; the
  first fact of the list on the same questions for reference. Exploration: several variants on one sample, no
  correction for multiple comparisons, no test run.
- 2026-12-15 19:29, run 3 finished (`scripts/50_promote_gc_llmfree.py`, log `logs/promote_gc_llmfree.out`, CSVs
  `results/promote_gc/{llmfree,pairs,coverage}_multitq_orig.csv`), while run 1 was reading; no reader value known.
  **(L)** first fact, 54,584 test questions, `kgx0_tear_window_promote_date` - `kgx0_tear_window_date`: 0.8244 against
  0.8219, +0.0025 [0.0016, 0.0034] (365 gains, 229 losses) -> **"kept"** (first_last +0.0014 [-0.0021, 0.0050],
  after_first +0.0002 [-0.0010, 0.0013], before_last +0.0003 [-0.0008, 0.0014]; none below -0.01). Other groups:
  equal_multi 0.7219 -> 0.7587, +0.0368 [0.0281, 0.0455]; Multiple +0.0077 [0.0059, 0.0096]; Single +0.0004
  [-0.0006, 0.0014]; entity answers +0.0044 [0.0035, 0.0053]; time answers 0.8608 -> 0.8587, -0.0021 [-0.0041, -0.0001];
  before_after and equal unchanged. Without the lookup the promote form changes the first fact more:
  `tear_window_date` 0.6334 -> `tear_window_promote_date` 0.6688 (Multiple 0.2813 -> 0.4003). First stage:
  `kgp_tear_window_date` 0.7940 -> 0.7973. `kgx0_hardwindow_date` 0.7876 on the same questions.
- 2026-12-15 21:41, run 1 finished (`logs/promote_gc_reader.log`): 4,379 predictions copied (2,648 with a top-15 list identical to
  `kgx0_tear_window_date`, 1,638 to `tear_window_promote`, 93 to `kgx0_hardwindow_date`), 1,621 read, 19:16:19 to
  21:41:25 (8,701 s, 5.37 s per question), no sleep during the run. Checks before scoring: 6,000 questions once each, no
  empty output, gold answers equal to the question file; every copy has a read list with an identical top-15 and the
  same prediction (0 differences); 23 of the 1,621 newly read outputs end before the bracket closes (48 new tokens).
  Scoring started after these checks (`scripts/51_promote_gc_reader_report.py`).
- 2026-12-15 21:51, scoring of run 1 (`logs/promote_gc_reader_report.out`, 21:42 to 21:50): every row of
  `results/kg_reader/{summary,paired,between_readers,vs_first_fact,vs_timer4}.csv` (686 / 1,848 / 196 / 924 / 1,316)
  is reproduced with largest difference 0.0; 112 / 588 / 0 / 56 / 224 rows are new. (P) is positive, so run 2 (14B) was
  started at 21:50:43 (537 copies from `kgx0_tear_window_date`, 4 from `hardwindow_date`, 659 to read).

## Outcome of run 1 and run 3 (written 2026-12-15 21:51; nothing above was changed)

7B, 6,000 questions. strict = reader+date, list = TimeR4's rule; brackets are 95% intervals.

| list | strict, sample | strict, re-weighted | list, sample | list, re-weighted | first fact, sample / re-weighted |
|---|---|---|---|---|---|
| `kgx0_tear_window_date` (TEAR+GC) | 0.4950 | 0.6152 | 0.5445 | 0.6650 | 0.7898 / 0.8223 |
| `kgx0_hardwindow_date` (Hard window + GC) | 0.5098 | 0.6273 | 0.5577 | 0.6754 | 0.7632 / 0.7891 |
| `kgx0_tear_window_promote_date` | 0.5055 [0.4927, 0.5180] | 0.6287 [0.6175, 0.6398] | 0.5547 [0.5420, 0.5672] | 0.6772 [0.6667, 0.6872] | 0.7973 / 0.8255 |

- **(P)** `kgx0_tear_window_promote_date` - `kgx0_tear_window_date`, strict, sample: +0.0105 [0.0015, 0.0197] (McNemar
  p = 0.027; 424 gains, 361 losses; re-weighted +0.0135 [0.0060, 0.0211]) -> **"the promote form raises the 7B reader's
  accuracy on the final list"**. List rule +0.0102 [0.0008, 0.0197] (re-weighted +0.0122 [0.0042, 0.0198]).
- **(H)** `kgx0_tear_window_promote_date` - `kgx0_hardwindow_date`, strict, sample: -0.0043 [-0.0135, 0.0045] (p = 0.36;
  367 gains, 393 losses; re-weighted +0.0014 [-0.0062, 0.0089]) -> **"not distinguishable from Hard window + GC at this
  sample size"**. List rule -0.0030 [-0.0123, 0.0062] (re-weighted +0.0018 [-0.0058, 0.0092]). No equivalence is claimed.
- **(T)** against `kgx0_tear_window_date`, strict: first_last 0.632 -> 0.715, +0.083 [0.053, 0.113] (161 gains, 78
  losses; 946 of the 1,000 predictions are copies of the 2026-10-31 reading, see the log); after_first 0.306 -> 0.298,
  -0.008 [-0.038, 0.023]; before_last 0.211 -> 0.197, -0.014 [-0.043, 0.016]; equal_multi 0.233 -> 0.235, +0.002
  [-0.016, 0.019]; before_after and equal unchanged (identical lists). Multiple -0.0067 [-0.0220, 0.0087] (re-weighted
  -0.0083 [-0.0257, 0.0094]); Single +0.0277 [0.0177, 0.0380] (re-weighted +0.0224 [0.0143, 0.0305]); time answers
  0.6981 -> 0.7625, +0.0644 [0.0421, 0.0866]; entity answers -0.0045 [-0.0143, 0.0053]. List rule by type: before_last
  0.271 -> 0.234, -0.037 [-0.067, -0.006]; after_first +0.002 [-0.030, 0.034]; equal_multi +0.017 [-0.002, 0.036];
  first_last +0.079 [0.049, 0.109].
  Against `kgx0_hardwindow_date`, strict: first_last 0.688 -> 0.715, +0.027 [0.008, 0.046]; before_last 0.231 -> 0.197,
  -0.034 [-0.061, -0.007]; after_first 0.320 -> 0.298, -0.022 [-0.052, 0.008]; equal_multi 0.246 -> 0.235, -0.011
  [-0.035, 0.013]; before_after +0.010 [-0.009, 0.029]; equal +0.004 [-0.003, 0.011]; Multiple -0.0223 [-0.0377,
  -0.0067] (re-weighted -0.0245 [-0.0414, -0.0080]); Single +0.0137 [0.0043, 0.0230] (re-weighted +0.0119 [0.0039,
  0.0200]); time answers +0.0169 [0.0031, 0.0314]; entity answers -0.0102 [-0.0211, 0.0009].
  First fact of the same 6,000 questions: 0.7898 -> 0.7973, +0.0075 [0.0042, 0.0108] (re-weighted 0.8223 -> 0.8255,
  +0.0032 [0.0007, 0.0056]); against `kgx0_hardwindow_date` +0.0342 [0.0292, 0.0392].
- **(L)** first fact, 54,584 test questions: +0.0025 [0.0016, 0.0034] -> **"kept"** (log above).
- Descriptive: reader against the first fact of the same list, re-weighted, 0.6287 against 0.8255, -0.1967 [-0.2095,
  -0.1840] (Multiple 0.2450 against 0.7456). Against TimeR4's released predictions, re-weighted: strict -0.0226 [-0.0377,
  -0.0077], list -0.0541 [-0.0673, -0.0408].
- What is written, by the registered rule: (P) raises and (L) kept, so the promote form removes part of the reader loss
  that ATC and TR show under GC without lowering the first fact by more than 0.01; by (H) it is not distinguishable
  from Hard window + GC. The gain is the first_last gain that was largely known before the run; on the three Multiple
  types, which the run added, no gain is seen (the intervals contain 0, the point estimates of after_first and
  before_last are negative, and before_last is lower under the list rule and against Hard window + GC).
- Deviations of runs 1 and 3: none.

## Log (continued)

- 2026-12-16 00:40, run 2 finished (`logs/promote_gc_reader.log`): 14B, 1,200 questions, 541 predictions copied (537 with a
  top-15 list identical to `kgx0_tear_window_date`, 4 to `hardwindow_date`), 659 read, 2026-12-15 21:50:44 to
  2026-12-16 00:39:56 (10,144 s, 15.39 s per question), no sleep. Checks before scoring: 1,200 questions once each, no
  empty output, gold answers equal to the question file, every copy equal to the prediction of a read list with an
  identical top-15 (0 differences); 1 output without a bracketed list (a copy; none among the 659 read). Scoring
  restarted with the 14B file (`logs/promote_gc_reader_report_14b.out`). The dev exploration of part B started at
  00:40 (`logs/dev_prompt_read.log`), after both test runs had ended.
- 2026-12-16 00:52, scoring with the 14B file (`logs/promote_gc_reader_report_14b.out`, 00:40 to 00:50): every row of
  `results/kg_reader/*.csv` reproduced again (largest difference 0.0) and every row written at 21:50 (798 summary, 2,436
  paired) unchanged; 14 / 280 / 28 / 28 / 28 rows added for the 14B reader.

## Outcome of run 2 (written 2026-12-16 00:52; 14B, 1,200 questions; nothing above was changed)

The 7B values of run 1 were known when these were computed.

| list | 14B strict, sample | 14B strict, re-weighted | 14B list, sample | 14B list, re-weighted | first fact, sample / re-weighted |
|---|---|---|---|---|---|
| `kgx0_tear_window_date` | 0.5858 | 0.6729 | 0.6133 | 0.7101 | 0.7825 / 0.8218 |
| `kgx0_tear_window_promote_date` | 0.5900 [0.5625, 0.6175] | 0.6830 [0.6590, 0.7068] | 0.6158 [0.5883, 0.6433] | 0.7195 [0.6989, 0.7397] | 0.7917 / 0.8240 |

- **(14B)** `kgx0_tear_window_promote_date` - `kgx0_tear_window_date`, 14B, strict, sample: +0.0042 [-0.0150, 0.0233]
  (McNemar p = 0.74; 76 gains, 71 losses; re-weighted +0.0102 [-0.0051, 0.0252]) -> **"no change confirmed"**. List
  rule +0.0025 [-0.0167, 0.0225] (re-weighted +0.0094 [-0.0061, 0.0245]). (P) is unchanged by this run.
- By type, strict: first_last 0.695 -> 0.800, +0.105 [0.050, 0.160] (28 gains, 7 losses; all 195 changed first_last
  questions were read anew by this reader); before_last 0.310 -> 0.240, -0.070 [-0.145, 0.005] (22 gains, 36 losses);
  after_first 0.290 -> 0.265, -0.025 [-0.085, 0.035]; equal_multi 0.545 -> 0.560, +0.015 [-0.025, 0.055]; before_after
  and equal unchanged. Single +0.0350 [0.0167, 0.0550] (re-weighted +0.0283 [0.0135, 0.0445]); Multiple -0.0267
  [-0.0617, 0.0083] (re-weighted -0.0347 [-0.0726, 0.0042]); time answers +0.0809 [0.0404, 0.1213]; entity answers
  -0.0183 [-0.0409, 0.0043]. List rule: before_last 0.320 -> 0.240, -0.080 [-0.155, -0.005]; Multiple re-weighted
  -0.0407 [-0.0786, -0.0018]; Single re-weighted +0.0297 [0.0148, 0.0445].
- The 7B reader on the same 1,200 questions: 0.4783 -> 0.4967, +0.0183 [-0.0017, 0.0375] (re-weighted +0.0177 [0.0018,
  0.0339]). Difference of the two readers' gains (14B - 7B): -0.0142 [-0.0383, 0.0100]; on Multiple -0.0367 [-0.0783,
  0.0050].
- Descriptive, re-weighted: 14B against the first fact of the same list 0.6830 against 0.8240, -0.1410 [-0.1689,
  -0.1129]; against TimeR4's released predictions strict +0.0248 [-0.0090, 0.0582] (sample +0.0375 [0.0050, 0.0700]),
  list -0.0202 [-0.0472, 0.0067]. No Hard window + GC list was read by the 14B reader, so (H) has no 14B counterpart.
- Reading: both readers gain on first_last (7B +0.083, 14B +0.105) and neither gains on the Multiple types; for the 14B
  reader the Multiple types go down by about as much as first_last goes up at this sample's type mix, so the sample
  difference is +0.004 and no change is confirmed.
- Deviations of run 2: none.

## Outcome of part B (written 2026-12-16 07:45 by the manuscript session `tear-final-review`)

The experiment session stopped at its usage limit after the dev reading had finished (02:35, 1,479 prompts, log
`logs/dev_prompt_read.log`) and before scoring. The manuscript session ran the fixed scoring step unchanged
(`.venv/bin/python -I scripts/52_dev_prompt_explore.py score`, 07:40; outputs `results/promote_gc_reader/dev_prompt/
{per_question,summary,paired}.csv`). 360 dev questions (60 per type), 7B reader, strict; first fact of the same lists
0.819 (Multiple 0.811, Single 0.828).

| variant | all | Multiple | Single | difference to v3, all [95% interval]; gains / losses |
|---|---|---|---|---|
| v3 | 0.547 | 0.344 | 0.750 | |
| v3a (anchor line) | 0.600 | 0.456 | 0.744 | +0.053 [0.022, 0.083]; 26 / 7 |
| v3o (order line) | 0.497 | 0.289 | 0.706 | -0.050 [-0.081, -0.022]; 5 / 23 |
| v3ao | 0.556 | 0.411 | 0.700 | +0.008 [-0.028, 0.044]; 25 / 22 |
| head (lookup head only) | 0.681 | 0.600 | 0.761 | +0.133 [0.089, 0.181]; 63 / 15 |
| heada (head + anchor line) | 0.744 | 0.717 | 0.772 | +0.197 [0.147, 0.247]; 83 / 12 |

By type, heada - v3: after_first +0.267, before_last +0.417, equal_multi +0.433, before_after +0.067, equal 0.000,
first_last 0.000. Exploration: six variants on one dev sample, no correction for multiple comparisons, no test run in
this experiment. heada is tested on the test samples in experiment 6 (`results/prereg_head_prompt_reader.md`,
registered 2026-12-16 07:33 before any test prompt of it was built).

