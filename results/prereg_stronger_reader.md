# Pre-registration: does the reader gain of TEAR remain with a stronger reader? (Qwen2.5-14B-Instruct, 4-bit)

Registered 2026-12-06, before any output of this reader on the questions of this experiment existed. The result is
reported whatever it shows (report `reports/TEAR_강한시스템_결합실험_2026-12.md`, separate section; history file; CSVs
under `results/stronger_reader/`). Later changes are listed at the end as deviations with their reason. The manuscript
and the supplementary material are not edited by this experiment.

## Question

Every reader number of the manuscript comes from a 7B reader (Qwen2.5-7B-Instruct, 4-bit) and, in one supplementary
table, from a second 8B reader of another family that is weaker than the 7B reader on these lists. The limitations
section says only that a stronger reader may need the reranking less. When a stronger reader reads the same candidate
lists, does the gain of TEAR+window over no reranking remain, and how much of it does the hard window alone give?

## Reader and why this one

`mlx-community/Qwen2.5-14B-Instruct-4bit` (snapshot dad5101, 7.7 GB, already on this machine since 2026-10-31; no new
download). It is the largest instruction-tuned model of the main reader's family that fits a 16 GB Apple M2 (the 32B
model needs about 18 GB in 4 bits), so the prompt frozen for the 7B reader applies to it without re-tuning, and the
comparison changes the reader's size and nothing else. No paid API is used.

History: the pre-registration of 2026-10-31 (`results/prereg_second_reader.md`) named this model, but a 30-question
speed check took 42.46 s per question against a limit of 25 s, and the registered fallback (Llama-3.1-8B) was read
instead. The 30 outputs of that speed check (`results/qwen14b_ground/*__bench.jsonl`, setting `none`) exist; they were
not scored then and are not read or scored for this experiment.

## Setting (the manuscript's reader experiment with the reader replaced)

- `scripts/07_read_with_llm.py --dataset multitq_orig --tag rule_v2_ground_exact_anydate --questions questions.json
  --prompt v3 --k 15 --batch 1`, greedy decoding, at most 48 new tokens: the code, prompt, k, lists and decoding of the
  manuscript's reader experiment. The prompt is not edited for the 14B reader.
- Settings, read in this order: `none`, `tear_window` (the primary pair), then `hardwindow`. Predictions
  `results/stronger_reader/pred/`. Where the top-15 list of a question is identical in two settings, the prediction is
  copied instead of read again (`scripts/14_reuse_across_settings.py`; greedy decoding makes this lossless).
- The 7B reader's predictions on the same questions and lists already exist (`results/qwen_ground/`, 6,000 questions per
  setting) and are used for the side-by-side comparison; nothing is read again with the 7B reader.

## Questions

- A type-balanced subset of the manuscript's reader sample `cache/multitq_orig/sample_6000.json`: within each of the
  six types the 1,000 quids are shuffled with `numpy.random.default_rng(20261206)` (types in the order after_first,
  before_after, before_last, equal, equal_multi, first_last; one generator, as in `scripts/36_temp_r1_agent.py
  ordered_questions`), and the first n per type are used. With n = 100 these are the 600 questions of the Temp-R1
  plug-in experiment. The subset is written to `cache/multitq_orig/sample_stronger_reader.json`.
- n is fixed by a timing rule before any of these questions is read. A speed check reads 30 questions (5 per type:
  positions 201-205 of each type's shuffled order, never part of the subset) with setting `none`; t = seconds per
  question reported by the reader for those 30 (model loading excluded), with no other job on the machine. The budget
  is one day for the three settings without counting copied predictions (18 n t <= 86,400 s):
  n = 200 if t <= 24 s, n = 100 if t <= 48 s, n = 50 if t <= 96 s. If 96 s < t <= 144 s, n = 50 with the primary pair
  only (`hardwindow` not read). If t > 144 s (50 per type for two settings would exceed a day) nothing is read; the
  measurement and a table of alternatives are reported instead.
- Format check on the same 30 outputs (not scored for accuracy): if fewer than 29 contain a bracketed answer list
  within the 48 tokens, the budget is raised to 256 new tokens for every setting, the speed check is repeated with that
  budget, and t is taken from the repetition. The 7B reader starts its output with the list in every case; the 8B Llama
  reader of the earlier experiment did not, which is why this check is registered here.
- If the run cannot finish, the analysis uses the questions read in both settings of the primary pair (and, for
  `hardwindow`, the questions read in all three); the decision to stop is not based on accuracy.

## Measures

- Primary: reader+date, the manuscript's main reader measure: exact-match Hit@1 of the first answer of the list, time
  answers cut to the granularity the question asks (`scripts/18_final_reader_report.py cut_date`).
- Secondary: exact match without the date cut; the LLM-free answer of the first fact of each list on the same questions;
  values per question type, for entity and time answers, and re-weighted to the test set's type distribution; the share
  of outputs that contain a bracketed list.
- Paired comparisons for each reader on the same questions: `tear_window` - `none`, `hardwindow` - `none`,
  `tear_window` - `hardwindow`; McNemar test with continuity correction and paired bootstrap 95% interval (10,000 draws,
  seed 0), as in `scripts/29_second_reader_report.py`.
- Between readers on the same questions: 14B - 7B in each setting (is the 14B reader stronger on these lists?), and the
  difference of gains, (`tear_window` - `none`) of the 14B reader minus that of the 7B reader, with a paired bootstrap
  95% interval over questions (10,000 draws, seed 0).

## Decision rule (primary measure, all questions of the subset)

- Gain with the stronger reader: interval of `tear_window` - `none` for the 14B reader entirely above 0: "the gain
  remains with the stronger reader". Interval contains 0: "no gain detected at this sample size" (the interval and the
  7B reader's gain on the same questions are reported). Interval entirely below 0: "TEAR+window lowers the stronger
  reader's accuracy".
- Does the stronger reader need the reranking less: interval of the difference of gains entirely below 0: "the gain is
  smaller with the stronger reader"; contains 0: "no change of the gain detected"; entirely above 0: "the gain is
  larger".
- Precondition stated with the result: if the 14B reader is not more accurate than the 7B reader with `none` on these
  questions (interval of 14B - 7B not above 0), the report says that the experiment did not test a stronger reader in
  effect, and the conclusion is limited to "a second, larger reader of the same family".
- The hard-window comparisons and the per-type values are descriptive.

## Log of fixed values and deviations

- 2026-12-10 16:54 .. 16:59, speed check with 48 tokens (`logs/run_stronger_reader.sh bench`, experiment 1 finished at
  16:33, no other job; `results/stronger_reader/bench_t48/`, `logs/stronger_reader.log`): 30 questions in 318 s,
  10.59 s per question. Format check: **26 of 30** outputs hold a bracketed list within the 48 tokens (those 26 start
  with it and go on with an explanation; the other four open with prose, "Based on the provided historical facts, ...").
  26 < 29, so by the registered rule **the budget is 256 new tokens for every setting** and the speed check is repeated
  with that budget; t is taken from the repetition. The driver's own format line failed with a Python syntax error (a
  backslash inside an f-string); the count was computed by hand with the same expression and the driver was corrected
  before the repetition. The outputs were looked at for their form only; no accuracy was computed.
- 2026-12-10 17:01 .. 17:09, speed check repeated with 256 tokens (`logs/run_stronger_reader.sh bench 256`, no other
  job; `results/stronger_reader/bench_t256/`): 30 questions in 460 s, **t = 15.32 s per question**; 30 of 30 outputs
  hold a bracketed list (26 start with it). By the timing rule (t <= 24 s) **n = 200 per type, 1,200 questions**, all
  three settings (`none`, `tear_window`, `hardwindow`), **256 new tokens** in every setting. The first 100 per type are
  the 600 questions of the Temp-R1 experiment. Expected reading time 18 n t = 55,152 s (15.3 h) before copies.
  No accuracy was computed on the speed-check outputs. Known difference from the manuscript's reader runs: the 7B
  predictions used for the side-by-side comparison were written with 48 tokens (the 7B reader always starts with the
  list, and only the first bracketed list of an output is scored).
- 2026-12-10 17:10: main run started (`caffeinate -is bash logs/run_stronger_reader.sh main 200 256`, log
  `logs/stronger_reader.log`). It resumes from the prediction files if interrupted.
- 2026-12-10 17:09 .. 2026-12-14 01:02, main run. `none` finished at 22:29 on 12-10 (1,200 questions, 15.98 s per
  question, machine awake throughout). The lid was then closed five times (`pmset -g log`: 'Clamshell Sleep' at 12-10
  23:34, 12-12 11:36, 12-12 14:40, 12-12 17:06, 12-12 22:36); the machine was asleep for about 66 h and awake for about
  14 h of the run. The process continued after each wake; no restart, no missing question; 1,200 predictions in each
  setting (copied: 103 in `tear_window`, 553 in `hardwindow`; newly read 2,944). The seconds per question printed for
  `tear_window` and `hardwindow` (139.77, 177.82) include the time asleep and are not used. No accuracy was computed
  before the run ended.
- 2026-12-14, changes to `scripts/40_stronger_reader_report.py` after the first scoring: (a) in `summary.csv` the
  column of the measure `reader` overwrote the column holding the reader's name; the measure's column is now
  `reader_exact` (no value changed). (b) Added after the result was seen, descriptive: the difference of gains
  re-weighted to the test set's type distribution (stratified bootstrap, rows `group_type = reweighted` of
  `between_readers.csv`). The registered decision rules use the rows `group_type = all`.
- 2026-12-14, analyses that are not registered (post hoc, reported as such): `scripts/43_stronger_reader_token_budget.py`
  (14B outputs cut to their first 48 tokens and scored again, `results/stronger_reader/cut48/`) and
  `scripts/44_stronger_reader_posthoc.py` (reader against the answer of the first fact; questions lost with
  `tear_window`).

## Outcome (2026-12-14; `results/stronger_reader/{summary,paired,between_readers}.csv`, primary measure reader+date, n = 1,200)

- Precondition: with `none` the 14B reader answers 0.3683 against 0.3083 for the 7B reader, difference +0.0600, 95%
  interval [0.0400, 0.0800] (McNemar p = 5.3e-09, 110 / 38). The interval is above 0: the experiment tested a stronger
  reader.
- Decision 1: `tear_window` - `none` for the 14B reader is +0.1133, interval [0.0875, 0.1392], McNemar p = 7.4e-17,
  199 gained / 63 lost (0.3683 -> 0.4817). **"The gain remains with the stronger reader."** 7B reader on the same
  questions: +0.0658 [0.0425, 0.0900], 145 / 66 (0.3083 -> 0.3742).
- Decision 2: difference of gains (14B - 7B) is +0.0475, interval [0.0208, 0.0742]. **"The gain is larger"** (on the
  type-balanced subset, which is what the rule was registered for). Re-weighted to the test distribution the gains are
  +0.0753 [0.0528, 0.0982] and +0.0606 [0.0361, 0.0846] and their difference is +0.0147 [-0.0112, 0.0405], which
  contains 0 (row added after the result was seen; descriptive).
- Descriptive: `hardwindow` - `none` +0.0708 [0.0533, 0.0883] (14B), +0.0392 [0.0242, 0.0550] (7B); `tear_window` -
  `hardwindow` +0.0425 [0.0208, 0.0650], p = 0.0004 (14B), +0.0267 [0.0042, 0.0492], p = 0.024 (7B); difference of
  these gains between the readers +0.0158 [-0.0100, 0.0417].
- Descriptive, per type (14B, `none` -> `tear_window`): after_first 0.050 -> 0.260, before_last 0.120 -> 0.280,
  equal_multi 0.135 -> 0.370 (0.350 with the hard window alone), before_after 0.575 -> 0.720, equal 0.550 -> 0.575,
  **first_last 0.780 -> 0.685 (-0.095 [-0.155, -0.035], McNemar p = 0.0039, 10 gained / 29 lost)**; time answers
  0.8125 -> 0.7426 (-0.0699 [-0.1140, -0.0257]); Single types +0.0250 [-0.0067, 0.0567]; Multiple types +0.2017
  [0.1650, 0.2417].
- Share of outputs with a bracketed list (14B, 256 tokens): 1,200 / 1,198 / 1,198 of 1,200 in `none` / `tear_window` /
  `hardwindow`.
- Post hoc (not registered): with the 14B outputs cut to 48 tokens the gain is +0.1083 [0.0833, 0.1342] and the
  difference of gains +0.0425 [0.0158, 0.0700]; the decisions are the same. With `tear_window` the 14B reader answers
  more questions than the first fact of the list (0.4817 against 0.4467, +0.0350 [0.0050, 0.0650]); the 7B reader
  answers fewer (0.3742 against 0.4467).
