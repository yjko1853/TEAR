# Pre-registration: TEAR inserted into the retrieval step of a published strong system (Temp-R1)

Registered 2026-12-06, before the released checkpoint had finished downloading and before any output of the system
existed on this machine. The result is reported whatever it shows (report `reports/TEAR_강한시스템_결합실험_2026-12.md`,
history file, CSVs under `results/plugin_strong_system/`). Later changes are listed at the end as deviations with their
reason. The manuscript and the supplementary material are not edited by this experiment; what the result means for
their claims is decided afterwards by the authors.

## Question

The manuscript evaluates TEAR as a component on a fixed off-the-shelf retriever and a 7B reader, and states that it has
not been combined with any published system. Does the accuracy of a published strong TKGQA system on MultiTQ change when
TEAR reorders the facts that the system's own search calls return, with everything else in the system unchanged?

## System and why this one

Feasibility survey (history file, entry of 2026-12-06): of the systems above 76 on MultiTQ, only Temp-R1 (ACL 2026;
reported Hits@1 0.780) has both its code (`github.com/zjukg/Temp-R1`, commit 44ab58f) and its trained weights
(`huggingface.co/kakakanina/Temp-R1-MultiTQ-Llama3.1-8B-instruct`, account of the first author) publicly available and
a backbone (Llama-3.1-8B) that runs on the 16 GB Apple M2 used for this work. TKG-Thinker (0.855) has code but no
released weights; SCoP (0.825) needs several calls of a 14B model per question (42 s per short call on this machine);
AT2QA, RTQA, MemoTime, SAR, PoK and TempAgent need paid APIs; ORACLE-T needs a 72B model.

Temp-R1 is an agent: the model writes `<plan>`, `<think>`, `<search>query</search>`, `<filter>`, `<rank>` and
`<answer>`; each `<search>` returns the top 30 facts of an e5-base-v2 dense index as an `<information>` block.

## Reproduction of the system (identical for every arm)

The released code targets vLLM, CUDA and faiss-gpu and cannot run on this machine, so its inference loop is ported; the
cloned repository is read, never executed. Fixed before any run:

- Weights: the released checkpoint converted with `mlx_lm.convert -q` (4 bits, group size 64, the mlx-lm default).
  The original runs in 16/32-bit floating point; 4-bit quantisation is a known difference.
- Prompt: the template of `scripts/data_process/multitq_search.py` (`make_prefix`, one user message), the checkpoint's
  own chat template with the generation prompt; question text with a trailing `?` added when missing (as in that script).
- Loop (`search_r1/llm_agent/generation.py`, `scripts/multitq/evaluate.sh`): greedy decoding; at most 3 turns with
  search plus one final generation without search; a turn ends at the first `</search>` or `</answer>` (the original
  generates on and cuts at the same place); the action is the first complete `<search>` or `<answer>` block; an
  invalid turn receives the original "My previous action is invalid ..." message; observations are
  `\n\n<information>` + `Doc i(Title: <fact>) \n` lines + `</information>\n\n`, truncated to 2,400 tokens; the rolling
  context keeps its last 6,200 tokens; segments are tokenised separately and concatenated, as in the original.
- Retrieval (`retrieval_launch.sh`, `search_r1/search/`): corpus `corpus/full_kg.jsonl` (461,329 facts, `S R O on DATE`),
  `intfloat/e5-base-v2`, prefixes `passage: ` / `query: `, mean pooling, L2 normalisation, max length 256, exact inner
  product, top 30. Differences: embeddings are computed in float32 on this machine (original: fp16 on GPU) and the exact
  search is a numpy matrix product instead of a FAISS flat index (same ranking up to rounding).
- One cap added for run time: at most 1,024 new tokens per turn (original setting 5,000). The number of turns that
  reach the cap is reported; the cap is the same in every arm.
- The final answer is the content of the last `<answer>...</answer>` (as in `qa_em_format.extract_solution`).

## Arms (the only thing that differs is the order/selection of facts returned by a search call)

- `none` (baseline): the retriever's top 30 for the agent's query.
- `tear_window` (primary): the retriever's top 1,000 for the agent's query is the candidate pool, as in the manuscript;
  TEAR scores are applied and the top 30 of the new order are returned. TEAR is used unchanged: `tear.rerank.features.
  build_features` and `tear.rerank.core.rerank("tear_window")` with the manuscript's main setting (`atc_match=exact`,
  `date_granularity=any`, `date_parser=v2`, `equal_window=True`, lambda1 = lambda2 = 0.8), labels from
  `cache/multitq_orig/slots_rule_v2.json` and anchors from `cache/multitq_orig/anchors.json`. Labels, cues, dates and
  anchors come from the original question (TEAR never sees the agent's query text); the same labels are applied to
  every search call of that question. No rule or parameter is changed or tuned for this experiment.
- `tear_window_top30` (secondary, run after the primary pair if the machine is still available): the same TEAR scores
  applied to the baseline's top 30 only, so the agent sees the same 30 facts in a different order. This is the
  narrowest reading of "only the order changes"; it is reported as secondary whatever it shows, or as "not run".

The primary arm follows the manuscript's definition of TEAR (pool of 1,000, top-k handed to the reader, here k = 30 as
the system itself uses). e5 similarities lie in a narrower and higher range than those of the manuscript's retriever, so
a factor of 0.8 moves a penalised fact further down; this is a property of using TEAR unchanged and is not corrected.

## Questions

- From the manuscript's reader sample `cache/multitq_orig/sample_6000.json` (1,000 per question type, seed 13): within
  each type the 1,000 quids are shuffled with `numpy.random.default_rng(20261206)`, and the first n per type are used;
  the run order interleaves the types (round i = the i-th question of every type), each question being run in all
  primary arms before the next one, so any prefix of the run is a balanced paired sample.
- n per type is fixed by a timing rule before any test question is run. t = mean wall time per question of the baseline
  arm on a benchmark of 24 questions from the MultiTQ **dev** split (4 per type, same seed; dev questions are not in the
  test set). n = 200 if t <= 30 s, 100 if t <= 60 s, 50 if t <= 120 s, otherwise 30. The chosen n is appended below.
- The dev benchmark also gives a first fidelity check of the port (accuracy on 24 dev questions, format validity). A
  smoke test of the TEAR arms (rules fire, lists differ, no crash) uses up to 6 test questions outside the 6,000 sample;
  those are not analysed.
- If the run cannot finish (power, time), the analysis uses every question completed in both primary arms; the decision
  to stop is not based on the arms' accuracy, which is not computed before the run ends or is abandoned.

## Measures

- Primary: exact-match Hit@1 of the final answer, the manuscript's rule (`tear.text.exact_match`: normalised equality
  with any gold answer), with `_` in the prediction read as a space (the corpus writes entities with underscores).
- Secondary: the system's own rule (a normalised gold answer is a substring of the answer, `qa_em_format.em_check`),
  for comparison with the published 0.780; exact match with time answers cut to the granularity the question asks
  (the manuscript's reader+date); values re-weighted to the test set's type distribution; per question type, Single /
  Multiple, entity / time.
- Paired comparison `tear_window` - `none` (and `tear_window_top30` - `none` if run): McNemar test and paired bootstrap
  95% interval (10,000 draws, seed 0), `tear.evaluation.significance`, overall and per type.
- Process diagnostics (not outcomes): searches per question; share of search calls whose top 30 changed; share of
  questions whose shown facts contain a gold answer string; format validity; turns that hit the token cap; time.

## Decision rule (primary measure, all sampled questions)

Interval of `tear_window` - `none` entirely above 0: "TEAR raises the system's accuracy". Interval contains 0: "no
difference detected at this sample size" (the interval is reported as the size of effect that can be excluded).
Interval entirely below 0: "TEAR lowers the system's accuracy". Per-type results are descriptive.

## Fidelity of the baseline

The reproduced baseline is compared with the published 0.780 (overall and, where published, Single / Multiple). A gap
is reported with its candidate causes (4-bit quantisation, the port, the balanced sample versus the full test set, the
scoring rule) and is not tuned away. If the baseline is far below the published value, the report says that the
experiment measures TEAR on a weakened copy of the system and the conclusion is limited accordingly.

## Fallback registered in advance

If the checkpoint cannot be converted or run on this machine, no paid API is used. The fallback is the manuscript's 7B
reader on TimeR4's released top-15 lists before and after TEAR (lists of 15 only, so the reader sees the same facts in
a different order); the report would state that limit.

## Log of fixed values and deviations

- 2026-12-06, before the checkpoint was converted and before any output of the system existed: one descriptive
  measure added, `sys_us` = the system's own rule with `_` in the answer read as a space. Reason: the system's rule
  drops `_` without a space, so an answer copied from the corpus (`Jack_Straw`) cannot match the gold `Jack Straw`;
  whether the released model writes underscores is not known yet. The primary measure and the decision rule are
  unchanged.
- 2026-12-06: the checkpoint is converted by `scripts/38_temp_r1_convert_mlx.py`, which calls the functions of
  `mlx_lm.convert -q` (4 bits, group size 64, affine) and only evaluates the weights block by block before saving, to
  stay within 16 GB of memory. The saved weights are those the stock tool would write.
- 2026-12-06 15:10, dev benchmark (`logs/run_plugin_temp_r1.sh dev`, 14:46 .. 15:08, the machine otherwise idle,
  predictions and scores in `results/plugin_strong_system/dev_bench/`): 24 dev questions, baseline arm, 1,348 s of
  trajectories, **t = 56.09 s per question** (median 43.8, maximum 287.7: one question repeated a `<filter>` list
  until the 1,024-token cap). By the timing rule (t <= 60 s) **n = 100 per type, 600 questions**. Fidelity check on
  the same 24 questions: 18 correct (0.750) by the primary measure and by the system's own rule alike (the model
  writes entity names with spaces), format valid in 23 of 24, 1.5 search calls per question, no truncated context.
  No test question had been run when n was fixed.
- Order of the runs: the primary pair (`none`, `tear_window`) on the 600 questions first; then the secondary arm
  `tear_window_top30` on the same questions. `caffeinate -is` keeps the machine awake; the run resumes from the files
  if it is interrupted.
- 2026-12-06 15:39, smoke test (`logs/run_plugin_temp_r1.sh smoke`, 15:09 .. 15:23; 6 test questions outside the
  6,000 sample, three arms; `results/plugin_strong_system/smoke/`): process check only, no accuracy computed. The lists
  returned to the agent differ from the baseline's in 11 of 11 search calls (`tear_window`, different set of facts) and
  9 of 9 (`tear_window_top30`, same set, new order); the first turn of every question is shared between arms through
  the generation cache; no crash. Main run started 15:39 (`logs/plugin_temp_r1_main.log`).
- 2026-12-10, end of the runs (`logs/plugin_temp_r1_main.log`): primary pair 2026-12-06 15:39 .. 12-10 09:52 (1,200
  trajectories), secondary arm 12-10 09:52 .. 16:33 (600 trajectories). The machine slept five times when its lid was
  closed (`pmset -g log`); the process continued after each wake, nothing was restarted and no question is missing.
  The `secs` field of the prediction files therefore contains sleep time and is not used. No accuracy was computed
  before the runs had ended.

## Outcome (2026-12-10; `scripts/37_temp_r1_report.py`, `results/plugin_strong_system/{summary,paired,diagnostics}.csv`)

- Primary measure, all 600 questions: `none` 0.7317, `tear_window` 0.5717, difference -0.1600, paired bootstrap 95%
  interval [-0.1984, -0.1217], McNemar p = 2.8e-14 (30 questions gained, 126 lost). **Decision by the registered rule:
  "TEAR lowers the system's accuracy".** Re-weighted to the test set's type distribution: 0.7951 against 0.6946,
  -0.1005 [-0.1309, -0.0710].
- Secondary arm `tear_window_top30` (same 30 facts, new order): 0.7150, difference -0.0167 [-0.0400, 0.0050], McNemar
  p = 0.194 (19 gained, 29 lost): no difference detected at this sample size.
- Fidelity of the baseline: 0.7317 on the type-balanced sample and 0.7951 after re-weighting to the test distribution,
  against the published 0.780; the system's own rule gives the same values as the primary measure for the baseline.
  The experiment therefore measures TEAR on a copy of the system at the published level.
- Per type (descriptive): after_first 0.46 -> 0.09, before_last 0.59 -> 0.16, equal_multi 0.67 -> 0.51, before_after
  0.82 -> 0.76, equal 0.91 -> 0.92, first_last 0.94 -> 0.99; Multiple 0.573 -> 0.253, Single 0.890 -> 0.890.
- Not registered, done after the results were seen (exploratory): `scripts/41_temp_r1_posthoc_anchor.py`
  (`posthoc_anchor*.csv`, `posthoc_by_constraint.csv`) and `scripts/42_temp_r1_posthoc_pool.py` (`posthoc_pool_*.csv`).
  They describe where the loss comes from (the reference event of a before/after question is shown to the agent in 0
  of 241 questions with `tear_window` against 86% without it) and change nothing in the registered analysis.
