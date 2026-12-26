# Pre-registration: experiment 6, the reader shown the lookup head with the anchor date (prompt `heada`)

Registered 2026-12-16 07:33 by the manuscript session (`tear-final-review`), before any test prompt of this experiment
was built or read and before any test value of it was computed. The experiment session (`tear-plugin-exp`) stopped at
its usage limit after experiment 5; this session runs experiment 6 itself. The result is reported whatever it shows.
Later changes are listed as deviations with their reason. Approval: the user approved checking whether the reader can be
raised locally ("네, 확인해줘", 2026-12-15) and asks for the best attainable accuracy; no paid API is used.

## Why

On the test sample the 7B reader answers 0.495 of the `kgx0_tear_window_date` (TEAR+GC) lists, against 0.790 for the
top-ranked fact of the same lists; the gap lies in the Multiple questions (0.250 against 0.732). Part B of experiment 5
(`results/prereg_promote_gc_reader.md`, exploration on 360 dev questions of `questions_devx.json`, 60 per type, scored
2026-12-16 07:40 with `scripts/52_dev_prompt_explore.py score`) compared six ways of showing the same lists to the 7B
reader. `heada` (only the facts of the KG lookup head when the question has one, plus one line with the grounded anchor
date) gave 0.744 against 0.547 for prompt v3, +0.197 [0.147, 0.247] (83 gains, 12 losses); Multiple 0.344 -> 0.717;
first fact of the same lists 0.819. The other variants: v3a 0.600, v3o 0.497, v3ao 0.556, head 0.681. heada was the best
of six on one dev sample, with no correction for multiple comparisons; this experiment tests heada alone on the test
sample.

## Prompt `heada` (fixed; the code of part B, no change)

- Facts: when the final lookup (`tear.rerank.kgx.kgx_list(..., ties=False)`) puts a head on the list, the first
  min(15, head length) facts of that head, in the order of the list; otherwise the top 15 facts of the list.
- One line after the question when the question has a resolved anchor in `cache/multitq_orig/anchors.json`
  (`scripts/52_dev_prompt_explore.py: anchor_line`): 'Note: in this question "after <phrase>" means after <date>.'
  (before / after anchors) or 'Note: in this question "the same <unit> as <phrase>" means <period>.' (same day / month
  / year anchors). The date is the grounded anchor date the lookup itself uses; no gold label enters.
- Otherwise prompt v3 (`tear/reader/prompt.py`), k = 15, greedy, question text `stage_query(q)` as in every reader run.

## Settings and runs

- `heada` on `kgx0_tear_window_date` (primary; the TEAR+GC lists of the paper).
- `heada` on `kgx0_tear_window_promote_date` (secondary; experiment 5's list, where a question without a head shows
  the promote list).
- Run 1: Qwen2.5-7B-Instruct-4bit, 48 new tokens, `sample_6000.json`, both settings (primary first).
- Run 2: Qwen2.5-14B-Instruct-4bit, 256 new tokens, `sample_stronger_reader.json` (1,200), both settings, only if the
  point estimate of (Q) is above 0.
- Copies: a prompt that is identical, character for character, to one the same model has already answered with the same
  token budget is not read again (greedy decoding): the v3 predictions of `kgx0_tear_window_date` (results/kg_reader/pred)
  and `kgx0_tear_window_promote_date` (results/promote_gc_reader/pred), and prompts shared by the two settings. Before
  any reading, the v3 prompt rebuilt here must equal for every question the prompt of those runs (same facts, same
  question text), which is checked by rebuilding the lists: the reconstructed `kgx0_*` lists must equal the saved arrays.
- Code: `scripts/54_head_prompt_reader.py` (prepare / read / score), run script `logs/run_head_prompt_reader.sh`;
  outputs `results/head_prompt_reader/`.

## Measures

Scoring as in experiments 4 and 5 (`scripts/46_kg_reader_report.py: score`, reader+date "strict" and the list-level
rule; paired bootstrap 10,000 draws, seed 0; McNemar with continuity correction; re-weighting to the test distribution of
question types with `wboot`). Before new values are computed the scoring must reproduce the stored v3 values (7B
`kgx0_tear_window_date` 0.4950, `kgx0_tear_window_promote_date` 0.5055; 14B 0.5858, 0.5900).

- **(Q) primary**: 7B, 6,000 questions, strict: heada on `kgx0_tear_window_date` - v3 on `kgx0_tear_window_date`.
  Interval above 0 -> "heada raises the 7B reader's accuracy"; below 0 -> "lowers"; otherwise "no change confirmed".
- **(Q14)**: the same difference for the 14B reader on its 1,200 questions (run 2).
- **(R) secondary**: 7B, heada on `kgx0_tear_window_promote_date` - v3 on `kgx0_tear_window_date`, and heada(promote) -
  heada(kgx0); the same for 14B when run 2 is made.
- Descriptive: re-weighted values and differences; by question type, Multiple / Single, entity / time answers, with and
  without a head, with and without the anchor line; against the top-ranked fact of the same list; against TimeR4's
  released predictions (strict and list rule); how many prompts change and how many are read.

## What is written whatever the result

- The supplement gets a section with the values above, stating that heada was chosen on dev among six variants
  (experiment 5 part B) after the registered experiments, and that the test run checks heada alone.
- If (Q) raises: the main text reports TEAR+GC with heada as an extension of the reader setting (new rows in Tables 3
  and 8 next to the v3 rows, which stay), and the abstract and limitations give the new reader values with the dev
  selection stated. If (Q) does not raise: one sentence in the main text that the dev gain did not carry over, with the
  values.
- No claim that heada is the best prompt, and no claim about other readers than the two run here.

## Log

- 2026-12-16 07:34, prepare (`scripts/54_head_prompt_reader.py prepare`; no accuracy computed): for all 6,000 sampled
  questions the rebuilt `kgx0_tear_window_date` and `kgx0_tear_window_promote_date` lists equal the saved arrays, and
  every v3 prompt rebuilt here equals `build_prompt(facts, stage_query(q), "v3")`, the prompt of scripts/07. Plan
  (`results/head_prompt_reader/plan.csv`): 7B, 6,000 questions: 4,502 have a lookup head on `kgx0_tear_window_date`
  (4,504 on the promote list), 2,947 an anchor line; 3,740 heada prompts are read for the primary setting (after_first
  991, before_last 994, equal_multi 915, before_after 429, equal 352, first_last 59) and 133 more for the secondary
  one; the rest are identical to prompts already answered. 14B, 1,200 questions: 733 + 30 to read. Expected 7B time
  5.0 to 6.0 hours of awake time at 4.7 to 5.5 s per prompt; 14B about 3 to 3.5 hours.
- 2026-12-16 07:35, run script `logs/run_head_prompt_reader.sh`: run 1 (7B, both settings), then `score`; run 2 (14B) starts
  only when the (Q) line of `decisions.txt` has a positive difference, as registered; then `score` again.
