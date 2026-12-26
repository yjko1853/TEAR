# Pre-registration: experiment 7, the readers on the TEAR+GC+DR lists

Registered 2026-12-21 19:48 by the manuscript session (`tear-final-review`), before any prompt of this experiment was read by a
reader and before any reader value on the DR lists was computed. The result is reported whatever it shows. Later changes are
listed as deviations with their reason. Approval: the user asked to register and run it ("네, 등록하고 돌려줘", 2026-12-21);
no paid API is used.

## Why

The role-direction and relation-cue penalties (DR; `results/prereg_dirrel.md`, `tear/rerank/dirrel.py`) raise the LLM-free
top-1 accuracy of the final lists from 0.822 (`kgx0_tear_window_date`, TEAR+GC) to 0.847 (`kgx0_tear_window_date_dr`,
TEAR+GC+DR) on the 54,584 test questions, mostly on date answers (0.861 -> 0.930). The manuscript (2026-12-20 23:30) now
reports TEAR+GC+DR as its final setting, but its reader values (7B and 14B, prompts v3 and heada) are still those of the
TEAR+GC lists, and the limitations say that no reader has read the DR lists. This experiment reads them.

## Lists, readers and prompts (all fixed; no new prompt, no new parameter)

- Lists: `kgx0_tear_window_date_dr` (saved by `scripts/56_dirrel_eval.py`, 2026-12-20). Before any reading, the lists are
  rebuilt for every sampled question with the code that made them (`tear.rerank.kgx.kgx_list(..., ties=False)` on the saved
  `tear_window_date_dr` list) and must equal the saved array; the lookup head is recorded in the same pass.
- Prompts: v3 (`tear/reader/prompt.py`, the top 15 facts) and heada (experiment 6, `results/prereg_head_prompt_reader.md`:
  the facts of the lookup head when the list has one, otherwise the top 15, plus the anchor-date line), built with the
  functions of `scripts/52_dev_prompt_explore.py`; question text `stage_query(q)`; k = 15; greedy decoding.
- Readers: Qwen2.5-7B-Instruct-4bit, 48 new tokens, `sample_6000.json` (1,000 per question type); Qwen2.5-14B-Instruct-4bit,
  256 new tokens, `sample_stronger_reader.json` (1,200, inside the 6,000).
- Order: 7B heada, 14B heada, scoring; 7B v3, 14B v3, scoring. Every stage is run whatever the earlier stages show, because
  the paper reports both readers and both prompts.
- Copies: a prompt identical, character for character, to one the same model has already answered with the same token
  budget is not read again: v3 on `kgx0_tear_window_date` (experiment 4) and on `kgx0_tear_window_promote_date`
  (experiment 5), heada on both lists (experiment 6), and prompts shared within this run.
- Baselines (already read, not read again): the same reader and prompt on `kgx0_tear_window_date`. The scoring must first
  reproduce their stored strict values: 7B v3 0.4950, 7B heada 0.6918, 14B v3 0.5858, 14B heada 0.7300.
- Code: `scripts/57_dirrel_reader.py` (prepare / read / score), run script `logs/run_dirrel_reader.sh`; outputs
  `results/dirrel_reader/`.

## Measures

Scoring as in experiments 4 to 6 (`scripts/46_kg_reader_report.py: score`, reader+date "strict" and the list-level rule;
paired bootstrap 10,000 draws, seed 0; McNemar with continuity correction; re-weighting to the test distribution of question
types with `wboot`). The first fact of each list is scored as in `results/dirrel` (unchanged top-1 facts keep the stored
first-fact value of `kgx0_tear_window_date`; changed ones take `dr_ok` of `results/dirrel/multitq_orig_test_changed.csv`, after
checking that `base_ok` there equals the stored value).

- **(P) primary**: 7B, 6,000 questions, strict: heada on `kgx0_tear_window_date_dr` - heada on `kgx0_tear_window_date`.
  Interval above 0 -> "DR raises the reader's accuracy"; below 0 -> "lowers"; otherwise "no change confirmed".
- **(P14)**: the same difference for the 14B reader on its 1,200 questions.
- **(S), (S14) secondary**: the same differences with prompt v3.
- Descriptive: re-weighted values and differences; by question type, Multiple / Single, entity / time answers, with and
  without a lookup head, questions whose top-1 fact DR changes or not; against the first fact of the DR lists; against
  TimeR4's released predictions (strict and list rule); how many prompts change and how many are read.

No direction is predicted for the readers. DR changes the top-1 fact of 5.6% of the test questions, and the heada prompt
of a question with a lookup head changes only when DR changes the head; the main expected change is on date answers, where
there is no lookup head and both prompts show the top 15 facts.

## What is written whatever the result

- The supplement gets a section with the values above.
- The main text gives the reader values on the TEAR+GC+DR lists for both readers and both prompts (Section 4.9.3 and the
  reader rows of Table 8, with the TEAR+GC reader values kept in Section 4.9.2 and the supplement), and the abstract,
  limitations and conclusion use the values of the final lists. If DR lowers a reader, that is stated with the values.
- The sentence that no reader has read the DR lists is removed. No claim about other readers or prompts.

## Log

- 2026-12-21 19:48, prepare (`scripts/57_dirrel_reader.py prepare`; no accuracy computed): for all 6,000 sampled questions the
  rebuilt `kgx0_tear_window_date_dr` lists equal the saved array, and every v3 prompt equals
  `build_prompt(facts, stage_query(q), "v3")`. Plan (`results/dirrel_reader/plan.csv`): 7B, 6,000 questions, 4,503 with a
  lookup head; heada: 4,542 prompts identical to the TEAR+GC heada prompt, 1,417 to read (first_last 903, equal 319,
  equal_multi 134, before_after 27, after_first 20, before_last 14); v3: 1,886 identical, 2,782 to read. 14B, 1,200
  questions: heada 298 to read, v3 547. Expected awake time at 4.7 to 5.5 s (7B) and about 7 s (14B) per prompt: 7B heada
  about 2 hours, 14B heada about 35 minutes, 7B v3 about 4 hours, 14B v3 about 1 hour.
- 2026-12-21 19:49, scoring checked before any reading: the stored strict values of the four baselines are reproduced (7B heada 0.6918, v3 0.4950; 14B heada 0.7300, v3 0.5858); no reader value on the DR lists exists yet. Run started with `caffeinate -is bash logs/run_dirrel_reader.sh`.
- Time stamps above corrected 2026-12-21 19:51 to the file times (they were first written a few minutes ahead of the clock);
  the order of the steps is unchanged: registration text, prepare (19:48:43), script with stage arguments and run script
  (19:49:06), scoring check (19:49:42), first reading stage started 19:49:46.
- 2026-12-21 22:58, scoring after the two heada stages: (P) 7B +0.0168 [0.0110, 0.0227], 212 gains / 111 losses; (P14) 14B +0.0208 [0.0075, 0.0342], 45 / 20 (results/dirrel_reader/decisions.txt). The 7B v3 stage stopped after 2 of 6,000 predictions when the controlling session ended (no error; the reading process ended with it). 2026-12-22 21:39: run script restarted unchanged; it resumes from the saved predictions.
- 2026-12-22 22:41, manuscript: the primary results (head prompt) were written into the main text, the supplement's Table S22, the Korean copy and the companion documents before the v3 stage finished; nothing in this registration changed. The v3 values and Supplementary Section S24 follow when the run ends.
- 2026-12-23 04:31: the v3 stages ended at 04:26 (7B 6,000 and 14B 1,200 questions; no error). Scoring (`results/dirrel_reader/decisions.txt`):
  (S) 7B v3 -0.0102 [-0.0193, -0.0010], McNemar p 0.033, 365 gains / 426 losses -> "DR lowers the reader's accuracy"
  (re-weighted -0.0016 [-0.0105, 0.0075]); (S14) 14B v3 -0.0075 [-0.0284, 0.0133], p 0.533, 78 / 87 -> "no change confirmed"
  (re-weighted -0.0006). The four baselines were reproduced again. The losses lie in the Multiple questions (7B -0.033) and
  in questions with a lookup head (-0.025), whose top-ranked fact DR mostly leaves unchanged; date answers gain +0.035.
  Written as registered: main text Section 4.9.3 and Table 4 (v3 on the DR lists 0.485 / 0.614), Table 9 reader rows
  replaced by the DR lists (7B 61.4, 14B 67.2; TEAR+GC rows kept in Supplementary Table S22), limitations, Supplementary
  Section S24 (`manuscript/derived/make_supp_dirrel_reader.py`, values re-aggregated independently by
  `manuscript/derived/dirrel_reader_values.py`, identical).
