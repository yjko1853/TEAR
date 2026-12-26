# Registration: relation cues of DR in the date supplement of group completion (follow-up `kgxc`)

Registered 2026-12-25 15:38 KST (time from `date`), after the dev work in `results/gc_iii_dr/dev_log.md` and before any
`kgxc` list existed for a test question. **Post-hoc extension, not part of the pre-registered main setting.** It is reported
next to TEAR+GC+DR (`kgx0_tear_window_date_dr`, `prereg_dirrel.md`), whose lists and result files are not touched. Results are
reported whatever they show; deviations are added at the end of this file.

Code: `tear/rerank/kgxc.py` SHA-256 be8569ca231084c20ac46ef2c066a70f7a3d795f82724f96caef256074436a4d,
`scripts/69_gc_cues_eval.py` SHA-256 237b79c2cd6ebc8e93ba0b280f2d312267b0403e3dfc207a136a14efdbdf650d
(dev script `scripts/68_gc_iii_dr_dev.py` b6e452e956fc62731951c45ba2b8cf8149bcea0bf20788b85a066fefbb82f05c).

## Why it exists, and what was known beforehand (stated so that the result is not read as blind)

- Review 9 post hoc analysis of the **test** split (`scripts/65b_review9_gc_case_detail.py`, aggregate only, reported in the
  manuscript): in TEAR+GC+DR the date-supplement branch e2 of group completion (explicit before / after date, no cue, no
  grounded anchor, entity answer) fires for 6,289 questions, where the top-ranked fact answers 0.837 against 0.876 for the
  same list without group completion (191 gained, 435 lost); the stated-period branch e1 fires for 11,270 questions (0.908
  against 0.827). The manuscript attributes the e2 loss to the supplement ignoring DR's relation cues. The direction of this
  follow-up therefore comes from a test aggregate.
- No test question was read and no test list was computed with the code of this note before this registration.

## Rule (one sentence of principle)

The date supplement of group completion (branches e1 and e2 of `kgx_list`) orders the KG facts of the date by question-fact
similarity; it now multiplies that similarity by lambda4 = 0.8 for a fact whose relation does not fit the question's
relation cues (`tear.rerank.dirrel.relation_mask`), exactly as DR already does for the pool scores. The facts admitted, the head
size (15), the branches and every other step are unchanged; with lambda4 = 1 the list equals `kgx0_tear_window_date_dr`.
lambda4 = 0.8 is the value of every TEAR penalty; it was not tuned (0.5 gave the same dev result).

## Dev results (MultiTQ dev only; `results/gc_iii_dr/`, `results/gc_cues/multitq_orig_devy_*`)

| split | TEAR+GC+DR | + cues in the supplement | diff (95% CI), gained / lost | e1 | e2 |
|---|---|---|---|---|---|
| devx (7,200, design) | 0.853 | 0.870 | +0.017 (0.014-0.020), 126 / 7 | 0.899 -> 0.962 | 0.804 -> 0.903 |
| devy (6,001, held out, test composition) | 0.854 | 0.874 | +0.020 (0.016-0.023), 122 / 5 | 0.915 -> 0.965 | 0.841 -> 0.925 |

On devy the e2 branch without group completion answers 0.895; with the cues it answers 0.925 (+0.030, 0.017-0.044). The design
was fixed (dev_log.md) before the devy run; `scripts/69_gc_cues_eval.py --split devy` reproduces the dev script's devy values.

## Runs (CPU, numpy only, no LLM, no API, no download)

`scripts/69_gc_cues_eval.py <ds>` for ds = multitq_orig (all-mpnet pool, 54,584), multitq_bge (bge pool, 54,584), icews18
(6,000 generated) and multitq_para (600 paraphrased), each once. Each run first checks that the DR list reproduces the saved
`tear_window_date_dr` and that the factor-off list reproduces the saved `kgx0_tear_window_date_dr`, and stops otherwise. New
files only: `cache/<ds>/rerank/kgxc_tear_window_date_dr_rule_v2_ground_exact_anydate_top30_ids.npy`,
`results/gc_cues/<ds>_test_{llmfree,pairs,branch}.csv`. Coverage@15, occupancy and the leaderboard columns of the new list
are then computed with the rules of `manuscript/derived/dr_main_row.py` (a copy that adds the new list).

## Hypotheses and decision rule

- **H1 (primary).** MultiTQ test, all-mpnet pool: `kgxc_tear_window_date_dr` has a higher LLM-free exact Hit@1 than
  `kgx0_tear_window_date_dr` (paired bootstrap 95% CI above 0 and McNemar p < 0.05).
- **H2.** The same with the bge pool.
- **H3.** All-mpnet pool, the questions of branch e2: the new list is above the same pool's list without group completion
  (`tear_window_date_dr`), i.e. case (iii) with an explicit date no longer loses (same test).
- Reported without a hypothesis: e1, each qtype, entity / time answers, Multiple / Single, ICEWS18, the paraphrases.
- **If H1 holds**, the manuscript reports the new list as the last refinement of TEAR+GC+DR and uses its value as the headline
  LLM-free result (abstract, highlights, leaderboard, conclusion). Every analysis that was run on `kgx0_tear_window_date_dr`
  (readers, leave-one-out, branches, MRR, paraphrases, the LLM parser, sensitivity, baselines) keeps its list and is labelled
  as TEAR+GC+DR; none is re-run under this registration. **If H1 fails**, the refinement is reported as not confirmed and the
  manuscript keeps 0.847.

## Results (test run 2026-12-25 15:37-15:57, `scripts/69_gc_cues_eval.py`, logs `logs/gc_cues_<ds>_test.log`; appended after the run, nothing above changed)

No deviation: the code hashes above are those of the run. All four runs reproduced the saved `tear_window_date_dr` and
`kgx0_tear_window_date_dr` before writing `kgxc_tear_window_date_dr`; the factor never changed which branch fires. LLM-free
exact Hit@1 (`results/gc_cues/<ds>_test_{llmfree,pairs,branch}.csv`; `manuscript/derived/gc_cues_main_row.py`, a second code
path, gives the same values and coverage@15 0.9544 / 0.9614, occupancy unchanged):

| pool | TEAR+GC+DR | + cues in GC | diff (95% CI), gained / lost | e1 (stated period) | e2 (explicit date) |
|---|---|---|---|---|---|
| MultiTQ, all-mpnet (H1) | 0.8467 | **0.8664** | +0.0197 (0.0185-0.0209), 1,136 / 61 | 0.908 -> 0.958 (n 11,270) | 0.837 -> 0.920 (n 6,289) |
| MultiTQ, bge (H2) | 0.8636 | **0.8817** | +0.0180 (0.0169-0.0192), 1,049 / 64 | 0.908 -> 0.962 | 0.880 -> 0.940 |
| ICEWS18, generated | 0.8600 | 0.8740 | +0.0140 (0.0112-0.0170), 86 / 2 | 0.889 -> 0.946 (611) | 0.801 -> 0.891 (543) |
| MultiTQ paraphrased (600) | 0.5050 | 0.5050 | 0 (no top-15 list changes) | | |

McNemar p < 1e-10 for H1 and H2. **H1 and H2 hold.** H3: on the 6,289 e2 questions (all-mpnet) the new list answers 0.920
against 0.876 without group completion, +0.044 (0.039-0.049), 280 / 4, p < 1e-10: **H3 holds**; the branch no longer loses
(with bge 0.940 against 0.904; e1 with bge 0.962 against 0.952, where the list without cues had been below, 0.908). Only
entity-answer questions of the equal and before_after types change; time answers, Multiple questions and the other branches
are identical (all-mpnet: entity 0.813 -> 0.840, Single 0.886 -> 0.913, equal 0.916 -> 0.948, before_after 0.808 -> 0.855).
Top-1 changed for 1,904 questions, the top-15 list for 7,001 (12.8%). The paraphrase set has only Multiple types, where
neither branch applies.

Decision (registered rule): the manuscript reports `kgxc_tear_window_date_dr` as the last refinement of TEAR+GC+DR ("+ cues in
GC") and uses 86.6 (88.2 with bge) as the headline LLM-free value; the readers and other analyses keep the lists without it.

Correction (2026-12-25 16:05, rounding only, no rerun): the devy difference in the dev table above is +0.0195 (0.0160-0.0233),
i.e. +0.019 with half-up rounding of the saved value 0.019497, not +0.020; the test interval of H1 is 0.018-0.021 at three
decimals (0.018467-0.020922).

Timing note (2026-12-25 16:09, from file-system times, no rerun): this file was created at 15:37:26 (birth time); the header's
"15:38" is one minute late. The test run started at 15:37:29 (birth time of `logs/gc_cues_multitq_orig_test.log`), after this
file existed, and the first `kgxc` test list was written at 15:39:01.

Post-hoc addition (2026-12-25 23:39, after a mock review; not registered): the decision rule above kept the readers and the
other analyses on `kgx0_tear_window_date_dr`. A mock review (review 10) asked that the method reported as the headline be the
one analysed, so the analyses are repeated on `kgxc_tear_window_date_dr` and reported as post hoc: leave-one-out, scope of
group completion and slot-blind measures (`scripts/70_final_list_analyses.py`), sensitivity (`scripts/72_sensitivity_final.py`),
error classes and paraphrases (`manuscript/derived/final_stats.py`), and the 7B and 14B readers on the questions whose prompt
changed (`scripts/71_gc_cues_reader.py`; greedy decoding, identical prompts copied). The registered results above are unchanged.

Post-hoc runs finished (2026-12-26 00:5x): 72_sensitivity_final.py ended 2026-12-25 23:59 (max change 0.0025 at lambda4=0.9); 71_gc_cues_reader.py read 551 (7B) and 116 (14B) changed prompts, finished 2026-12-26 00:5x, scored into results/gc_cues_reader/; reported in Supplementary Section S32 as post hoc.
