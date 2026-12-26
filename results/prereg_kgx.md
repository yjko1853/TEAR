# Pre-registration: follow-up rules for the KG lookup (post-hoc extension `kgx`)

Registered 2026-12-14 20:18, before any `kgx` list existed for a test question. **Post-hoc extension, not part of the pre-registered
main setting.** It is reported next to the main setting, the stated-period extension (`prereg_date_window.md`) and the KG
lookup (`prereg_kg_group.md`; lists `kg_*`, `kgp_*`), whose lists and result files are not touched. The manuscript is not
changed by this note. Later changes are listed as deviations with their reason.

## Why it exists, and what was known beforehand

The final-review session asked whether the remaining errors of the lookup `kgp_tear_window_date` can be reduced by rules of the
same kind: a constraint that resolves to a concrete period, a named event or a named entity is looked up in the KG instead of
being ranked inside the dense pool. Known before the design (stated so that the extension is not read as blind):

- The residual-error aggregate on the **test** questions (`results/kg_group/multitq_orig_residual.csv`, descriptive, written
  in the previous task of this session): on after_first the lookup's top fact is right for 73%; the misses are the gold
  answer in the valid window but not at the extreme date 10.3%, not in the group of the reference event's relation 8.3%, a
  tied fact names the gold answer 4.6%, anchor date 1.3%, empty 1.1%. The directions below (dated `equal` questions, `first_last`
  with a time answer, tie order, selection without a cue) were suggested from that aggregate by the final-review session.
- LLM-free Hit@1 of `kgp_tear_window_date` on the test set: all-mpnet 0.794, bge 0.840 (bge by type: after_first 0.759,
  before_after 0.826, before_last 0.778, equal 0.896, equal_multi 0.752, first_last 0.877); ICEWS18 0.832.
- The design below used **only the MultiTQ dev split**; no test question was run with the code of this note before this
  registration. The size of any effect on the test set is not known.

## Dev sample and design procedure

`scripts/39_kgx_dev_sample.py`, `logs/build_kgx_dev.sh`: 7,200 dev questions (the 4,000 of `prereg_kg_group.md` plus 1,000 `equal`
with an entity answer, 600 `equal` with a time answer, 1,200 `first_last` with a time answer and 400 with an entity answer;
seed 15), with the retrieval, labels, grounding and lists produced by the code of the test run (CPU). Each candidate rule was
applied alone on top of `kgp_tear_window_date` and counted as gains / losses of the exact LLM-free top-1 hit
(`scripts/40_kgx_dev_design.py`, `results/kg_group/kgx_dev_*.csv`). A rule is adopted only when its dev gain is clear and its dev
loss small, and when it can be stated as one general principle; no wording of the question is matched.

## Adopted rules (each one sentence of principle)

`tear/rerank/kgx.py` (`kgexec.py` and the lists `kg_*`, `kgp_*` are unchanged; `kgx_list` with every flag off reproduces `kgp_list`).

- **R1, order of same-day facts (ties).** The KG is a sequence ordered by date and then by its own listing order; first /
  after take the first-listed fact of the extreme date, last / before the last-listed one (instead of the question-fact
  similarity). Applied to the facts that tie at the extreme date in the main lookup, the same-period variant and the
  stated-period variant. Dev: after_first 0.789 -> 0.815 (28 gains, 2 losses), before_last 0.808 -> 0.846 (40 / 2),
  equal_multi +4 / 0. **Caveat registered here:** this is a convention of the benchmark's gold answers; on the ICEWS18 dev
  questions (generated) ties are rare (8 of 185 after_first lookups, 9 of 196 before_last, 16 of 79 before_after) and the two rules
  differ by at most 2 hits, in the direction of the similarity. Therefore the list is also made without R1 (`kgx0_*`).
- **R2, a dated constraint is a KG query.** For a question with a date constraint that is a stated period (day, month, year after
  "in" / "on") or an explicit before / after date, no first / last cue, no grounded anchor, an entity answer and a topic entity,
  every KG fact that satisfies the date and has the topic entity opposite the answer slot (any relation) is a candidate; the 15
  most similar to the question head the list, the rest of the list follows unchanged. Dev: dated `equal` 0.796 -> 0.898 (102 gains,
  0 losses; gold answer among the candidates for 999 of 999 applicable questions), unanchored `before_after` 0.772 -> 0.790
  (19 / 1).
- **R3, first / last without a date.** For a question with a first / last cue, no date and no anchor, an entity answer and a
  topic entity, the group of the topic entity and the relation of the top-ranked fact over the whole history is looked up and its
  first / last fact (R1 order on ties) heads the list. Dev: `first_last` entity answers 0.505 -> 0.678 (77 gains, 2 losses);
  `first_last` time answers unchanged.

All three act through one mechanism with the main lookup (candidates from the KG when the constraint is concrete) and need no
parameter, label, LLM or API. Dev, all 7,200 questions: `kgp` 0.794 -> `kgx` 0.830 (271 gains, 7 losses); without R1 (`kgx0`)
0.820 (191 / 3).

## Candidates examined on dev and not adopted

| candidate | dev result | reason |
|---|---|---|
| `first_last` with a time answer: earliest / latest date of the top-ranked fact's (s, r, o) group | 0 of 1,554 changed | TR already takes the extreme occurrence of that triple inside the pool; the 211 misses (13.5%) pick the wrong triple, among them cases with subject and object exchanged ("Iran threatened the head of government of Egypt"), which needs a model of relation direction, not a lookup |
| relation of the lookup group taken from the retriever (top-1 fact, vote of the top 5 or of 10 pool facts with the topic) instead of the reference event's | after_first 0.789 -> 0.47-0.57 | the grounded relation is far better than the retriever's |
| anchor date of an event with several days: earliest / latest / narrowest | within 0.003 of the grounded rule | no better rule |
| gold answer not in the group (relation / topic of the reference event wrong) | not a lookup problem | needs better grounding |
| selection without a cue, same-period anchored `equal_multi` (all valid facts by similarity) | 295 of 345; first-listed 297, last-listed 294, any valid fact 304 | already at the ceiling |
| before_after without a cue: nearest date vs similarity over all valid facts | 0.772 vs 0.763 | nearest is kept |
| R2 ranking with the relation of the list's top fact | 0.900 vs 0.898 | no gain, one more rule |
| R2 as a union with the list's own period facts | 0.887 vs 0.898 | worse and longer to state |

## Runs (CPU, no LLM, no API, no download; `logs/run_kgx.sh`, nice)

1. MultiTQ test, 54,584 questions, pools all-mpnet-base-v2 and bge-base-en-v1.5: lists `kgx_tear_window_date` and
   `kgx0_tear_window_date` (new files `cache/<ds>/rerank/{kgx,kgx0}_tear_window_date_rule_v2_ground_exact_anydate_top30_ids.npy`)
   against `kgp_tear_window_date` (the saved list; the check that `kgx_list` with all flags off reproduces it is part of the run):
   LLM-free exact Hit@1 (all, by type, by type and answer type, Single / Multiple, entity / time), coverage@k (k = 1, 5, 10, 15, 20,
   30), paired McNemar and bootstrap (10,000 draws, seed 0 per comparison), the number of lost questions, and the number of
   questions whose top-15 list differs from `kgp` in the 6,000-question sample, the 1,200-question stronger-reader sample and the
   first 2,000 ICEWS18 questions of the reader order.
2. The generated ICEWS18 questions (6,000) and the paraphrased questions (600; 439 valid; with and without an anchor phrase found),
   with the same measures.

## Decision rules

- A rule counts as supported on a question group when the 95% interval of the paired difference `kgp` -> `kgx` on that group lies
  above 0 on both MultiTQ pools. A group where it does not is reported as not supported, and the extension is described without it.
- If `kgx` lowers coverage@15 of any group by more than 0.01, or loses more than 1% of a group's questions, the report says so.
- `kgx` against `kgx0` shows what R1 adds; because R1 is a benchmark convention, its gain on ICEWS18 and on the paraphrases is
  reported separately, and a gain that appears only on MultiTQ is described as such.
- Everything is written whatever the result, to `results/kg_group/kgx_*`, `results/kg_group/kgx_report.md` and the history
  document; the manuscript is not changed.

## Deviations

(none yet)

## Outcome (written 2026-12-14 20:35, after the runs; nothing above was changed)

Runs: `logs/run_kgx.sh` (2026-12-14 20:19-20:35, CPU, nice, no LLM), `scripts/41_kgx_eval.py`, `scripts/42_kgx_report.py`; files
`results/kg_group/kgx_*` (`kgx_report.md` is the full report), lists `cache/<ds>/rerank/{kgx,kgx0}_tear_window_date_rule_v2_ground_exact_anydate_top30_ids.npy`
for all four pools. `kgx_list` with every flag off reproduced the saved `kgp_tear_window_date` list exactly on every pool (assertion in the run).
193 tests pass (5 new for `tear/rerank/kgx.py`). The `kg_*` / `kgp_*` lists and result files were not touched.

LLM-free exact Hit@1, `kgp_tear_window_date` -> `kgx_tear_window_date` (95% bootstrap interval of the paired difference; gains / losses):

| group | all-mpnet (54,584) | bge-base (54,584) | ICEWS18 (6,000) |
|---|---|---|---|
| all | 0.794 -> 0.833 (+0.039 [0.038, 0.041]; 2,176 / 24) | 0.840 -> 0.858 (+0.018 [0.017, 0.019]; 1,021 / 41) | 0.832 -> 0.846 (+0.015 [0.012, 0.018]; 94 / 4) |
| after_first | 0.733 -> 0.777 (+0.045 [0.039, 0.050]) | 0.759 -> 0.801 (+0.043 [0.038, 0.048]) | 0.827 -> 0.828 (+0.001 [-0.002, 0.005]) |
| before_last | 0.758 -> 0.807 (+0.049 [0.043, 0.054]) | 0.778 -> 0.830 (+0.052 [0.046, 0.057]) | 0.839 -> 0.840 (+0.001 [-0.002, 0.005]) |
| before_after | 0.790 -> 0.806 (+0.017 [0.014, 0.019]) | 0.826 -> 0.840 (+0.015 [0.012, 0.017]) | 0.801 -> 0.834 (+0.033 [0.022, 0.045]) |
| equal | 0.818 -> 0.891 (+0.073 [0.069, 0.077]) | 0.896 -> 0.902 (+0.006 [0.005, 0.007]) | 0.848 -> 0.892 (+0.044 [0.032, 0.057]) |
| equal_multi | 0.722 -> 0.731 (+0.009 [0.006, 0.013]) | 0.751 -> 0.761 (+0.010 [0.006, 0.013]) | 0.852 -> 0.852 (0) |
| first_last | 0.839 -> 0.848 (+0.009 [0.007, 0.011]) | 0.877 -> 0.886 (+0.009 [0.007, 0.011]) | 0.822 -> 0.833 (+0.011 [0.005, 0.018]) |
| Multiple / Single | 0.741 -> 0.780 / 0.816 -> 0.855 | 0.765 -> 0.804 / 0.871 -> 0.880 | 0.839 -> 0.840 / 0.824 -> 0.853 |
| entity / time | 0.767 -> 0.822 / 0.861 unchanged | 0.818 -> 0.844 / 0.894 unchanged | 0.823 -> 0.843 / 0.860 unchanged |

- Decision rule: on both MultiTQ pools every group's interval lies above 0 (after_first, before_last, before_after, equal, equal_multi,
  first_last), so the three rules are supported there. On ICEWS18 after_first and before_last do not change (their only differing
  rule, R1, has no effect on the generated questions); the gains there come from R2 and R3.
- Sizes: `first_last` with an entity answer 0.467 -> 0.622 (mpnet; 99 gains, 3 losses), 0.583 -> 0.738 (bge); dated `equal` with an
  entity answer 0.796 -> 0.908 (mpnet; 1,266 / 5), bge 0.899 -> 0.908, ICEWS18 0.817 -> 0.889; `equal` / time and `first_last` / time
  answers are unchanged (0 questions) in every pool.
- R1 alone (`kgx0` -> `kgx`, all-mpnet): +0.0115 [0.0105, 0.0124] (637 / 12): after_first +0.045, before_last +0.049, `first_last`
  +0.001, before_after +0.0003. On ICEWS18 `kgx0` and `kgx` are equal (0.846 / 0.846), so R1 is a gain that exists on the MultiTQ
  gold only. R2 + R3 alone (`kgp` -> `kgx0`, all-mpnet): +0.0280 [0.0266, 0.0293] (1,539 / 12): equal +0.073, before_after +0.016,
  first_last +0.008. Without R1 the bge pool reaches 0.847 (kgp 0.840), ICEWS18 0.846.
- Coverage@15 (all-mpnet): all 0.927 -> 0.946, equal 0.933 -> 0.989, first_last 0.984 -> 0.987, the other types unchanged; bge all
  0.957 -> 0.958, ICEWS18 0.940 -> 0.944. The smallest change of any group is -0.0003 (bge before_last), so no group falls by more than 0.01.
  No group of at least 100 questions loses more than 1% of its questions; the largest share is bge first_last / entity, 6 of 619 (0.97%), then mpnet first_last / entity 3 of 619, and among the larger groups bge before_after 21 of 11,073 (0.19%).
- Paraphrases (valid 439; kgp -> kgx0 -> kgx): 0.579 -> 0.581 -> 0.615; with an anchor phrase found (387) 0.656 -> 0.656 -> 0.695;
  none found (52) 0.000 -> 0.019 -> 0.019; before_last 0.535 -> 0.535 -> 0.595 (12 gains, 0 losses), after_first 0.510 -> 0.515 -> 0.535.
- Questions whose top-15 list differs from `kgp` (`kgx`; `kgx0`): 6,000-question MultiTQ sample 974 (822); 1,200-question stronger-reader
  sample 192 (162); first 2,000 ICEWS18 questions of the reader order 340 (304); all-mpnet test set 13,552 (12,536), bge 12,448 (11,442);
  the top-1 fact differs for 275 (134) of the 6,000 and 61 (31) of the 1,200.
- Deviations: none in the runs. The `kgx` lists for the Hard-window base were not built (the follow-up concerns the lookup on top of
  `tear_window_date`).

## Addition after the outcome (2026-12-14 21:00, final-review session; nothing above was changed)

- The lists for the Hard-window base, which this note did not plan, were built afterwards for the ablation row
  "Hard window + GC" of the manuscript: `manuscript/derived/build_kgx_hardwindow.py` writes
  `cache/<ds>/rerank/{kgx0,kgx}_hardwindow_date_rule_v2_ground_exact_anydate_top30_ids.npy` for `multitq_orig`, `multitq_bge`
  and `icews18` with the unchanged `tear/rerank/kgx.py` (`kgx_list` on top of the saved `hardwindow_date` list; with every
  flag off it reproduces the saved `kgp_hardwindow_date` list exactly on each pool, asserted in the script). Values:
  `manuscript/derived/group_completion_hardwindow.py` -> `manuscript/derived/gc_hw_{llmfree,coverage,pairs}.csv` and
  `manuscript/derived/group_completion_stats.py`. This comparison was made after the test results above were known and is
  descriptive: all-mpnet `kgx0_hardwindow_date` 0.788 against `kgx0_tear_window_date` 0.822 (+0.034 [0.033, 0.036]).
- The manuscript takes `kgx0_tear_window_date` (R2 and R3, without the tie rule R1) as its final setting and reports
  `kgx_tear_window_date` as a labelled variant, in line with the caveat registered for R1.
