# Pre-registration: KG lookup of event-anchored before/after constraints (post-hoc extension)

Registered 2026-12-14 08:50, before any list of this extension existed for a test question. **This is a post-hoc
extension, not part of the pre-registered main setting.** It is reported next to the main setting and the stated-period
extension (`prereg_date_window.md`), never in place of them; no number of the manuscript changes. Whether it enters the
manuscript is the author's decision after the results below. Later changes are listed as deviations with their reason.

## Why it exists, and what was known beforehand

TR picks the earliest or latest valid occurrence only inside the 1,000 facts of the dense pool, so on `after_first` and
`before_last` questions (22.9% of the test set) the top-ranked fact answers about a quarter of them
(tear_window_date, LLM-free Hit@1 0.247 and 0.255; coverage@15 about 0.59). Anchor grounding already has what a direct
lookup needs: the reference event's relation, the anchor entity and its date.

What was known when this was registered (stated so that the extension is not read as blind):

- The idea and a first estimate come from a descriptive analysis of the final-review session on **test questions**
  (`side-session-notes/local_4f56cb55…/kg_group_lead_2026-12-14/`, `oracle_kg_execution.py`, `project_kg_execution.py`; not
  a registered result). It executes the lookup below on the whole KG for the 18,863 test questions with an event anchor and
  reports: applicable 0.990 / 0.991 / 0.976 (after_first / before_last / before_after); exact answer rate with ties
  resolved by the smallest entity id 0.778 / 0.712 / 0.772, with any tied entity counted 0.780 / 0.808 / 0.882, with the
  best anchor date chosen against the gold answer 0.800 / 0.824 / 0.882; replacing the top-1 fact of
  tear_window_date (mpnet pool) by the lookup answer gives LLM-free Hit@1 0.633 -> 0.774 over the test set (after_first
  0.247 -> 0.731, before_last 0.255 -> 0.754, before_after 0.651 -> 0.790, Multiple 0.281 -> 0.672). So the direction and the
  size of the effect on the test set are known. The tie rule of that analysis (entity id) is not the one chosen here.
- The design below was done on the MultiTQ **dev** split only; the choices were fixed before any test question was run
  with this code. The test split is used once, to evaluate the fixed rule.

## The rule (fixed on the dev sample)

`tear/rerank/kgexec.py`. For a question with a grounded event anchor of type `after` / `before` (status resolved), a
predicted answer slot that is the subject or the object, and a topic entity, a relation, an anchor entity and a date that
exist in the KG:

1. Group: all KG facts with the reference event's relation and the topic entity opposite the answer slot, `(?, r, topic)`
   for a subject answer, `(topic, r, ?)` for an object answer.
2. Valid: the fact's date is after (before) the anchor date, strictly, and its answer entity is not the anchor entity.
   The anchor date is the one anchor grounding chose (widest window); nothing is re-chosen.
3. Representatives: with a `first` (`last`) cue in the question text (word match, as TR reads cues), the valid facts at the
   earliest (latest) date; without a cue (type `before_after`), the valid facts at the date nearest to the anchor (the
   earliest after it, the latest before it).
4. Ties on the same date: ordered by the cosine similarity of the question and the fact (the retriever's own score,
   computed from the stored embeddings, also for facts outside the 1,000-fact pool), then by answer entity id.
5. Insertion: the representatives head the reranked list; every other candidate keeps its order behind them (duplicates
   removed, 30 kept). Applied to `tear_window_date` (-> `kg_tear_window_date`) and to `hardwindow_date`
   (-> `kg_hardwindow_date`), so that the lookup alone can be told from ATC and TR.
6. Fallback: no valid fact, or an input that is missing (no anchor, not resolved, timestamp slot, topic / relation /
   anchor not in the KG): the list is unchanged.

Only the question's own annotations enter (slot and topic labels of the rules, the grounded reference event, the cue
words); the gold answer is used by the evaluation only. No parameter is learned or tuned; no LLM.

Period variants (separate, `kgp_*` = `kg_*` plus these two; fixed on the dev sample, see the dev table): (S1) a question
with a grounded same-period anchor (`in the same month as X`, type day / month / year): the group of the reference event's
relation inside that period, anchor entity excluded; first / last cue -> the facts at the earliest / latest date of the
period, no cue -> all valid facts by similarity; (S2) a question with a first / last cue and a period stated after "in" /
"on" (`explicit_period`) and no grounded anchor: the same lookup inside the stated period, with the relation of the
top-ranked fact of the list it is put on (the question names no relation). A dateless variant (S3, first / last without a
date, relation of the top-1 fact) was examined and **not adopted**: on the dev sample it changes 36 of 400 `first_last`
questions (5 gains, 0 losses), because most of them ask for a time.

## Design on the dev sample (`scripts/34_kg_group_dev_sample.py`, `scripts/35_kg_group_dev_design.py`)

Dev sample: 4,000 questions of the MultiTQ dev split (seed 14; after_first 1,000, before_last 1,000, before_after 1,000,
equal_multi 600, first_last 400), the retrieval (all-mpnet-base-v2, exact top-1000), NER topic fallback, rule-v2 labels,
anchor grounding and the lists `tear_window_date` / `hardwindow_date` produced with the same code as the test run
(`logs/build_kg_group_dev.sh`, CPU). Criterion: LLM-free Hit@1 (exact) of the lists. Choices (`results/kg_group/dev_design.csv`):

| setting (one change at a time) | after_first | before_last | before_after | all 4,000 |
|---|---|---|---|---|
| tear_window_date, no lookup | 0.241 | 0.250 | 0.633 | 0.414 |
| **final: ties by similarity, no cue -> nearest, grounded date, anchor excluded** | **0.789** | **0.808** | **0.772** | **0.726** |
| ties by answer entity id | 0.778 | 0.809 | 0.772 | 0.723 |
| ties by rank in the main list, then similarity | 0.789 | 0.808 | 0.772 | 0.726 |
| no cue: all valid facts by similarity | 0.789 | 0.807 | 0.763 | 0.723 |
| no cue: keep the list (lookup only with first / last) | 0.789 | 0.807 | 0.633 | 0.690 |
| anchor date: earliest / latest / narrowest of the event's days | 0.789 / 0.786 / 0.786 | 0.810 / 0.808 / 0.810 | 0.770 / 0.775 / 0.773 | 0.726 / 0.726 / 0.726 |
| anchor entity not excluded | 0.786 | 0.805 | 0.771 | 0.724 |
| cue from the dataset's type label instead of the text | 0.789 | 0.808 | 0.772 | 0.726 |

Gains / losses of the final setting on the dev sample: after_first 555 / 7, before_last 568 / 10, before_after 142 / 3
(lookup non-empty for 974, 985 and 391 questions; a tie of several facts for 85, 90 and 19; the anchor event has several
days for 100, 106 and 63). The dev differences between the tie rules and between the anchor-date rules are small (at most
0.011 on one type); similarity was chosen because it needs no arbitrary id order, and the grounding's date rule was kept
because no alternative is better by more than 0.003. Insertion: the head-first form was chosen because it is the
simplest to state; the alternative of adding the group's facts to the pool and letting TR and the window choose was not
built (TR multiplies non-representatives by 0.8 only, so it cannot force the extreme-date fact to the top).
Period variants on dev (`results/kg_group/dev_scope.csv`, tear_window_date as base): S1 `equal_multi` 0.353 -> 0.688
(applicable 349 of 600; 203 gains, 2 losses), S2 0.353 -> 0.393 (190 applicable; 25 gains, 1 loss).

## Runs (all CPU, no LLM, no API, no download; `logs/run_kg_group.sh`, nice)

1. MultiTQ test, 54,584 questions, two pools (all-mpnet-base-v2 and bge-base-en-v1.5): `kg_` and `kgp_` + `tear_window_date`
   / `hardwindow_date` lists next to the unextended ones: LLM-free Hit@1 (all, by type, Single / Multiple, entity / time)
   and coverage@k, k = 1, 5, 10, 15, 20, 30; paired McNemar and bootstrap (10,000 draws, seed 0 per comparison).
2. Generalisation: the 6,000 generated ICEWS18 questions (the pool, labels and grounding of that run) and the 600 paraphrased
   questions of the paraphrase experiment (`cache/multitq_para`, 439 valid; the lists are those of that pool with the
   stated-period extension; questions whose paraphrase the anchor patterns fail on keep their list), next to the same
   questions in the original wording.
3. Top-30 lists in the format of the other rerankers: `cache/<ds>/rerank/{kg,kgp}_{tear_window,hardwindow}_date_rule_v2_ground_exact_anydate_top30_ids.npy`.
   The reader is **not** run now. For the 6,000-question MultiTQ sample, the 1,200-question stronger-reader sample and the
   first 2,000 ICEWS18 questions the number of questions whose top-15 list changes is counted.

## Measures and decision rules

- Primary: LLM-free exact Hit@1 of `kg_tear_window_date` against `tear_window_date` on the all-mpnet test set, all
  questions and each of `after_first`, `before_last`, `before_after`, with the paired bootstrap interval. The rule is called
  supported on a type when the 95% interval of the difference lies above 0. If a type's interval does not lie above 0, the
  report says that the lookup is not supported on that type and describes the scope without it. The test is the same on the
  bge pool and on ICEWS18.
- Attribution: `kg_hardwindow_date` against `hardwindow_date` (the gain of the lookup alone) and `kg_tear_window_date` against
  `kg_hardwindow_date` (what ATC and TR add on top of the lookup), per type; `kg_hardwindow_date` against `tear_window_date`
  (the lookup against ATC and TR together).
- Coverage@k is reported for every type; where the lookup lowers coverage@15 of a type by more than 0.01 the report says so
  (the head displaces candidates from the 15 that the reader would see).
- Period variants: `kgp_` against `kg_`, per type; supported on `equal_multi` when the interval lies above 0.
- Paraphrases: the same measures on the 439 valid paraphrases, split by whether an anchor phrase is found; the loss against
  the original wording of the same questions is reported.
- Everything is written whatever the result, to `results/kg_group/` and the history document (`## 0.`); the preliminary
  test estimates above are listed as what was known beforehand, and the registered numbers are kept apart from them.

## Deviations

(none yet)

## Outcome (written 2026-12-14 09:14, after the runs; nothing above was changed)

Runs: `logs/run_kg_group.sh` (2026-12-14 08:50-09:13, CPU, nice, no LLM), `scripts/36_kg_group_eval.py`,
`scripts/37_kg_group_report.py`, `scripts/38_kg_group_residual.py`; all files in `results/kg_group/`
(`kg_group_report.md` is the full report). The twelve unchanged top-30 arrays and the test suite (188 tests, 8 of them new
for `tear/rerank/kgexec.py`) were not affected: the extension adds a module and new arrays only.

LLM-free exact Hit@1, `tear_window_date` -> `kg_tear_window_date` (paired; 95% bootstrap interval):

| pool | all | after_first | before_last | before_after | Multiple |
|---|---|---|---|---|---|
| all-mpnet-base-v2 (54,584) | 0.633 -> 0.775 (+0.142 [0.139, 0.145]) | 0.247 -> 0.733 (+0.486 [0.473, 0.499]) | 0.255 -> 0.758 (+0.503 [0.490, 0.516]) | 0.651 -> 0.790 (+0.139 [0.132, 0.146]) | 0.281 -> 0.675 |
| bge-base-en-v1.5 (54,584) | 0.682 -> 0.826 (+0.144 [0.141, 0.147]) | 0.239 -> 0.759 (+0.520) | 0.242 -> 0.778 (+0.536) | 0.712 -> 0.826 (+0.113) | 0.295 -> 0.715 |
| ICEWS18 generated (6,000) | 0.539 -> 0.756 (+0.217 [0.206, 0.228]) | 0.288 -> 0.827 (+0.539) | 0.256 -> 0.839 (+0.583) | 0.623 -> 0.801 (+0.178) | 0.314 -> 0.688 |

- Primary rule: every interval lies above 0, so the lookup is supported on `after_first`, `before_last` and `before_after`
  in all three pools. On the all-mpnet test set 7,998 questions gain and 271 lose (after_first 3,112 / 68, before_last
  3,197 / 55, before_after 1,689 / 148). `equal`, `equal_multi`, `first_last` and time answers are unchanged by construction.
- Preliminary estimate against registered result (all-mpnet): 0.774 / 0.731 / 0.754 / 0.790 / 0.672 against 0.775 / 0.733 /
  0.758 / 0.790 / 0.675 (all, after_first, before_last, before_after, Multiple); the estimate was seen before registration.
- Coverage@15 (all-mpnet): all 0.849 -> 0.920, after_first 0.584 -> 0.853, before_last 0.589 -> 0.871, before_after 0.916 ->
  0.953; bge all 0.886 -> 0.953; ICEWS18 0.855 -> 0.930. The lookup lowered coverage@15 of no type in any pool (smallest
  difference 0.000), so the 15-fact list of the reader loses nothing on average.
- Attribution (all-mpnet): the lookup alone on top of the hard window, `hardwindow_date` -> `kg_hardwindow_date`: after_first
  0.045 -> 0.732, before_last 0.047 -> 0.757, before_after 0.357 -> 0.605; ATC and TR on top of the lookup
  (`kg_hardwindow_date` -> `kg_tear_window_date`) add +0.001 [0.000, 0.002] on after_first, +0.002 on before_last and +0.185 on
  before_after (the questions with a date and no anchor, to which the lookup does not apply; ATC works there). The lookup
  alone against ATC and TR together (`tear_window_date` -> `kg_hardwindow_date`): after_first +0.485, before_last +0.501,
  before_after -0.046, all -0.025 (ATC and TR keep the unanchored types).
- Period variants (`kgp_` against `kg_`): all-mpnet `equal_multi` 0.399 -> 0.722 (+0.323 [0.307, 0.340]; 1,052 gains, 16
  losses), all 0.775 -> 0.794, Multiple 0.675 -> 0.741; bge 0.509 -> 0.752, ICEWS18 0.399 -> 0.852. Supported (interval
  above 0).
- Paraphrases (600; 439 valid), tear_window_date -> kg_tear_window_date: valid 0.185 -> 0.451 (+0.267 [0.226, 0.310]; 119
  gains, 2 losses); with an anchor phrase found in the paraphrase (387) 0.209 -> 0.512; with none (52) 0.000 -> 0.000
  (the patterns fail; the list is unchanged). Original wording of the same valid questions: 0.257 -> 0.595. With the
  period variants the valid paraphrases reach 0.579.
- Questions whose top-15 list changes (`kg_tear_window_date`, `kg_hardwindow_date`; `kgp_`): 6,000-question MultiTQ reader
  sample 1,924, 2,309 (2,452, 3,164); 1,200-question stronger-reader sample 379, 456 (486, 626); ICEWS18 first 2,000 of the
  reader order 586, 723 (827, 1,026); full test sets 13,490 / 16,164 (all-mpnet).
- Remaining errors (descriptive, `results/kg_group/multitq_orig_residual.csv`; not used for any choice): of the
  after_first questions 69% hit with a unique extreme-date fact, 4% with a tie; the misses are the gold answer in the valid
  window but not at the extreme date 10.3%, the gold answer not in the group of the reference event's relation and topic
  8.3%, a tied fact names the gold answer 4.6%, anchor date 1.3%, empty lookup 1.1%; before_last similar (8.6%, 7.4%, 5.0%,
  1.3%, 0.9%). 59% of before_after questions have no anchor (an explicit date) and are not touched.
- The reader was not run. The lists are saved in cache/<ds>/rerank/{kg,kgp}_{tear_window,hardwindow}_date_*_top30_ids.npy.
- Deviations: none in the runs. Added after the runs, outside the registered measures: the residual-error table and the
  comparison with the preliminary estimate. The paraphrase pool's base lists (`hardwindow_date`, `tear_window_date`, equal to
  the main lists because these questions state no date) were built with `scripts/05_rerank.py --date_window` before the first
  lookup run.
