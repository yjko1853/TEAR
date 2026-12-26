# Registration: two added baselines (topic-entity subgraph, local LLM reranker)

Registered 2026-12-22 23:05 (file time), before any code for either baseline was written or run.

## Why

A pre-submission review of the manuscript asked for (i) a simple symbolic baseline that filters the KG by the topic
entity and takes the earliest or latest fact, and (ii) a learned reranker. No cross-encoder is available locally, and
no model will be downloaded for this; the learned reranker is therefore a pointwise reranker built from the local
Qwen2.5-7B-Instruct (4-bit) that the reader experiments already use. Neither baseline is tuned; every choice below is
fixed now.

## B1. Topic-entity subgraph (symbolic, LLM-free)

Settings `entsub_hardwindow_date` and `entsub_chrono_date`, on all 54,584 MultiTQ test questions (original wording,
anchors grounded), all-mpnet-base-v2.

1. Topic entity: the one TEAR uses (slot rules + NER, `tear/rerank/kgexec.py: resolve_inputs`). No gold annotation.
2. Candidates: every KG fact with the topic entity as subject or object, not the retrieved pool.
3. Order: cosine similarity between the question embedding (`cache/multitq_orig/q_emb.npy`) and the fact embedding
   (`fact_emb.npy`), the retriever's own score.
4. Window: the validity window of the `hardwindow_date` setting (grounded anchor dates and stated periods); violating
   facts are moved behind the valid ones, as in `tear/rerank/baselines.py: hardwindow_scores`.
5. `entsub_chrono_date` adds, for questions with a *first*/*last* cue, the date sort of the Chronological sort baseline:
   the 30 most similar valid facts sorted by date, ascending for *first* and descending for *last*
   (`chrono_direction`, `chrono_perm`, P = 30).
6. Questions whose topic entity is not resolved keep the `hardwindow_date` list of the retrieved pool (counted and
   reported).
7. Output: top-30 fact ids per question, evaluated exactly like the other lists (coverage@15; LLM-free Hit@1 reading
   the predicted answer slot, date cut to the unit asked for, exact match).

Comparisons (paired bootstrap, 10,000 resamples, seed 0; McNemar): each B1 setting against `hardwindow_date` (the same
filters on the pool), against `kgx0_hardwindow_date` (Hard window + GC) and against `kgx0_tear_window_date_dr`
(TEAR+GC+DR). Also by Single/Multiple, question type and answer type. No directional hypothesis.

## B2. Local LLM reranker (pointwise)

Setting `llmrr_none`, on the 1,200 questions of `cache/multitq_orig/sample_stronger_reader.json` (200 per type).

1. Input list: the top 20 of the unreranked list `none_rule_v2_ground` (facts 21–30 keep their places).
2. Model: Qwen2.5-7B-Instruct-4bit (MLX, local), chat template, one user message per (question, fact):
   `Question: {question}\nFact: {fact}\nDoes this fact contain the answer to the question and satisfy all of its time
   constraints? Answer Yes or No.` The fact is the verbalised sentence the reader sees for that fact. The question is
   the original wording (no grounding, no rewriting).
3. Score: logit("Yes") − logit("No") of the first generated token; the 20 facts are sorted by it, ties by the
   original rank. The shared prefix is cached and trimmed after each fact; this changes nothing in the scores.
4. Measures on the 1,200 questions (sample and re-weighted to the test distribution of types): LLM-free Hit@1 and
   coverage@15, compared with `none`, `tear_window` (TEAR+window) and `kgx0_tear_window_date_dr` (TEAR+GC+DR), paired
   as in B1. No directional hypothesis.
5. Runs after the reader stages of `prereg_dirrel_reader.md` have finished (one model in memory at a time).

## What will be written whatever the result

One row or sentence per baseline in the main text (Section 4.6 / Table 3 for B1, Section 4.6 text for B2) and a
supplementary table with all comparisons. If either baseline matches or exceeds TEAR+GC+DR, that is stated in the
abstract-level claims.

## Log

- 2026-12-22 23:05 registered.
- 2026-12-22 23:23: B2 code written (scripts/59_llm_reranker_baseline.py; run script logs/run_llm_reranker.sh). Before any model call it was dry-run on CPU with identity scores (the list equals none; Hit@1 0.2208 = none on the 1,200). The run script waits until the experiment 7 readers have finished, then runs check, score, evaluate.
- 2026-12-22 23:10–23:11: B1 built (scripts/58_entity_subgraph_baseline.py build, 68 s; logs/entity_subgraph_build.log). Checks passed: the window and cue direction computed for the subgraph equal build_features' window_date and chrono_dir on every pool candidate, and they reproduce the saved hardwindow_date list exactly. Fallback to hardwindow_date (topic not resolved): 1 question (quid 3027645, empty topic label).
- 2026-12-22 23:20–23:23: B1 evaluated (scripts/58 report, 145 s; results/entity_subgraph/). The evaluator first reproduced the stored LLM-free Hit@1 / coverage@15 of hardwindow_date (0.398065 / 0.757438), kgx0_hardwindow_date (0.787648 / 0.930346) and kgx0_tear_window_date_dr (0.846750). Results: entsub_hardwindow_date coverage@15 0.7834, Hit@1 0.4092 (Multiple 0.0541); entsub_chrono_date coverage@15 0.7515, Hit@1 0.3379 (Multiple 0.1155). Neither matches TEAR+GC+DR (0.8467).
- 2026-12-22 23:25: B1 choices the registration did not fix (also in results/entity_subgraph/README.md): (a) a topic with fewer than 30 facts (2,314 questions; 1,302 with fewer than 15) gets the rest of its 30 slots from the hardwindow_date list; coverage@15 counting subgraph facts only is reported too (0.7819 / 0.7500); (b) with fewer than 30 valid facts the date sort covers only the valid ones (1,435 cue questions; 2 with none); (c) equal cosines are ordered by fact id; (d) the topic is resolved by the entity test of resolve_inputs (label in the KG vocabulary) without its subject/object answer-slot condition, so timestamp-answer questions also use the subgraph; (e) tests use tear/evaluation/significance.py (McNemar exact below 25 discordant pairs, used once of 132; bootstrap draws chunked, so intervals can differ in the last digit from the scripts' own sig()). Paired comparisons were also run for coverage@15, besides Hit@1.
- 2026-12-23 04:31: deviation, recorded before any B2 accuracy was computed (scoring had reached 16 of 1,200 questions). The check
  (`results/llm_reranker/check.json`, 04:27) compared the cached-prefix scores with full-prompt scores on two questions:
  the largest difference is 0.094 in logit(Yes) - logit(No) (0.0625 on the second question), the size of one or two
  rounding steps of the model's 16-bit logits at values near 10, and two near-tied facts swap places in the first
  question (same order in the second). The sentence above that the cache "changes nothing in the scores" is therefore
  wrong at the level of rounding. The scores are kept as computed with the cache (neither path is more exact); the
  supplement states the difference. Rate: about 5 questions per minute, so the scoring ends about 08:30 awake time.
- 2026-12-23 04:31: experiment 7 finished at 04:26 (results/dirrel_reader/decisions.txt), and B2 started automatically at 04:26:56.
- 2026-12-23 04:31: correction to the line above: the check does not record which facts swap places; a swap can
  only involve facts whose cached scores lie within 0.19 (twice the largest difference) of each other. In both check
  questions the top fact leads the second by more than that (1.39 in the first), so the top-ranked fact is the same.
- 2026-12-23 08:28: B2 finished (scoring 04:27–08:18, 11.5 s per question; evaluate 08:18). On the 1,200 questions, `llmrr_none` Hit@1 0.3025 (re-weighted 0.4019), coverage@15 0.5167 (0.6246); `none` 0.2208 (0.3071), `tear_window` 0.4467 (0.5144), `kgx0_tear_window_date_dr` 0.8150 (0.8535). Paired Hit@1: against none +0.082 [0.060, 0.103], 144/46; against TEAR+window −0.144 [−0.172, −0.118], 65/238; against TEAR+GC+DR −0.513 [−0.543, −0.483], 17/632. The LLM changes the top-ranked fact on 946 of 1,200 questions. Gains are on equal and before/after questions; first/last questions with a cue stay near none (after_first 0.03, before_last 0.06). The baseline does not match TEAR+GC+DR, so the abstract-level claims are unchanged; one sentence goes in Section 4.5 and the full table in Supplementary Section S25. Re-weighted values were rechecked from by_type.csv.
