# Registration: cross-encoder baselines (B3) and an 8-bit reader (Q8)

Registered 2026-12-23 23:04, after the user approved the downloads ("Download both") and before any code for these
experiments existed and before any of the three models was loaded. A third simulated review (2026-12-23, Major revision
6.5/10) asked for (i) a standard cross-encoder reranker on the full test set, in Table 4, and (ii) a reader that is not
4-bit quantised. Both are reported in the paper whatever they show. Later changes are listed as deviations with their
reason, before the affected results exist.

What is known beforehand: the results of B1 and B2 (`prereg_review_baselines.md`): the pointwise 7B LLM reranker reaches
0.303 LLM-free Hit@1 on the 1,200-question sample (TEAR+window 0.447, TEAR+GC+DR 0.815 on the same questions). Nothing
about the cross-encoders or the 8-bit reader on MultiTQ is known.

## B3. Cross-encoder rerankers (full test set)

Models (Hugging Face, downloaded 2026-12-23): `cross-encoder/ms-marco-MiniLM-L-6-v2` (MS MARCO passage reranker, the
usual default) and `BAAI/bge-reranker-base` (same family as the second retriever). Used as released, through
`sentence_transformers.CrossEncoder`, maximum length 128 tokens, no training, no tuning. The number of truncated pairs is
reported.

Pair: (question, fact). The question is the text every reader reads (`stage_query`, the original wording for
`multitq_orig`, as in B2); the fact is the sentence the reader sees (`cache/multitq_orig/sentences.txt`).

Settings, on all 54,584 MultiTQ test questions (`cache/multitq_orig`, all-mpnet-base-v2 pool of 1,000):

1. `ce_minilm_none`, `ce_bge_none`: the top K facts of the unreranked pool (cosine order, = `none`) are sorted by the
   cross-encoder score (ties: original rank); facts after K keep their places.
2. `ce_minilm_hwdate`, `ce_bge_hwdate`: the top K facts of `hardwindow_date` computed over the whole pool (valid facts of
   the window with stated periods and grounded anchors first, by cosine, then the others) are sorted by the
   cross-encoder score within the valid ones and within the others; valid facts stay before invalid ones. The
   `hardwindow_date` order over the pool must reproduce the saved `hardwindow_date` top-30 list exactly, else stop.

K = 100. Fixed rule for a smaller K, decided on speed alone: the throughput of each model is measured on 200 MultiTQ
development questions (`questions_dev.json`, pairs from its top-1000 pool) before any test pair is scored; if it implies
more than 4 hours for that model's test pairs, K is 50 for that model. The decision and the measured rate are logged
below before scoring.

Measures: LLM-free Hit@1 of the top-ranked fact (exact, answer read from the predicted slot, as every LLM-free value of
the paper; `tear.evaluation.hits.llmfree_rows`) and coverage@15 (`AnswerMasks`), overall, Single/Multiple, per question
type, entity/time answers. The evaluator first reproduces the stored values of `hardwindow_date` (0.398065 / 0.757438),
`kgx0_hardwindow_date` (0.787648) and `kgx0_tear_window_date_dr` (0.846750) and stops otherwise.

Comparisons (paired bootstrap 10,000 resamples, seed 0; McNemar): each B3 setting against `none`, `hardwindow_date`,
`tear_window` (TEAR+window, registered setting), `tear_window_date` (with the stated period), `kgx0_hardwindow_date`
(Hard window + GC) and `kgx0_tear_window_date_dr` (TEAR+GC+DR). No directional hypothesis.

Written whatever the result: two rows per model are not possible within the word limit, so Table 4 gets the two
`ce_bge_*` rows or the two best B3 rows (the better model by overall LLM-free Hit@1 of `*_none`), one sentence in
Section 4.5, and the full tables in Supplementary Section S25. If any B3 setting matches or exceeds TEAR+GC+DR, the
abstract says so. Costs are reported (pairs per question, seconds per question).

## Q8. The 7B reader with 8-bit weights

Model `mlx-community/Qwen2.5-7B-Instruct-8bit` (MLX), compared with the paper's `mlx-community/Qwen2.5-7B-Instruct-4bit`.
A 16-bit 7B model (about 15 GB) does not fit in the 16 GB of this machine, so 8-bit is the least-quantised 7B that runs.
Same prompts character for character, greedy decoding, 48 new tokens (the 7B budget of the paper), on the 1,200
questions of `cache/multitq_orig/sample_stronger_reader.json` (200 per type, a subset of the 6,000-question sample whose
4-bit answers exist).

Settings and prompts: `none` and `tear_window` with prompt v3 (top 15; `scripts/07_read_with_llm.py`), and
`kgx0_tear_window_date_dr` with the head prompt `heada` (the prompts saved in `results/dirrel_reader/prompts.json`).
Reading order: heada, tear_window, none.

Measure: Hit@1 of the first answer with the date cut (`scripts/46_kg_reader_report.py: score`, strict), on the sample
and re-weighted to the test distribution of question types.

- (Q8a, primary) the gain of `tear_window` over `none` with the 8-bit reader: hypothesis positive (95% interval above 0).
- (Q8b) the difference of gains, 8-bit minus 4-bit, on the same questions (bootstrap of the per-question difference of
  differences): no directional hypothesis; |difference| < 0.03 with an interval inside (-0.05, 0.05) is read as
  "quantisation does not change the gain".
- (Q8c) 8-bit minus 4-bit per setting (paired): no directional hypothesis.

Written whatever the result: one sentence in Section 4.8 or the limitations, the rows in Supplementary (a new table in
S20 or S24), and the limitation sentence "no unquantised ... reader was run" is rewritten to state what was run.

## Order

Downloads, this registration, code, B3 speed check on dev, B3 scoring (MPS), B3 evaluation (CPU), then Q8 (MLX; one
model in memory at a time), then scoring. Torch and faiss are never loaded in one process (no faiss is needed here).

## Log

- 2026-12-23 23:04 registered.
- 2026-12-23 23:08: code written (scripts/60_cross_encoder_baseline.py, scripts/61_reader_8bit.py, logs/run_review3_chain.sh, logs/run_reader_8bit.sh). Prep (23:05): hardwindow_date over the pool reproduces the saved top-30 list on every row; pairs to score (union of both settings) 6,794,583 at K = 100 and 3,484,730 at K = 50. Speed check on 200 dev questions (MPS, fp32, batch 256, raw logits): MiniLM 901 pairs/s -> 2.09 h at K = 100 -> **K = 100**; bge-reranker-base 223 pairs/s -> 8.45 h at K = 100 -> **K = 50** by the registered rule (4.34 h). No test pair has been scored. Scores are raw logits (no sigmoid, which would tie scores near 1); this does not change any order.
- 2026-12-24 07:36: B3 finished (scoring 23:08-07:21; MiniLM 7,423 s, bge 22,122 s; 0 truncated pairs). Sanity values reproduced. LLM-free Hit@1: ce_minilm_none 0.3603, ce_minilm_hwdate 0.5208, ce_bge_none 0.3346, ce_bge_hwdate 0.4678 (none 0.2762, hardwindow_date 0.3981, tear_window 0.5015, tear_window_date 0.6334, kgx0_tear_window_date_dr 0.8467). No B3 setting reaches TEAR+GC+DR, so the abstract is unchanged. Table 4 rows: MiniLM (higher *_none Hit@1, the registered rule). Written into main.tex (Table 4 rows + footnote f, Section 4.5), supplementary S25 (Table S61), the Korean version and the companion documents. Q8 started 07:21.
- 2026-12-24 12:31: Q8 finished (heada 07:27-08:50, tear_window v3 08:50-10:39, none v3 10:39-12:29; 5.4 s/question; scoring 12:29). Checks: 4-bit v3 on the 6,000 reproduces 0.309 and 0.386. 1,200 questions, Hit@1 with the date cut, 4-bit -> 8-bit: none 0.3083 -> 0.3317, tear_window 0.3742 -> 0.4008, kgx0_tear_window_date_dr (heada) 0.6917 -> 0.7025 (re-weighted 0.4044 -> 0.4345, 0.4650 -> 0.4912, 0.7377 -> 0.7464). (Q8a) 8-bit gain +0.0692 [0.0458, 0.0925], 146/63, p 1.4e-8 -> positive, as hypothesised. (Q8b) difference of gains 8-bit - 4-bit +0.0033 [-0.0142, 0.0208] -> "quantisation does not change the gain". (Q8c) none +0.0233 [0.0108, 0.0367] p 0.0007; tear_window +0.0267 [0.0108, 0.0417] p 0.001; DR heada +0.0108 [-0.0050, 0.0258] p 0.20. No deviation from the registration. Written into supplementary S20 (new subsection, Table tabS:reader8, generator manuscript/derived/make_supp_reader8bit.py) and the main-text limitation on readers.
- 2026-12-24 12:34: deviation in presentation only (after results): the Q8 rows are a new last Section S26 (Table S62) of the supplement instead of a table in S20 or S24, because a table inserted there renumbers every later table and the main text cites Supplementary Table S52 by number. Text, numbers and decisions unchanged.
