# Frozen final system on held-out MultiTQ train questions (review 11)

Registration: `results/prereg_review11_train_heldout.md` (2026-12-26 02:02, before any train question was sampled; one
deviation, computational only). Code: `scripts/75_train_heldout.py`, driver `logs/run_train_heldout.sh` (ran 02:02-02:57).
The same script reproduced all eight saved test lists exactly before scoring; the test values below come from that run.

Sample: 20,000 of the 386,787 train questions, drawn per (qtype, answer_type) cell in proportion to the test composition
(seed 20261226; `sample_info.json`); none has the text of a test question. The train split was never read for any TEAR rule,
parameter or prompt. Train and test come from the same generator, so this checks the test-referenced design, not template
dependence.

## LLM-free exact Hit@1 of the top-ranked fact (95% bootstrap interval for train)

| list | train (n = 20,000) | test (n = 54,584) | train - test [95% CI] |
|---|---|---|---|
| none | 0.332 [0.326, 0.339] | 0.276 | +0.056 [+0.049, +0.064] |
| TEAR+window (`tear_window`) | 0.531 [0.524, 0.538] | 0.502 | +0.030 [+0.022, +0.038] |
| Hard window + date (`hardwindow_date`) | 0.468 | 0.398 | +0.070 |
| TEAR+window + date (`tear_window_date`) | 0.643 [0.637, 0.650] | 0.633 | +0.010 [+0.002, +0.017] |
| TEAR+GC (`kgx0_tear_window_date`) | 0.777 [0.771, 0.783] | 0.822 | -0.045 [-0.052, -0.038] |
| + DR (`tear_window_date_dr`, no GC) | 0.719 | 0.703 | +0.016 |
| TEAR+GC+DR, DR in the pool only (`kgx0_tear_window_date_dr`) | 0.802 [0.796, 0.807] | 0.847 | -0.045 [-0.051, -0.039] |
| **TEAR+GC+DR, final (`kgxc_tear_window_date_dr`)** | **0.824 [0.819, 0.830]** | **0.866** | **-0.042 [-0.048, -0.036]** |

By question label (final list): Single 0.865 [0.859, 0.870] vs 0.914 (-0.049 [-0.055, -0.043]); Multiple 0.725 [0.714,
0.736] vs 0.750 (-0.025 [-0.039, -0.012]). By answer type: entity 0.793 vs 0.841, time 0.902 vs 0.930. Coverage@15 of the final
list: 0.947 vs 0.954 (-0.008 [-0.011, -0.004]); the unreranked pool covers more on train (0.694 vs 0.608).

## Gains (paired within each split)

| comparison | train [95% CI] | test | train - test [95% CI] |
|---|---|---|---|
| final - none | +0.492 [+0.485, +0.499] | +0.590 | -0.098 [-0.107, -0.090] |
| final - TEAR+window + date | +0.181 [+0.176, +0.187] | +0.233 | -0.052 [-0.059, -0.045] |
| TEAR+GC - TEAR+window + date (group completion) | +0.134 [+0.129, +0.140] | +0.189 | -0.055 [-0.061, -0.048] |
| final - TEAR+GC (DR and its cues) | +0.047 [+0.044, +0.051] | +0.045 | +0.003 [-0.001, +0.007] |
| final - DR in the pool only (cues in GC) | +0.023 [+0.021, +0.025] | +0.020 | +0.003 [+0.001, +0.005] |
| TEAR+window - none | +0.199 [+0.193, +0.205] | +0.225 | -0.027 [-0.034, -0.020] |

On train each registered comparison over all questions is positive with McNemar p < 1e-90 (final vs none: 10,147 questions
gained, 306 lost); group completion leaves time-answer questions unchanged and the cues in GC leave Multiple and time-answer
questions unchanged, as on test.

## Reading (fixed in the registration)

The interval of train - test for the final list lies below 0, so the difference is reported as the estimated inflation of the
test value: 0.824 on held-out train questions against 0.866 on test, 0.042 lower. The gain over no reranking is 0.098 smaller
(0.492 against 0.590). The loss enters with group completion; the penalty steps (TEAR+window + date) and DR with its cues give
the same or larger values on train.

## Descriptive, not registered (`branch_descriptive.csv`)

Where the final list loses, by the branch of group completion that fires (share of questions; final Hit@1 test -> train):
grounded anchor (30.5% / 26.1%) 0.772 -> 0.783; anchor with period 0.897 -> 0.896; stated period without cue, e1 (20.6% /
19.4%) 0.958 -> 0.916; explicit before/after date, e2 (11.5% / 13.9%) 0.920 -> 0.801; no branch (30.9% / 34.5%) 0.887 -> 0.815.
The anchor lookup, whose design looked at test errors, holds; the losses sit in the date branches and in questions where
group completion does not fire, where the lists before group completion are lower on train as well (e2: 0.809 -> 0.705).
Train questions are longer (13.5 against 11.4 words on average; before/after questions 12.1 against 10.1), as the frozen
generator notes also record (`tear/data/qgen/freeze.py`), so part of the gap is a difference of wording between the splits
rather than of design.

Files: `summary.csv` (every setting x metric x group: train with interval, test, train - test with interval), `gains.csv`,
`pairs.csv` (paired tests within each split), `{train,test}_llmfree.csv`, `{train,test}_per_question.csv`,
`branch_descriptive.csv`, `sample_info.json`, `multitq_orig_train_anchor_resolution.csv` (anchor grounding of the sample:
6,262 anchored questions). Lists: `cache/multitq_orig/rerank_train/<setting>_rule_v2_ground_exact_anydate_top30_ids.npy`.
