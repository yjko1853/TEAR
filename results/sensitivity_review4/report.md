# Sensitivity to lambda3, lambda4, theta and N (review 4)

Registration: `results/prereg_review4_sensitivity.md` (written 2026-12-24 19:24). Script: `scripts/62_sensitivity_review4.py`,
run 2026-12-24 19:28-19:36 (log `logs/sensitivity_review4.log`). Descriptive analysis: the paper's values (lambda3 = lambda4
= 0.8, theta = 0.5, N = 1000) are not changed, nothing is selected, every run is listed below and in `summary.csv` /
`paired.csv`.

Setup: 54,584 MultiTQ test questions (multitq_orig), LLM-free exact Hit@1 of the top-1 fact. Paired difference to the
paper's value on the same questions, bootstrap 95% interval (10,000 draws, seed 0), gained / lost questions.

## Checks before the grid

- The paper's settings reproduce the saved lists `tear_window`, `tear_window_date`, `tear_window_date_dr` and
  `kgx0_tear_window_date_dr` row for row, with Hit@1 0.50150 (TEAR+window) and 0.84675 (TEAR+GC+DR).
- `anchors.json` keeps no cosine, so the 18,863 anchor phrases were re-encoded (all-mpnet-base-v2, CPU, batch 64, as
  `scripts/14_ground_anchors.py`; child process with torch only, the parent loads neither torch nor faiss). The
  resolution at theta = 0.5 reproduces `anchors.json` for all 18,863 anchored questions.
- Every paper-value row of the grid (lambda = 0.8, theta = 0.5, N = 1000) gives the paper's list row for row.
- Group completion is re-run only for questions whose input (top-30 list or anchor record) differs from the paper's; the
  reuse was spot-checked on 500 unchanged rows. lambda3 = lambda4 = 1.0 (no DR penalty) gives, question by question, the
  hits of the saved TEAR+GC list `kgx0_tear_window_date` (0.8219), as it should.

## Results (Hit@1; difference to the paper value in percentage points, 95% CI)

TEAR+GC+DR, paper value 0.8467:

| value | lambda3 (lambda4 = 0.8) | lambda4 (lambda3 = 0.8) | both |
|---|---|---|---|
| 0.5 | 0.8467, 0.00 | 0.8468, +0.00 [-0.01, +0.01] | 0.8468, +0.00 [-0.01, +0.01] |
| 0.6 | 0.8467, 0.00 | 0.8468, +0.00 [-0.01, +0.01] | 0.8468, +0.00 [-0.01, +0.01] |
| 0.7 | 0.8467, 0.00 | 0.8468, +0.00 [-0.01, +0.01] | 0.8468, +0.00 [-0.01, +0.01] |
| 0.8 (paper) | 0.8467 | 0.8467 | 0.8467 |
| 0.9 | 0.8468, +0.01 [0.00, +0.01] | 0.8456, -0.12 [-0.15, -0.09] | 0.8456, -0.11 [-0.14, -0.08] |
| 1.0 (no penalty) | 0.8408, -0.59 [-0.67, -0.52] | 0.8269, -1.99 [-2.11, -1.87] | 0.8219, -2.48 [-2.62, -2.35] |

theta (anchor-grounding threshold):

| theta | resolved (by embedding) | records changed | TEAR+window (0.5015) | TEAR+GC+DR (0.8467) |
|---|---|---|---|---|
| 0.3 | 18,782 (3,351) | 153 | 0.5018, +0.03 [+0.01, +0.05] | 0.8469, +0.02 [-0.01, +0.04] |
| 0.4 | 18,703 (3,272) | 74 | 0.5017, +0.02 [+0.01, +0.03] | 0.8470, +0.03 [+0.01, +0.05] |
| 0.5 (paper) | 18,629 (3,198) | 0 | 0.5015 | 0.8467 |
| 0.6 | 18,535 (3,104) | 94 | 0.5014, -0.01 [-0.02, +0.01] | 0.8467, -0.00 [-0.02, +0.01] |
| 0.7 | 18,352 (2,921) | 277 | 0.5011, -0.04 [-0.07, -0.02] | 0.8457, -0.10 [-0.14, -0.07] |

N (similarity-ordered pool of 1,000 truncated; features rebuilt on the truncated pool):

| N | TEAR+window (0.5015) | TEAR+GC+DR (0.8467) |
|---|---|---|
| 100 | 0.4727, -2.88 [-3.03, -2.72] | 0.8462, -0.06 [-0.11, -0.00] |
| 200 | 0.4854, -1.61 [-1.73, -1.50] | 0.8469, +0.01 [-0.03, +0.05] |
| 500 | 0.4960, -0.55 [-0.62, -0.48] | 0.8470, +0.03 [-0.00, +0.06] |
| 1000 (paper) | 0.5015 | 0.8467 |

Multiple / Single Hit@1 per run: `summary.csv`. Gained / lost and McNemar p: `paired.csv`.

## Largest absolute change per parameter

- lambda3: -0.59 pp at 1.0 (the direction penalty switched off); over 0.5-0.9 at most +0.01 pp.
- lambda4: -1.99 pp at 1.0 (the relation-cue penalty switched off); over 0.5-0.9 at most -0.12 pp (0.9).
- both together: -2.48 pp at 1.0 (= TEAR+GC without DR); over 0.5-0.9 at most -0.11 pp (0.9).
- theta: TEAR+GC+DR -0.10 pp (0.7), TEAR+window -0.04 pp (0.7).
- N: TEAR+GC+DR -0.06 pp (100); TEAR+window -2.88 pp (100).

Reading: any penalty value from 0.5 to 0.9 gives TEAR+GC+DR within 0.12 pp of the paper's value; the loss appears only when
a penalty is removed (1.0). theta changes at most 277 anchor records and Hit@1 by at most 0.10 pp. A smaller pool lowers
TEAR+window, which can only reorder the pool, while TEAR+GC+DR, whose group completion fetches facts from the KG, stays
within 0.06 pp down to N = 100. For lambda3 in 0.5-0.7 no question's top-1 fact changes (0 gained, 0 lost).

## Deviations from the registration

None in the grid, the measures or the statistics. Re-encoding the anchor phrases was needed (the case the registration
names). Additions beyond the registration: McNemar p, the number of changed top-1 facts, the grounding counts per theta
(`theta_grounding.csv`) and the per-question hits (`per_question_hits.npz`).

## Files

`summary.csv`, `paired.csv`, `theta_grounding.csv`, `per_question_hits.npz`, `anchor_phrase_emb.npy` +
`anchor_phrase_keys.json` (re-encoded anchor phrases), this report.
