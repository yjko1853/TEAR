# Registration: sensitivity to the remaining fixed parameters (review 4)

Written 2026-12-24 19:24, before any code for it and before any run with a changed value. Reason: the fourth simulated review notes
that the paper has a sensitivity analysis for k and lambda1/lambda2 (Supplementary Section S8) but none for lambda3,
lambda4 (DR penalties), theta (anchor-grounding cosine threshold) and N (pool size). This is a descriptive analysis:
the values used in the paper (lambda3 = lambda4 = 0.8, theta = 0.5, N = 1000) are not changed whatever it shows,
no value is selected on it, and every run is reported.

## Grid (one parameter at a time, the others at their paper values)

- lambda3 and lambda4: each in {0.5, 0.6, 0.7, 0.8, 0.9, 1.0}; also both together over the same values (1.0 = no penalty).
- theta: {0.3, 0.4, 0.5, 0.6, 0.7}, if the saved grounding output allows the threshold to be re-applied without
  re-encoding; otherwise re-encode the anchor phrases (sentence-transformers only, never with faiss in one process).
  Settings re-run downstream: TEAR+window (with grounding) and TEAR+GC+DR.
- N: {100, 200, 500, 1000}, by truncating the similarity-ordered pool of 1,000 (no new retrieval).
  Settings: TEAR+window and TEAR+GC+DR.

## Measures

LLM-free Hit@1 (exact, the paper's scoring) of TEAR+GC+DR (kgx0_tear_window_date_dr) on the 54,584 MultiTQ test questions,
overall and for Multiple / Single; for theta and N also TEAR+window. Paired difference to the paper's value with a
bootstrap 95% interval (10,000 draws, seed 0). Each run first checks that the paper's values reproduce the saved
lists (kgx0_tear_window_date_dr 0.8467, tear_window 0.5015) and stops otherwise.

## Reporting

A new last section of the supplement (so that no existing table is renumbered) with one table, and one clause in the
main-text limitations ("fixed a priori") giving the largest change. Written whatever the result.

## Log

- 2026-12-24 19:38: run with scripts/62_sensitivity_review4.py (2026-12-24 19:28-19:36, logs/sensitivity_review4.log); outputs in
  results/sensitivity_review4/ (summary.csv, paired.csv, theta_grounding.csv, report.md). Checks passed: the paper's
  settings reproduce the saved tear_window, tear_window_date, tear_window_date_dr and kgx0_tear_window_date_dr lists
  (Hit@1 0.5015, 0.8467); anchors.json keeps no cosine, so the 18,863 anchor phrases were re-encoded (all-mpnet-base-v2,
  CPU, child process without faiss) and the resolution at theta = 0.5 reproduces anchors.json for all of them. TEAR+GC+DR
  (paper 0.8467), difference in pp [95% CI]: lambda3 0.5-0.9 within +0.01, 1.0 -0.59 [-0.67, -0.52]; lambda4 0.5-0.8
  +0.00, 0.9 -0.12 [-0.15, -0.09], 1.0 -1.99 [-2.11, -1.87]; both 0.5-0.8 +0.00, 0.9 -0.11, 1.0 -2.48 [-2.62, -2.35]
  (= TEAR+GC without DR, 0.8219); theta 0.3-0.7 from +0.03 to -0.10 [-0.14, -0.07] (0.7); N 100 / 200 / 500 -0.06 /
  +0.01 / +0.03. TEAR+window (paper 0.5015): theta 0.3-0.7 from +0.03 to -0.04; N 100 / 200 / 500 -2.88 [-3.03, -2.72] /
  -1.61 / -0.55. No deviation from the grid or measures; paper values unchanged.
- 2026-12-24 19:42: written into the paper: new last Section S27 (Table S63; generator manuscript/derived/make_supp_sensitivity_review4.py), pointers in the supplement guide and S8, and one clause in the main-text limitations (largest change of TEAR+GC+DR within the stated ranges 0.0012, at lambda4 = 0.9). Paper values unchanged.
