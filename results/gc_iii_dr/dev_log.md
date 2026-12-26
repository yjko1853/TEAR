# Dev log: relation cues of DR in the date supplement of group completion (`gcr`, later named `kgxc`)

Written 2026-12-25 15:32 KST (time from `date`; file time 15:32:08), after the devx run (results 15:30) and before the devy run (results 15:32:37) and any test list.

## Known beforehand
- Post hoc test aggregate (scripts/65b_review9_gc_case_detail.py, review 9): branch e2 (explicit before / after date, no cue,
  no grounded anchor, entity answer) fires for 6,289 test questions; there TEAR+GC+DR answers 0.837 against 0.876 without group
  completion. The direction of this follow-up comes from that test aggregate, so its test result is not blind.
- No test question was read; the design below used the MultiTQ dev sample `devx` (7,200 questions) only.

## Design run (devx; scripts/68_gc_iii_dr_dev.py --split devx; results/gc_iii_dr/multitq_orig_devx_*.csv)
The variant code reproduces `kgx0_tear_window_date_dr` exactly with the factor off.

| list | all | e1 (999) | e2 (566) | gained / lost vs base |
|---|---|---|---|---|
| base `kgx0_tear_window_date_dr` | 0.8533 | 0.8989 | 0.8039 | |
| r2 (cues in e2 head) | 0.8611 | 0.8989 | 0.9028 | 58 / 2 |
| r12 (cues in e1 and e2 heads) | 0.8699 | 0.9620 | 0.9028 | 126 / 7 |
| r12, lambda 0.5 | 0.8699 | 0.9610 | 0.9046 | 127 / 8 |
| no group completion (`tear_window_date_dr`) | 0.6632 | 0.8308 | 0.8516 | |

## Design fixed (before the held-out check)
Adopted: **r12 with lambda4 = 0.8** (the value of every TEAR penalty; 0.5 is not better, so nothing is tuned). Principle: the
date supplement orders its facts by question-fact similarity, and it now multiplies that similarity by the relation-cue factor of
DR, as the pool scores already are; nothing else changes (same facts, same head size 15, same branches).
Next: run once on `devy` (6,001 dev questions in the test composition, not used for any design here), then register, then test.
