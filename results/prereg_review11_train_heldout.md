# Registration: the frozen final system on held-out MultiTQ train questions (review 11, CRITICAL 2)

Registered 2026-12-26 02:02 (KST, from `date`) by a worker of the manuscript session (`tear-final-review`), after the code check on the
test split below and before any train question was sampled, encoded, labelled or scored. The result is reported whatever it
shows; later changes are listed under Deviations with their reason. Approval: standing instruction of the author to apply the
mock reviews without asking ("실험 끝나면 그거까지 반영해서 알아서 논문 수정해줘", 2026-12); the 11th mock review asked for a
run of the frozen system on the MultiTQ train split, which no design step used.

## Why

TEAR's rules were written partly from test errors (the text of ATC and TR on about 100 test questions; the gaps that GC and DR
close were seen in test errors) and its extensions were designed on dev questions (`questions_devx.json`, held-out check on
`questions_devy.json`). The test values are therefore not blind (manuscript Section 4.9, Limitations). The MultiTQ train split
(386,787 questions, `external/MultiTQ_hf/train.json`) was never read for a TEAR rule, parameter, threshold, cue list or prompt.
Running the frozen system once on it tests whether the test accuracy depends on the test-referenced design.

What touched the train split before (checked in TEAR_작업_히스토리.md, results/prereg_*.md and every script):
- `scripts/17_generate_questions.py extract` and `tear/data/qgen/freeze.py`: the ICEWS18 question generator's templates were
  frozen from MultiTQ train + dev questions and demonyms mined from train questions. This concerns only the generated ICEWS18
  questions, not any TEAR component.
- TimeR4's fine-tuned retriever was trained by its authors on train; TEAR uses it only as a reference (its released lists and
  predictions), never as its retriever.
- No TEAR script reads `train.json` (grep over scripts/, tear/, logs/).

Limit stated in advance: MultiTQ's train and test questions come from the same templates and the same KG, so this check
addresses design on test questions, not dependence on the templates; paraphrases, TimelineKGQA and TimeQuestions address
the latter.

## Sample

20,000 train questions drawn per (qtype, answer_type) cell in proportion to the test composition (the rule of
`scripts/55_dirrel_devy_sample.py`; `random.Random(20261226)`, pool per cell sorted by quid):
after_first/entity 2,296, before_after/entity 4,057, before_last/entity 2,289, equal/entity 4,136, equal/time 2,207,
equal_multi/entity 1,175, first_last/entity 227, first_last/time 3,613. Size chosen from the measured costs of the main
pipeline (question encoding 1,606 s and NER 1,018 s for 54,584 questions on CPU; group completion about 6 min): 20,000 runs in
about 30 to 40 minutes and gives a 95% interval of about +-0.005 on a Hit@1 near 0.87; the whole split would take six to
seven hours on this machine. Question texts identical to a test question are counted (`results/train_heldout/sample_info.json`)
and kept, since no component learns from questions.

## Code (frozen; SHA-256)

    35cdfcef289c00c23a09591ce02073ab0d09669121345b0f3ef5273f85e17267  scripts/75_train_heldout.py
    34eb796d3f42fca892ba56029f79db9cf95a7fb8b4cd2f450c26ba5f75b164e5  logs/run_train_heldout.sh
    a3190b1462e3b86f93ca51a295709733624377e2aa61e115919ad1134bb47096  scripts/03_search.py
    e41ee214fce6483fc4987363097747eba18f3d17dc9f9bebfe9240a96e5b606e  scripts/04_label_slots.py
    850ee5b29af8952f7a93b4fd3c048b6cb70fd858f76a657336adab6600031167  scripts/14_ground_anchors.py
    aa8959c225348d159b17c63fba7601c9fe6b2f0a6fddd26dc25cb9d1a2bb0343  scripts/56_dirrel_eval.py
    d1ea3c44b799e6781fbabe9b9dc62a3994f7508ee4ad0a61b6723c6616e8577c  tear/rerank/core.py
    64a27f1e3c7fcc16fbcb100766df6799175da15e958b23192b04c7bf8e739ba2  tear/rerank/features.py
    ba9a7db2fd68857c289c81cd62156d92fbf7cc4b509259363b8e7f3fe3761d0f  tear/rerank/dirrel.py
    edfe867936129073e1100dc97226b7ece65d1ec2d1896b4ba808abe6bc149815  tear/rerank/kgx.py
    be8569ca231084c20ac46ef2c066a70f7a3d795f82724f96caef256074436a4d  tear/rerank/kgxc.py
    dcc166acfda6830a2f0c387be73b349a367af6c71a6421d0c0328e75c08f1fc3  tear/rerank/kgexec.py
    a13aad300e29606ea53cdd8231d2a9bd8b7a944853531408e2dac891c5675233  tear/temporal.py
    009b35ad646a978dc63f53bc4c92edf2a3edb43e8145d7d229d607d100faf812  tear/labeling/rules.py
    6fe175196564b309c12889e3cbd6a76b7371b3636f4765517df4b68d0cd36b32  tear/labeling/anchor.py
    81f19903c1c6c261669c9b272b3e5022fa91eeba75ae120fdce1ffe4372f5239  tear/evaluation/hits.py
    451d468e9f6ba569c28f2c7206a4e7a6b0258e1b176e18df3338a2f792466a5e  tear/data/candidates.py
    4e70f55c64a05e9c247a175e6e3100e1ddede61583ef1e10a0e39a0a10a795b6  tear/data/multitq.py
    f7adfc64c01ce6d2a3985a1864114bc2e7367f5c8e4da126367fca645127ba1a  tear/text.py

The pipeline steps are those of `logs/build_dirrel_devy.sh` on another question file (`logs/run_train_heldout.sh`): exact
top-1000 search with all-mpnet-base-v2 on CPU (`scripts/03_search.py --engine numpy`), NER topic fallback and rule-v2 labels
(`scripts/04_label_slots.py`), anchor grounding (`scripts/14_ground_anchors.py`, tau 0.5), then `scripts/75_train_heldout.py`.
All files are new (suffix `_train` in `cache/multitq_orig/`, lists in `cache/multitq_orig/rerank_train/`); no existing file is
changed (`results/multitq_orig_anchor_resolution.csv`, which step 14 rewrites, is kept and restored as in the devy driver).

Code check before registration (2026-12-26, test split, `scripts/75_train_heldout.py eval --split test`): every one of the eight
lists below reproduces the saved test array (`cache/multitq_orig/rerank/<setting>_rule_v2_ground_exact_anydate_top30_ids.npy`)
exactly; the run stops otherwise. The test values used in the comparison are those of this run.

## Settings

Tag `rule_v2_ground_exact_anydate`, the paper's flags (rule-v2 labels, date parser v2, exact ATC, anchor grounding, equal
window; stated period for `_date`; lambda1 = lambda2 = lambda3 = lambda4 = 0.8):
`none`, `tear_window` (TEAR+window), `hardwindow_date`, `tear_window_date`, `kgx0_tear_window_date` (TEAR+GC),
`tear_window_date_dr`, `kgx0_tear_window_date_dr` (DR in the pool only) and `kgxc_tear_window_date_dr` (TEAR+GC+DR, final).

## Metrics and tests

- LLM-free exact Hit@1 of the top-ranked fact (`tear.evaluation.hits.llmfree_rows`), overall and by qlabel, answer_type and
  qtype; coverage@15 (a normalised gold answer string in an element of a top-15 fact, the rule of scripts/69).
- Paired differences within each split (bootstrap 95% interval, 10,000 draws, seed 0; McNemar), groups all, qlabel and
  answer_type: final vs none, final vs tear_window_date, final vs TEAR+GC, TEAR+window vs none, TEAR+GC vs tear_window_date,
  final vs DR in the pool only.
- Train vs test: for every setting and group, train value with its bootstrap interval, test value, and train - test with an
  interval from independent bootstraps of both splits (10,000 draws, seed 0); the same for the gains (difference of the paired
  per-question differences).

## Reading fixed in advance

Primary quantity: train Hit@1 of `kgxc_tear_window_date_dr` and train - test. If the interval of train - test covers 0 or lies
above it, the test-referenced design shows no sign of inflating the test value. If it lies below 0, the difference is reported
as the estimated inflation, in the abstract and the limitations if the manuscript session so decides. The same reading holds
for the gain of the final system over none and over `tear_window_date`. Nothing is tuned or changed after the train values are
seen.

## Deviations

- 2026-12-26 02:33, before any train question was scored (the train pipeline was at the NER step): the first test-split run of
  `scripts/75_train_heldout.py eval --split test` (started 01:5x) reproduced all eight saved test lists, but its scoring step
  was too slow, because every access of the `facts.npz` archive decompresses the array again (1.8 ms per access). It was
  stopped before writing any file, and the script now loads the five arrays into memory once (`Fk = {k: Fk[k] ...}`); the
  values are the same arrays, so no result can change. New SHA-256 of `scripts/75_train_heldout.py`:
  f5a109643d2f9f9d484c9870fecb5cbfdddde0c3baa21c6bfb3fbfe52c1e260c. The test-split check now runs inside
  `logs/run_train_heldout.sh` (step 5, before the train scores), and the train lists are scored only if it passes.

## Outcome (2026-12-26 02:57, run once; `results/train_heldout/README.md`)

- Final list `kgxc_tear_window_date_dr`: train Hit@1 0.824 [0.819, 0.830] (n = 20,000) against test 0.866; train - test
  -0.042 [-0.048, -0.036]. By the reading fixed above this is reported as the estimated inflation of the test value.
  Single 0.865 vs 0.914 (-0.049 [-0.055, -0.043]); Multiple 0.725 vs 0.750 (-0.025 [-0.039, -0.012]).
- Gains on train (all positive, McNemar p < 1e-90): final - none +0.492 [0.485, 0.499] (test +0.590; difference -0.098
  [-0.107, -0.090]); final - tear_window_date +0.181 (test +0.233); group completion +0.134 (test +0.189; -0.055
  [-0.061, -0.048]); DR and its cues +0.047 (test +0.045; +0.003 [-0.001, +0.007]); TEAR+window - none +0.199 (test +0.225).
- Other lists, train vs test: none 0.332 vs 0.276; TEAR+window 0.531 vs 0.502; tear_window_date 0.643 vs 0.633; TEAR+GC
  0.777 vs 0.822; DR in the pool only 0.802 vs 0.847. Coverage@15 of the final list 0.947 vs 0.954.
- Descriptive, not registered (`branch_descriptive.csv`): the grounded-anchor branch of group completion holds (0.772 test,
  0.783 train); the losses are in the date branches (e2 0.920 -> 0.801, e1 0.958 -> 0.916) and in questions without a branch
  (0.887 -> 0.815), where the lists before group completion are lower on train too. Train questions are longer (13.5 vs 11.4
  words), so part of the gap is a wording difference between the splits.
