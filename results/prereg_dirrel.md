# Pre-registration: role-direction and relation-cue penalties (post-hoc extension `dr`)

Registered 2026-12-20 22:19, after the held-out dev check and before any `*_dr` list existed for a test question. **Post-hoc extension, not part of the pre-registered main setting.** It is reported
next to TEAR+GC (`kgx0_tear_window_date`, `prereg_kgx.md`), whose lists and result files are not touched. The manuscript is not
changed by this note. Later changes are listed as deviations with their reason.

## Why it exists, and what was known beforehand

The user asked for ways to raise the score. The weakest part of TEAR+GC is the date-answer question (29.1% of the test set;
LLM-free Hit@1 0.861 with all-mpnet, 0.894 with bge, against 0.94-0.97 reported by the top systems). Known before the design:

- Test values of TEAR+GC (`results/kg_group/kgx_multitq_*_llmfree.csv`): all-mpnet 0.822 overall, time 0.861 (equal/time 0.859,
  first_last/time 0.862); bge 0.847, time 0.894. These are aggregate values from earlier registered runs; no test question was
  inspected for this extension.
- The error analysis behind the design used **only MultiTQ dev questions** (`results/time_err_dev/`): of 274 wrong date answers
  among 2,168 dev questions, none read the wrong unit, 84% have the gold-dated fact in the top 15, and most wrong top-ranked facts
  are the right two entities with the roles reversed or an event of another kind between them. The `kgx` note had already listed
  the reversed roles as a cause it could not address.
- The size of any effect on the test set is not known.

## Rules (tear/rerank/dirrel.py; one sentence of principle each)

Both act as the other TEAR penalties do (score x 0.8, the value of lambda1 and lambda2; not tuned), on top of `tear_window_date`,
before group completion; nothing else changes.

- **D, role direction (date-answer questions).** The entity a question names first in its main clause is the actor, the KG
  subject, unless the clause is passive ("was X investigated by Y"); a candidate whose subject and object are named the other way
  round is penalised. No decision unless the clause names both of the candidate's entities as separate participants (an entity
  named only as a modifier, "the Japanese Ministry of Finance", "the citizens of Mauritania", is not one).
  This is ATC for questions that have no entity answer slot: the question's own wording fixes which entity fills which slot.
- **C, relation cues (all questions).** A word in the main clause that names a kind of event (an intention, an optimistic or a
  negative comment, a visit or hosting one, an appeal, criticism, an accusation, praise, a threat, a negotiation, conventional or
  unconventional force, a telephone call, a consultation, a signing, an investigation, an arrest, a statement) restricts the
  relation to the ICEWS relations whose name says the same (`CUES`, 19 entries read off the relation names); a candidate whose
  relation fits none of them is penalised. Without an intention word, a negotiation is "Engage in negotiation" rather than
  "Express intent to meet or negotiate".

## Design procedure and dev results

Design sample: the 7,200 dev questions of `prereg_kgx.md` (`questions_devx.json`). The cue list and the direction parser were
written by reading dev errors and dev losses; two versions of the cue list were compared (v1 penalised every "Express intent"
relation when the question has no intention word; dropped because alone it misfired on paraphrases such as "an interest in
cooperation", 57 of its 64 dev losses). Gold consistency (dev, no reranker): among dev date questions whose gold-dated facts name
both clause entities (1,793), the direction rule calls every such fact reversed in 8 (0.4%); each cue allows a gold-consistent
relation in 92-100% of the dev questions where it fires (most above 98%).

LLM-free exact Hit@1, dev (`scripts/56_dirrel_eval.py --split devx`, `results/dirrel/multitq_orig_devx_*.csv`):

| list | all | time | entity | gained / lost vs TEAR+GC |
|---|---|---|---|---|
| TEAR+GC `kgx0_tear_window_date` | 0.820 | 0.874 | 0.797 | |
| + D + C `kgx0_tear_window_date_dr` | 0.853 | 0.948 | 0.813 | 254 / 12 |
| + D + C + R1 `kgx_tear_window_date_dr` | 0.864 | 0.948 | 0.828 | 334 / 16 |

Re-weighted to the test composition (qtype x answer type): 0.835 -> 0.860. Lambda 0.9 instead of 0.8 gives 0.859 (not used).

Held-out checks, not used for design:

- ICEWS18 dev, 1,200 generated questions with other templates (`--split dev`, `results/dirrel/icews18_dev_*.csv`):
  0.844 -> 0.856 (+0.012, 95% CI 0.004-0.019, 18 gained / 4 lost); time 0.872 -> 0.913.
- MultiTQ dev, 6,001 new questions not in the design sample, drawn in the test composition (`scripts/55_dirrel_devy_sample.py`,
  `logs/build_dirrel_devy.sh`, `--split devy`, `results/dirrel/multitq_orig_devy_*.csv`; built and run once, after the design was
  fixed): TEAR+GC 0.832 -> 0.854 (+0.022, 95% CI 0.018-0.026, 142 gained / 9 lost); time 0.871 -> 0.936 (120 / 5), entity
  0.817 -> 0.821 (22 / 4); with R1 0.842 -> 0.864. The design sample's re-weighted gain was +0.025.

## Runs (CPU, no LLM, no API, no download; `logs/run_dirrel.sh`, nice)

`scripts/56_dirrel_eval.py <dataset>` on the test questions of multitq_orig (all-mpnet pool, 54,584), multitq_bge (bge pool,
54,584), icews18 (6,000 generated) and multitq_para (600 paraphrased). Each run first checks that the features reproduce the saved
`tear_window_date` and that group completion reproduces the saved `kgx0_tear_window_date` / `kgx_tear_window_date`, and stops
otherwise. New files only: `cache/<ds>/rerank/{tear_window_date_dr,kgx0_tear_window_date_dr,kgx_tear_window_date_dr}_rule_v2_ground_exact_anydate_top30_ids.npy`
and `results/dirrel/<ds>_test_*.csv`.

## Hypotheses and decision rule

- **H1 (primary).** MultiTQ test, all-mpnet pool: `kgx0_tear_window_date_dr` has a higher LLM-free exact Hit@1 than
  `kgx0_tear_window_date` (paired bootstrap 95% CI above 0 and McNemar p < 0.05).
- **H2.** The same with the bge pool.
- **H3.** In both pools the gain on date-answer questions is above 0 (same test).
- Reported without a hypothesis: entity answers, each qtype, ICEWS18, paraphrased questions (the cues are words, so a paraphrase
  can miss or trigger them; a loss there is reported as a limitation), and the R1 variant `kgx_tear_window_date_dr`.
- If H1 fails, the extension is reported as not confirmed and the manuscript keeps TEAR+GC as the main LLM-free setting.

## Results (test run 2026-12-20 22:19-22:27, `logs/run_dirrel.sh`; appended after the run, nothing above changed)

All four runs reproduced the saved `tear_window_date`, `kgx0_tear_window_date` and `kgx_tear_window_date` lists before writing
the new ones. LLM-free exact Hit@1 (`results/dirrel/<ds>_test_{llmfree,pairs,changed,mask_rates}.csv`; an independent rescoring of
the saved lists gives the same values):

| pool | TEAR+GC | + D + C | diff (95% CI), gained / lost | + D + C + R1 |
|---|---|---|---|---|
| MultiTQ, all-mpnet (H1) | 0.822 | **0.847** | +0.025 (0.023-0.026), 1,433 / 78 | 0.858 |
| MultiTQ, bge (H2) | 0.847 | **0.864** | +0.017 (0.016-0.018), 995 / 66 | 0.875 |
| ICEWS18, generated | 0.846 | 0.860 | +0.014 (0.010-0.017), 96 / 14 | 0.860 |
| MultiTQ paraphrased (600, entity answers only) | 0.503 | 0.505 | +0.002 (0.000-0.005), 1 / 0 | 0.532 |

Date answers (H3): all-mpnet 0.861 -> 0.930 (+0.069, 1,154 / 59), bge 0.894 -> 0.942 (+0.048, 813 / 49); entity answers
+0.007 and +0.004. McNemar p < 1e-10 for H1-H3. **H1, H2 and H3 hold.** By label (all-mpnet / bge, + D + C): Multiple 0.750 /
0.772, Single 0.886 / 0.901, entity 0.813 / 0.832, time 0.930 / 0.942; with R1 Multiple 0.790 / 0.812, entity 0.829 / 0.848.
The paraphrased set has no date-answer question, so D never applies there; C changed one top-1 (no loss).

Correction (2026-12-20 23:30, rounding only, no rerun): the first version of the table above gave the all-mpnet interval as
0.024-0.026 and bge + D + C + R1 as 0.876. With half-up rounding of the saved values they are 0.023-0.026 (lower bound
0.02345) and 0.875 (0.87546); `manuscript/derived/dirrel_pairs.csv` and `dirrel_stats.csv` hold the unrounded values.
