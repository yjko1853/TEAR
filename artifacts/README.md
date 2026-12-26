# Released artefacts

Compact copies of intermediate files under `cache/` that the paper's results depend on. They are byte-identical to the
pipeline's files after unpacking (`SHA256SUMS` lists the packed files):

```bash
.venv/bin/python -I artifacts/artifacts.py unpack            # -> cache/<ds>/...; existing files are kept (--force)
```

`artifacts.py pack --cache <cache>` rebuilds this folder from a full `cache/` (numpy only), `pack-extra` adds the
TR-promote files (`*_top30_promote.npz`, three settings) and the first/last-cue samples, and `pack-ext` adds the files
of the extensions after v2.1 (`*_top30_ext.npz`, `*_top30_baselines.npz`, `multitq_para/`, the LLM-parser outputs and
the 14B reader's sample). Each `.npz` holds settings of one reranking run with tag `rule_v2_ground_exact_anydate`
(rule-v2 labels, date parser v2, exact-match ATC, anchor grounding with the equal window, lambda1 = lambda2 = 0.8;
lambda3 = lambda4 = 0.8 for the `_dr` lists):

| key | content |
|---|---|
| `ids` | int32, questions x settings x 30: top-30 fact ids of each reranker, best first; fact *i* is line *i* of `cache/<ds>/sentences.txt` |
| `settings` | reranker names along axis 1; in `*_top30.npz`: `none, timer4, timer4_sym, chrono, hardwindow, atc, tr, tear, tear_window` |
| `question_ids` | row order (= `rerank/question_order.json`) |
| `tag`, `rerank_dir` | run tag and the `cache/<ds>/` sub-folder that `unpack` writes `<setting>_<tag>_top30_ids.npy` to |

```python
import numpy as np
z = np.load("artifacts/multitq_orig/rerank_rule_v2_ground_exact_anydate_top30.npz")
top15 = z["ids"][:, list(z["settings"]).index("tear_window"), :15]
# the final method of the paper, TEAR+GC+DR:
z = np.load("artifacts/multitq_orig/rerank_rule_v2_ground_exact_anydate_top30_ext.npz")
final15 = z["ids"][:, list(z["settings"]).index("kgxc_tear_window_date_dr"), :15]
```

Setting names of the extensions: `_date` = with the stated period; `kg_` / `kgp_` = group completion, first stage
(`kgp_` adds the two period variants; `scripts/36`); `kgx_` / `kgx0_` = its follow-up rules with and without the tie
order (`scripts/41`; `kgx0_tear_window_date` is TEAR+GC); `_dr` = DR in the pool (`scripts/56`);
`kgxc_tear_window_date_dr` = DR also in the date supplement of group completion, the final method TEAR+GC+DR
(`scripts/69`); `_promote` = TR-promote in the base list (`scripts/49`). Baselines: `ce_minilm_*`, `ce_bge_*` =
cross-encoders on the plain pool (`_none`) or after the hard window with the stated period (`_hwdate`; `scripts/60`);
`entsub_*` = topic-entity subgraph (`scripts/58`); `llmrr_none` = pointwise LLM reranker (`scripts/59`, 1,200
questions scored; the other rows keep the plain order, see `results/llm_reranker/`); `llmlw_none` = listwise LLM
reranker on the same 1,200 questions (`scripts/74`, `results/llm_listwise/`).

## Files

| file | content | written by |
|---|---|---|
| `multitq_orig/rerank_rule_v2_ground_exact_anydate_top30.npz` | `ids` 54,584 x 9 x 30: main setting (original MultiTQ test questions, all-mpnet-base-v2 top-1000 pool) | `scripts/05_rerank.py` in `logs/build_anchor.sh` |
| `multitq_orig/slots_rule_v2.json.gz` | {quid: answer_slot (subject / object / timestamp), topic_entity, topic_source}, 54,584 questions | `scripts/04_label_slots.py --method rule --rule_version v2` (`logs/build_orig_v2.sh`; NER topic fallback from `--method ner`) |
| `multitq_orig/anchors.json.gz` | {quid: anchor type, phrase, status, anchor entity, relation, date, n_dates, qtype, timer4_date}, the 18,863 anchored questions (18,629 resolved) | `scripts/14_ground_anchors.py --dataset multitq_orig` |
| `multitq_orig/sample_6000.json.gz` | reader evaluation sample: 1,000 test quids per question type (seed 13); same quids as `cache/multitq/sample_6000.json` | `scripts/07_read_with_llm.py --make_sample` |
| `multitq_orig/rerank_rule_v2_ground_exact_anydate_top30_promote.npz` | `ids` 54,584 x 3 x 30: the TR-promote variant (`settings` = `tr_promote, tear_promote, tear_window_promote`), same pool and tag | `scripts/05_rerank.py --rerankers tr_promote,tear_promote,tear_window_promote` (pre-registered, `results/prereg_tr_promote.md`) |
| `multitq_orig/sample_firstlast_cue_3000.json.gz`, `sample_first_last_1000.json.gz` | the sample questions of the three types with a first/last cue (1,000 each) and the 1,000 `first_last` ones, read for the TR-promote variant | selected from `sample_6000.json` for `logs/run_tr_promote_reader.sh` |
| `multitq_orig/sample_6000_dateslot.json.gz` | the 1,299 sample questions whose rule-v2 answer slot is timestamp (prompt v3g runs; the selection rule is stored in the file) | selected from `sample_6000.json` and `slots_rule_v2.json` for `logs/run_bge_and_granularity.sh` part B |
| `multitq_bge/rerank_rule_v2_ground_exact_anydate_top30.npz` | `ids` 54,584 x 9 x 30: the main setting with BAAI/bge-base-en-v1.5 as the retriever | `logs/run_bge_and_granularity.sh` part A |
| `multitq_bge/anchors.json.gz` | anchor grounding with the bge retriever's fact scores (same format) | `scripts/14_ground_anchors.py --dataset multitq_bge` |
| `icews18/questions.json.gz` | 6,000 generated MultiTQ-style test questions over ICEWS18 (1,000 per type, seed 2026), MultiTQ question format plus a `gen` record (answer slot, topic, anchor and date, gold fact ids, template) | `scripts/17_generate_questions.py generate --dataset icews18 --n_per 1000 --seed 2026` |
| `icews18/questions.meta.json` | seed, generator config, rejection counts and SHA-256 of templates, config, code and `questions.json` | same |
| `icews18/questions_dev.json.gz`, `questions_dev.meta.json` | 1,200 dev questions (200 per type, seed 2027, no text shared with test) | `... generate --n_per 200 --seed 2027 --out questions_dev.json --exclude questions.json --quid_start 5100000` |
| `icews18/rerank_rule_v2_ground_exact_anydate_top30.npz` | `ids` 6,000 x 9 x 30 | `logs/run_icews18.sh` (R6) |
| `icews18/rerank_dev_rule_v2_ground_exact_anydate_top30.npz` | `ids` 1,200 x 9 x 30 (dev; `results/icews18_dev/`) | `logs/run_icews18.sh` (R6) |
| `icews18/slots_rule_v2.json.gz`, `slots_rule_v2_dev.json.gz` | rule-v2 labels, 6,000 / 1,200 questions | `logs/run_icews18.sh` (R4) |
| `icews18/anchors.json.gz`, `anchors_dev.json.gz` | anchor grounding, 3,340 / 657 anchored questions (3,320 / 649 resolved) | `logs/run_icews18.sh` (R5) |
| `icews18/rerank_rule_v2_ground_exact_anydate_top30_promote.npz` | `ids` 6,000 x 3 x 30: the TR-promote variant on ICEWS18 | same, `--dataset icews18` |
| `icews18/sample_reader2000_first_last.json.gz` | the 354 `first_last` questions among the first 2,000 of the reader order, read for the TR-promote variant | selected for `logs/run_tr_promote_reader.sh` |
| `icews18/sample_6000.json.gz` | reader order source (all 6,000 test questions; the reader read the first 2,000 of its fixed shuffle) | `scripts/07_read_with_llm.py --dataset icews18 --make_sample` |
| `multitq_para_src/sample.json.gz` | paraphrase-robustness sample: 600 multi-constraint test quids (200 per type, seed 2026) | `scripts/21_paraphrase_questions.py --select` |
| `multitq_orig/rerank_rule_v2_ground_exact_anydate_top30_ext.npz` | `ids` 54,584 x 17 x 30: stated period, group completion, DR, the final lists and their TR-promote variants | `logs/run_date_window.sh`, `logs/run_kg_group.sh`, `logs/run_kgx.sh`, `logs/run_dirrel.sh`, `scripts/49`, `scripts/69` |
| `multitq_orig/rerank_rule_v2_ground_exact_anydate_top30_baselines.npz` | `ids` 54,584 x 8 x 30: cross-encoders, topic-entity subgraph, pointwise and listwise LLM rerankers | `scripts/58`-`60`, `scripts/74` |
| `multitq_orig/sample_stronger_reader.json.gz` | the 1,200 questions read by the 14B reader (200 per type) | `scripts/39_stronger_reader_sample.py` |
| `multitq_orig/llmparse_test_orig439__q14__p5{,_fields}.json.gz` | LLM-parser output (Qwen2.5-14B-Instruct-4bit, prompt p5) for the 439 original questions of the paraphrase set, and the fields resolved from it | `scripts/66_llm_parser.py parse` / `resolve` |
| `multitq_orig/llmparser_dev_paraphrases.json.gz` | dev paraphrases for the parser's design and check | `scripts/66_llm_parser.py gen_dev_para` |
| `multitq_bge/rerank_rule_v2_ground_exact_anydate_top30_ext.npz` | `ids` 54,584 x 14 x 30: the extensions with the bge retriever | as for `multitq_orig` |
| `icews18/rerank_rule_v2_ground_exact_anydate_top30_ext.npz` | `ids` 6,000 x 14 x 30: the extensions on ICEWS18 | as for `multitq_orig` |
| `multitq_para/rerank_rule_v2_ground_exact_anydate_top30.npz` | `ids` 600 x 21 x 30: every setting on the paraphrased questions (the 439 valid ones are those of `multitq_para_src/paraphrases.json`) | `logs/run_paraphrase_pipeline.sh` and the scripts of the extensions with `multitq_para` |
| `multitq_para/slots_rule_v2.json.gz`, `anchors.json.gz` | rule-v2 labels and anchor grounding of the paraphrases | `logs/run_paraphrase_pipeline.sh` |
| `multitq_para/llmparse_test_para439__q14__p5{,_fields}.json.gz` | LLM-parser output for the 439 valid paraphrases | `scripts/66_llm_parser.py` |
| `cron/`, `icews/llmparse_tl_*__q14__p5{,_fields}.json.gz` | LLM-parser output for the TimelineKGQA test questions | `scripts/66_llm_parser.py` (`eval_tl`) |
| `multitq_para_src/paraphrases.json.gz` | {quid: paraphrase, raw output, valid, reasons, lost entities, constraints of original and paraphrase}; 439 of 600 valid | `scripts/21_paraphrase_questions.py --generate` (local Qwen2.5-7B-Instruct-4bit, greedy); `valid` is the pre-registered automatic filter (`--recheck` recomputes it) |

## Not included

- MultiTQ questions and facts (`cache/multitq*/questions.json`, `facts.npz`, `sentences.txt`, `vocab.json`): rebuilt from
  the TimeR4 copy of MultiTQ by `scripts/01_prepare_data.py`. ICEWS18 facts: `scripts/17_generate_questions.py prepare`
  from the RE-NET release.
- Full top-1000 candidate pools (`top1000_ids.npy`, `top1000_scores.npy`; 437 MB for MultiTQ) and embeddings
  (`fact_emb.npy`, 1.4 GB per retriever): `scripts/02_encode_facts.py` and `scripts/03_search.py`.
- Other tags (v1 rules, rewrite runs, runs without grounding, substring ATC) and the TimelineKGQA rerank arrays: rerun
  `scripts/05_rerank.py` / `scripts/16_timeline_grounding.py` after search (CPU).
- Reader predictions are not here but in `results/qwen*/` and `results/*/pred/` (one JSON line per question). The
  reader prompts (`prompts.json`) of the later reader runs are rebuilt by the `prepare` step of each reader script.
- Cross-encoder scores (`results/cross_encoder/scores_*`, `none_top100_ids.npy`) and the phrase embeddings of the
  sensitivity run: rebuilt by `scripts/60 prep` / `score` and `scripts/62`; the reranked lists are in
  `*_top30_baselines.npz`.
