# Listwise LLM reranker baseline (11th mock review)

Registration: `results/prereg_review11_listwise.md` (2026-12-26 01:55, before any test prompt). Code:
`scripts/74_llm_listwise_baseline.py`, driver `logs/run_llm_listwise.sh`, log `logs/llm_listwise.log`.

Qwen2.5-7B-Instruct-4bit (MLX, greedy) sees the question and the top 20 facts of the unreranked list, numbered [1]..[20],
and lists their identifiers from most to least likely (RankGPT-style, one window); facts 21-30 keep their places. Same
1,200 questions as the pointwise baseline B2 (`cache/multitq_orig/sample_stronger_reader.json`). `llmlw_hwdate` was not
run (speed rule of the registration). List: `cache/multitq_orig/rerank/llmlw_none_rule_v2_ground_exact_anydate_top30_ids.npy`.

| list | Hit@1 | re-weighted | coverage@15 | re-weighted |
|---|---|---|---|---|
| none | 0.221 | 0.307 | 0.498 | 0.604 |
| llmrr_none (pointwise) | 0.303 | 0.402 | 0.517 | 0.625 |
| llmlw_none (listwise) | 0.297 | 0.391 | 0.513 | 0.616 |
| tear_window_date | 0.522 | 0.627 | 0.776 | 0.836 |
| kgxc_tear_window_date_dr (TEAR+GC+DR) | 0.830 | 0.876 | 0.920 | 0.950 |

Listwise minus none: Hit@1 +0.076 [0.058, 0.095]; minus pointwise: -0.006 [-0.026, 0.015] (p 0.63). Parse: 681 complete,
519 partial (missing identifiers appended in their original order), 0 unparseable. 10.3 s per question.

Files: `dev_check.json` (12 dev questions: speed, output length), `outputs_none.jsonl` (raw output, permutation, status,
tokens, seconds per question), `summary.csv`, `by_type.csv`, `paired.csv`, `cost.csv`.
