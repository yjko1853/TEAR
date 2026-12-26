# LLM parser in place of the rule parser: registered test results

Registration: `results/prereg_review9_llm_parser.md` (2026-12-25 11:12 KST, code SHA-256 d561d160…dfbc); one run,
11:13–12:31 (`logs/llmparser_test_registered.log`, `logs/run_llmparser_test.sh`). Development:
`results/llm_parser/dev_log.md`. Model Qwen2.5-14B-Instruct 4-bit (MLX, greedy), prompt p5. No deviation.

## MultiTQ, 439 valid paraphrases and their original wordings (TEAR+GC+DR, LLM-free exact Hit@1)
Files: `test_mtq_summary__q14__p5.csv`, `test_mtq_significance__q14__p5.csv`, `test_mtq_lost__q14__p5.csv`,
`test_mtq_rows__q14__p5.csv`. With the rule fields the pipeline reproduces the saved lists (0.7517, 0.5831).

| parser | original | paraphrase | drop |
|---|---|---|---|
| rules (paper) | 0.752 | 0.583 | -0.169 |
| LLM (all fields) | 0.738 | 0.679 | -0.059 |
| H1 (rules where they resolve an anchor, else LLM) | 0.763 | 0.645 | -0.119 |
| H2 (LLM slot and topic, rules' anchor phrase where found) | 0.743 | 0.681 | -0.062 |

- P1 paraphrases, LLM - rules: +0.096 [0.055, 0.137], McNemar p = 1.2e-5 (65 gained, 23 lost).
- S1 originals, LLM - rules: -0.014 [-0.046, 0.018], p = 0.50 (24 gained, 30 lost).
- S2 drop, LLM - rules: +0.109 [0.066, 0.155] (the drop shrinks from 0.169 to 0.059, by about two thirds).
- S3: of the 87 questions the rules lose on the paraphrase, the LLM parse answers 45 (52%; H1 19, H2 45); on the original
  wording it loses 30 of the 330 the rules answer and gains 24.
- S4, 322 judged to keep the meaning: rules 0.758 -> 0.634 (drop -0.124), LLM 0.748 -> 0.708 (drop -0.040); P1 +0.075
  [0.028, 0.124], p = 0.004; S1 -0.009 [-0.047, 0.028], p = 0.74; S2 +0.084 [0.034, 0.134].
- S5: H1 paraphrase +0.062 [0.039, 0.084] (p 1e-6), original +0.011 [0.000, 0.023] (p 0.13), drop +0.050
  [0.027, 0.073]; H2 paraphrase +0.098 [0.057, 0.139] (p 7e-6), original -0.009 [-0.041, 0.023] (p 0.68), drop +0.107
  [0.064, 0.153].
- Reading fixed in advance: P1 > 0 with the interval above 0 and S2 > 0 -> supported on MultiTQ; S1 is not
  significantly negative.

Post hoc (not registered; `scripts/67_llm_parser_diag.py`, `test_mtq_diag__q14__p5.csv`): over the 439, the parse
(slot, topic, anchor type, resolved anchor entity) equals the rule parse of the original wording for 0.697 of the
paraphrases with the rules, 0.740 with the LLM, and 0.806 of the originals with the LLM. Of the 87 rule losses, the LLM
parse of the paraphrase equals the rule parse of the original in 59; 19 of the 42 still lost have the same fields
(the loss then comes from lexical cues, dates, DR or the pool). On the original wording, 25 of the 30 questions the LLM
loses have another answer slot.

## TimelineKGQA, 500 test slot questions per graph (TEAR = ATC + TR without grounding, coverage@15)
Files: `test_tl_summary__q14__p5.csv`, `test_tl_significance__q14__p5.csv`.

| graph | labels | slot accuracy | topic = oracle | coverage@15 of TEAR |
|---|---|---|---|---|
| ICEWS-Actor | rules | 0.688 | 0.536 | 0.488 |
| ICEWS-Actor | LLM | 0.830 | 0.850 | 0.532 |
| ICEWS-Actor | oracle (dataset answer type) | 1.000 | 1.000 | 0.554 |
| ICEWS-Actor | no reranking | | | 0.554 |
| CronQuestions | rules | 0.642 | 0.698 | 0.442 |
| CronQuestions | LLM | 0.760 | 0.732 | 0.510 |
| CronQuestions | oracle | 1.000 | 1.000 | 0.516 |
| CronQuestions | no reranking | | | 0.518 |

- TEAR(LLM) - TEAR(rules): +0.044 [0.018, 0.070], p = 0.0015 (ICEWS-Actor); +0.068 [0.046, 0.092], p = 3.8e-8 (Cron).
- TEAR(rules) - none: -0.066 [-0.090, -0.046], p = 2.5e-8; -0.076 [-0.100, -0.054], p = 1.9e-9 (the paper's harm, on the
  sample).
- TEAR(LLM) - none: -0.022 [-0.036, -0.010], p = 0.0026; -0.008 [-0.016, -0.002], p = 0.13 (0 gained, 4 lost).
- TEAR(LLM) - TEAR(oracle): -0.022 [-0.036, -0.010]; -0.006 [-0.016, 0.002], p = 0.37.
- Reading fixed in advance ("TEAR(LLM) not below no reranking"): not met on either graph by the bootstrap interval
  (Cron: interval just below 0, McNemar p 0.13). The LLM labels remove about two thirds (ICEWS-Actor) and nine tenths
  (Cron) of the harm, and TEAR with oracle labels equals no reranking, as the paper states: on these graphs the rules
  have nothing to act on, so a better parser removes the harm but cannot create a gain.

## Summary for the paper
On MultiTQ paraphrases, a local 14B LLM parser feeding the same KG operations answers 0.679 instead of 0.583 (+0.096
[0.055, 0.137]) and leaves the original wording unchanged within noise (0.738 against 0.752, -0.014 [-0.046, 0.018]);
the paraphrase drop shrinks from 0.169 to 0.059, and 45 of the 87 questions the rules lose are answered. On
TimelineKGQA it reads the slot for 0.83 / 0.76 of the questions (rules 0.69 / 0.64) and cuts TEAR's coverage loss from
0.066 / 0.076 to 0.022 / 0.008, without a gain over no reranking. Cost: about 2.3-2.6 s per question for the parse
(Apple M-series, 4-bit 14B), against about 3 ms for the rules. Same-family caveat: the paraphrases were written by
Qwen2.5-7B, the parser is Qwen2.5-14B.
