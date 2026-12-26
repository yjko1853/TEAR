# LLM parser swap (9th mock review, D1-2): development log

Written 2026-12-25 10:14 KST, before any development result of the parser was seen.

## Question
Replace the rule parser (answer slot, topic entity, event anchor: type and reference phrase) by a local LLM that
outputs the same fields; feed them unchanged into the same KG operations (anchor resolution `tear/labeling/anchor.py`
AnchorResolver, ATC, TR, window, stated period, group completion, DR: the TEAR+GC+DR list `kgx0_tear_window_date_dr`).
Cue words (first/last), stated dates and DR's cue words stay lexical, as in the rules (they are read off surface words;
the reviewer asks for slots and anchors). Does the paraphrase loss shrink, and does TimelineKGQA's slot problem go away?

## Development data only
- MultiTQ dev split (cache/multitq_orig questions_devx.json, its top-1000 pool `top1000_devx_*`, rule labels
  `slots_rule_v2_devx.json`, `anchors_devx.json`): multi-constraint questions (after_first, before_last, equal_multi)
  in the paraphrase population (`tear.data.paraphrase.in_population`).
- Dev paraphrases: the same generator as the test paraphrases (`tear.data.paraphrase.prompt_for`, Qwen2.5-7B-Instruct
  4-bit, greedy) on dev questions; same validity filter (`paraphrase.check`). Stored under new names in
  cache/multitq_orig/ (llmparser_dev_*).
- TimelineKGQA validation split (`scripts/16_timeline_grounding.load_split(ds, "val")` style) for the TimelineKGQA prompt
  examples and the slot check.
- Test paraphrases, test originals and TimelineKGQA test questions are not read until the test is registered.

## Go / no-go rule (fixed now, before any dev result)
Evaluated on a dev check set disjoint from the questions used to write and revise the prompt, with the frozen prompt:
- G1: >= 95% of outputs are valid JSON with allowed values.
- G2: on dev original wordings, agreement with the rule parse >= 85% on the answer slot and >= 80% on the KG topic
  entity (the rules are ~96-98% correct on this wording).
- G3: on valid dev paraphrases, the LLM parse of the paraphrase reproduces the rule parse of the ORIGINAL wording
  (answer slot, topic entity, resolved anchor entity and anchor type all equal) at least as often as the rule parse of the
  paraphrase does.
If G1-G3 hold with Qwen2.5-7B-Instruct-4bit, it is the test model; otherwise Qwen2.5-14B-Instruct-4bit is tried once with
the same prompt; if it also fails, the test is not run and the dev result is reported as a no-go. Whatever the test
shows is reported.

## Log
(entries below, with times)
- 10:16-10:24 dev paraphrases: 180 dev questions (60 per type, seed 0; 60 design, 120 check), generator of the test
  paraphrases; 130/180 valid (cache/multitq_orig/llmparser_dev_paraphrases.json).
- 10:24 p1 (JSON output, Qwen2.5-7B 4-bit): 6.2 s/question uncached; dropped for speed. p2 (one line
  "answer | topic | constraint | reference", prefix KV cache): 0.9 s/question. dev_design (60 orig, 44 valid para):
  slot agreement with the rule parse of the original 0.53 / 0.55, all four fields 0.42 / 0.36 (rules on the
  paraphrase 0.71). The model labels the role of the topic instead of the answer ("Who praised Iran" -> object).
  -> p3: the model writes the asked event as "doer | action | receiver" with ? for the answer (roles instead of slot
  names), then constraint and reference; slot = position of ?, topic = the other participant.
- 10:3x p3 (doer | action | receiver with ?): Qwen2.5-7B dev_design all four fields 0.50 / 0.45 (rules on the
  paraphrase 0.71); the 7B often puts the reference entity in the doer field. Qwen2.5-14B on dev_design (allowed for
  design): 0.62 / 0.64, slot 0.68 / 0.73, 2.6 s/question; its main error writes the named topic first
  ("Who was the last to praise Iran" -> "Iran | praise | ?"), and 13 of the 13 examples are unbalanced (7 object).
  -> p4: balanced examples (subject-answer forms "Who was the last to praise X before Y?" added), the rule "the ?
  stands for the participant introduced by who / which / whom" with a worked example, exactly one ?.
- 10:5x p4 with Qwen2.5-14B on dev_design: all four fields 0.78 (orig) / 0.77 (para; rules on the paraphrase 0.71),
  slot 0.85 / 0.84, topic 0.92 / 0.89, valid 0.97 / 0.98, 2.4 s/question. Remaining errors: passive actions written as
  "be rejected by" with the roles of the passive sentence; "Which country was the last to praise Japan" still read with
  Japan as doer; two ? in "Who did Iran sign agreements with".
  -> p5 (last design change): write the action in the active voice, two more examples written for the prompt (not
  dev or test questions). Then the prompt is frozen and the dev check is run.
- 10:5x (before any TimelineKGQA dev result) TimelineKGQA uses the model chosen by G1-G3; its prompt (p5 TL part, ten
  validation examples in results/llm_parser/tl_examples.json) is checked on 100 validation questions per graph
  (results/llm_parser/tlval_*.json) for format (>= 95% valid) and its slot accuracy there is reported, not used to choose.
  Test sample reduced to 500 slot questions per graph (seed 0) for time.
- 10:53 dev check, frozen p5, Qwen2.5-7B (results/llm_parser/dev_report__q7__p5_dev_check.csv): valid 0.975 (orig,
  120) / 0.907 (valid para, 86), together 0.947 -> G1 fails; slot agreement 0.783 -> G2 fails (topic 0.842); all
  four fields on the paraphrases 0.535 against 0.651 for the rules -> G3 fails. By the rule, Qwen2.5-14B is tried once
  with the same prompt (started right after the 7B run).
- 11:07 dev check, frozen p5, Qwen2.5-14B (dev_report__q14__p5_dev_check.csv): valid 0.992 / 0.988 (0.990) -> G1
  holds; slot 0.883, topic 0.925 -> G2 holds; all four fields on the paraphrases 0.744 against 0.651 for the rules -> G3
  holds. Go, with Qwen2.5-14B-Instruct-4bit. Informative only (dev_e2e__q14__p5_dev_check.csv, devx pool, 120 dev
  originals): TEAR+GC+DR LLM-free Hit@1 rules 0.750, LLM fields 0.792 (+0.042 [-0.008, 0.092], p 0.23), H1 0.783, H2 0.792.
- 11:12 TimelineKGQA validation, Qwen2.5-14B, p5 (tl_dev_report__q14__p5.csv): valid 0.97 / 0.96 (format holds);
  slot accuracy 0.79 (ICEWS-Actor) / 0.82 (CronQuestions), against the dataset answer_type (rules on the test split:
  0.707 / 0.665). Reported only.
- 12:33 registration written 11:12; registered test run 11:13:07-12:31:36, no deviation; results in results.md.
