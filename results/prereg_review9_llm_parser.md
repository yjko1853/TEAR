# Registration: LLM parser in place of the rule parser (9th mock review, D1-2)

Registered 2026-12-25 11:12 KST, after the development work in `results/llm_parser/dev_log.md` and before any test
question was parsed by the LLM or evaluated with LLM fields. Code: `scripts/66_llm_parser.py`, SHA-256
d561d16082f2473d809c8b1f327ffbb7b4d49defb431b0a625eb3f8895d8dfbc. Results are reported whatever they show; deviations
are added at the end of this file.

## Question
The reviewer asks whether the KG operations are general and the parser is the weak part. The rule parser's fields
(answer slot, topic entity, event anchor = type and reference phrase) are replaced by the output of a local LLM and fed
unchanged into the same operations (anchor resolution by `tear.labeling.anchor.AnchorResolver`, ATC, TR, window, stated
period, group completion, DR). Cue words (first/last), stated dates and DR's cue words stay lexical, as in the rules.

## Setting (fixed on development data)
- Model: `mlx-community/Qwen2.5-14B-Instruct-4bit` (chosen by the go rule: the 7B model failed G1-G3 on the dev check,
  the 14B model passed them), greedy decoding, first output line, prompt version p5 (`MTQ_PROMPT`; for TimelineKGQA
  `TL_PROMPT` with the ten validation examples of `results/llm_parser/tl_examples.json`), prefix KV cache.
- Output: MultiTQ "doer | action | receiver | constraint | reference" with ? for the asked participant (slot = subject
  if ? is the doer, object if the receiver, timestamp if there is no ?; topic = the other participant); TimelineKGQA
  "subject | relation | object | asks" (asks = entity / start / end). An output that does not parse gives no slot and
  no topic (no ATC, AG or GC for that question).
- Entity mapping (`EntityMap`): exact normalised name, else the longest KG name or sector entity named in the string
  (the rules' matchers), else (MultiTQ only) the most similar entity name, all-mpnet-base-v2 cosine >= 0.5 (the anchor
  tau). Anchor: `AnchorResolver.resolve(type, reference, slot, topic)` with the stage's question embedding (tau 0.5,
  widest date), exactly as for the rules.
- Pipeline: TEAR+GC+DR (`kgx0_tear_window_date_dr`, scripts/56 with ties = False) on the same top-1000 pools; LLM-free
  exact Hit@1 reads the top-ranked fact in the parse's own slot. Checked before registration: with the rule fields the
  pipeline reproduces the saved TEAR+GC+DR lists of both 439-question sets (0 differing rows; 0.7517 and 0.5831).
- Hybrids (secondary): H1 = the rule parse where the rules resolve an anchor, the LLM parse otherwise; H2 = the LLM slot
  and topic, with the rules' anchor phrase where the rules find one (resolved with the LLM slot and topic), the LLM's
  reference otherwise.

## Test sets (each parsed once)
(a) MultiTQ: the 439 valid paraphrases (`cache/multitq_para`, `paraphrase_valid`) and the 439 original wordings of the
    same questions (`cache/multitq_orig`).
(b) TimelineKGQA: 500 test questions with a slot answer type per graph (`results/llm_parser/tl_sample_{icews,cron}.json`,
    seed 0, from 7,671 and 4,739).

## Measures
- P1 (primary): on the 439 paraphrases, TEAR+GC+DR LLM-free Hit@1 with LLM fields minus with rule fields (paired
  bootstrap, 10,000 resamples, seed 0, 95% percentile interval; McNemar with continuity correction).
- S1: the same on the 439 original wordings.
- S2: difference of the paraphrase drops, (para - orig | LLM) - (para - orig | rules), paired bootstrap.
- S3: of the questions the rules answer on the original but not on the paraphrase (87), the number the LLM parse
  answers on the paraphrase; the number of original-wording questions the rules answer and the LLM parse does not.
- S4: P1, S1, S2 on the 322 paraphrases the first judge marked as keeping the meaning.
- S5: P1, S1, S2 for H1 and H2.
- S6 (TimelineKGQA): answer-slot accuracy against the dataset's answer_type (and with the start/end distinction) of
  LLM, rule and oracle labels; coverage@15 of TEAR (ATC + TR, no grounding; `rerank("tear")`, the setting of the paper's
  "lowers coverage@15 from 0.576 to 0.525") with LLM, rule and oracle labels and of no reranking; paired bootstrap of
  TEAR(LLM) - TEAR(rule), TEAR(LLM) - none, TEAR(LLM) - TEAR(oracle).

## Reading fixed in advance
The claim "the operations carry over and the parser is the weak part" is supported on MultiTQ if P1 > 0 with the
interval above 0 and S2 > 0 (smaller drop); if P1 is positive but S1 is negative, the LLM parser trades original-wording
accuracy for robustness and this is reported. On TimelineKGQA it is supported if TEAR(LLM) is not below no reranking
(interval including or above 0) where TEAR(rule) is below it. The result is reported in any case.

## Deviations
None. Run 2026-12-25 11:13:07-12:31:36 (`logs/llmparser_test_registered.log`), code hash checked at the start
(d561d160…dfbc). Results: `results/llm_parser/results.md`.
