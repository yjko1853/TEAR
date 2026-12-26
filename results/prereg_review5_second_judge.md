# Registration: second, independent meaning judge for the paraphrases (fifth simulated review)

Written 2026-12-24 21:42 KST, before any code for this check was written or run. No judgement of the second judge has
been seen.

## Why

The split of the 439 valid paraphrases into 322 "same meaning" and 117 "changed" rests on one LLM judge (Claude, a
separate agent, `results/paraphrase_judge.csv`). The fifth simulated review asks for a check of that judge. A manual
check by the author is not done (deviation of 2026-10-20 in `prereg_paraphrase_robustness.md`; the author does not
judge English meaning). A second judge from another model family, run locally, is used instead.

## Judge (fixed now)

- Model: `mlx-community/Qwen2.5-7B-Instruct-8bit` (already on disk, MLX, greedy decoding, max 3 new tokens), chat
  template of the model, one user turn, no system prompt.
- Input: all 600 pairs of `results/paraphrase_judge_input.csv` (original, paraphrase), in file order. The judge sees only
  the two texts; no labels, filters or results.
- Prompt (exact):

  ```
  Here are two versions of a question about events.
  A: {original}
  B: {paraphrase}
  Do A and B ask for the same answer, with the same time constraint (the same order, such as first or last, and the same relation, such as before or after, to the same event)? Answer with one word: yes or no.
  ```

- Parsing: lower-case, strip spaces and punctuation; starts with "yes" → yes, starts with "no" → no, anything else →
  unclear. Unclear counts as "changed"; the number of unclear outputs is reported.
- Output: `results/paraphrase_judge_qwen8.csv` (quid, raw, same_meaning).

## Analysis (fixed now)

- (J1) Agreement with the Claude judge on the 439 valid paraphrases: share of equal labels and Cohen's kappa; the same
  on all 600 as a secondary figure.
- (J2) LLM-free Hit@1 of TEAR+GC+DR (`kgx0_tear_window_date_dr`), original → paraphrase, with the paired bootstrap of
  `manuscript/derived/paraphrase_judged_subset.py` (10,000 draws, seed 0), on the valid paraphrases that (a) the second
  judge calls same, (b) both judges call same, (c) at least one judge calls changed. TEAR+GC is reported alongside.
- Decision rule for the sentence in Section 4.10.3 ("most of the loss is not due to changed meaning"): kept if, on (b),
  the paraphrase drop of TEAR+GC+DR is at least half of the drop on all 439 (0.169 / 2 = 0.085); otherwise the claim is
  removed and the text says the split by meaning is uncertain. The kappa is reported in either case.
- Reporting: one clause in Section 4.10.3 (kappa and the drop on (b)) and the numbers in Supplementary Section S7. The
  main results, which use the automatic filter, do not change.

## Log

- 2026-12-24 21:42 registered.
- 2026-12-24 21:55 judge run 21:43-21:54 (scripts/63_second_judge.py judge, logs/second_judge.log; 600 outputs, 0 unclear) and scored
  (results/paraphrase_second_judge_summary.csv). (J1) valid 439: equal labels 0.795, Cohen's kappa 0.397 (second judge
  same 370, Claude 322); all 600: 0.727, kappa 0.390. (J2) TEAR+GC+DR original -> paraphrase: (a) second judge same 370:
  0.762 -> 0.597 (-0.165 [-0.211, -0.122]); (b) both same 301: 0.754 -> 0.625 (-0.130 [-0.176, -0.083]); (c) either
  changed 138: 0.746 -> 0.493 (-0.254 [-0.333, -0.174]). TEAR+GC: (b) 0.751 -> 0.621 (-0.130). Decision rule: drop on
  (b) 0.130 >= 0.085, so the sentence "most of the loss is not due to changed meaning" is kept; kappa reported.
