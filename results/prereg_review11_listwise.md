# Registration: listwise LLM reranker baseline (11th mock review, MAJOR 3)

Registered 2026-12-26 01:55 KST by a worker of the manuscript session (`tear-final-review`), before any test prompt of this
experiment was built or read and before any output of it existed. The 11th mock review asks for a listwise LLM
reranker under the same protocol as the other baselines. The result is reported whatever it shows; later changes are
listed under Deviations with their reason.

## Design

- **Model.** `mlx-community/Qwen2.5-7B-Instruct-4bit` (the paper's 7B reader), MLX, chat template, one user message,
  greedy decoding (`make_sampler(temp=0.0)`, as `tear/reader/mlx_reader.py`), at most 160 new tokens.
- **Questions.** The 1,200 questions of `cache/multitq_orig/sample_stronger_reader.json` (200 per type), the same as the
  pointwise baseline B2 (`scripts/59_llm_reranker_baseline.py`, `results/prereg_review_baselines.md`). Question text =
  `stage_query(q)` with a final question mark, as in B2; fact text = the line of `cache/multitq_orig/sentences.txt`.
- **Window.** One window: the top 20 facts of the base list are reordered; facts 21-30 keep their places. No sliding
  window (20 facts fit the context; truncation of the output is checked on dev, below).
- **Prompt (fixed):**

  ```
  I will give you a question and 20 facts from a temporal knowledge graph, each with an identifier from [1] to [20].
  Rank the facts by how likely each one is to contain the answer to the question and to satisfy all of its time
  constraints.

  Question: {question}

  [1] {fact 1}
  [2] {fact 2}
  ...
  [20] {fact 20}

  List the identifiers of all 20 facts from most to least likely, in the format [3] > [1] > [2], and nothing else.
  ```

  (one line per fact; the three instruction sentences are each one line in the prompt)
- **Parse rule.** Every `[n]` in the output, in order of appearance, with 1 <= n <= 20; repeats dropped; identifiers
  missing from the output appended in their original order. An output with no valid identifier keeps the base order
  and is counted as unparseable; an output with 1-19 distinct identifiers is counted as partial.
- **Settings.** `llmlw_none`: base = the unreranked list `none_rule_v2_ground_exact_anydate` (as B2). `llmlw_hwdate`:
  base = `hardwindow_date_rule_v2_ground_exact_anydate`, run only if the speed check puts both settings within 2.5 h of
  MLX time (rate x 2,400 <= 2.5 h, i.e. <= 3.75 s per question); otherwise only `llmlw_none` is run and this is reported.
- **Dev check (before any test prompt).** 12 MultiTQ dev questions (`cache/multitq_orig/questions_devy.json`, the first 2
  of each type in file order), base list = the first 20 ids of `top1000_devy_ids.npy` (the cosine order = `none`).
  Measured: seconds per question, output tokens, distinct identifiers per output. Decision rule: if more than 1 of the 12
  outputs stops at the token limit with fewer than 20 identifiers, the limit is raised to 256 (recorded); nothing else is
  changed on dev. No accuracy is computed on dev.
- **Outputs.** `results/llm_listwise/{dev_check.json, outputs_<setting>.jsonl, summary.csv, by_type.csv, paired.csv,
  README.md}`; lists `cache/multitq_orig/rerank/llmlw_<setting>_rule_v2_ground_exact_anydate_top30_ids.npy` (rows outside
  the sample keep the base list and are not evaluated). New files only.
- **Metrics (on the 1,200 questions).** LLM-free exact Hit@1 (answer read from the top fact with the rule answer slot,
  `read_answer_from_fact`, exact match) and coverage@15 (a gold answer in an element of one of the top 15 facts), on the
  sample and re-weighted to the test type shares (as B2's evaluate). Paired against `none`, `llmrr_none` (B2),
  `tear_window_date` and `kgxc_tear_window_date_dr` (final TEAR+GC+DR): mean difference, 95% paired bootstrap interval
  (10,000 draws, seed 0), gains / losses and an exact McNemar test. Cost: seconds per question and output tokens.

## Expectations (recorded, not tested)

The listwise reranker should improve on `none` as B2 did (0.221 -> 0.303 Hit@1 on this sample); it sees no KG
lookups, so it should stay well below `kgxc_tear_window_date_dr`.

## Dev check and decisions (2026-12-26 01:58, before any test prompt)

`results/llm_listwise/dev_check.json`: 12 dev questions, 8.69 s per question after the first call (input 529-768 tokens,
output at most 90 tokens), so one setting needs about 2.9 h of MLX time. No output reached the 160-token limit, so the
limit stays at 160 and no sliding window is used. Four of the 12 outputs were partial (two listed only three identifiers,
copying the length of the format example; two listed 19); the registered parse rule handles them and the prompt is not
changed. By the registered rule (both settings only at <= 3.75 s per question) only `llmlw_none` is run;
`llmlw_hwdate` is not run.

Code at the start of the test run (SHA-256): `scripts/74_llm_listwise_baseline.py` 88e7d3d74f611012; `logs/run_llm_listwise.sh` 38879f3695d42ae0.

## Deviations

- 2026-12-26 01:58: `llmlw_none` alone is projected at 2.9 h, above the nominal 2.5 h budget of the request; it is run
  anyway because it is the baseline the review asks for (recorded before the run).
- 2026-12-26 03:02 (during the test run, before any evaluation): `evaluate` loaded `facts.npz` as a lazy NpzFile, which re-reads
  an array at every index; it now loads it once into a dict (`dict(np.load(...))`). Computation only: the lists, metrics and
  tests are unchanged. The scoring process had loaded the script before this edit, so the run is unaffected.

## Outcome (2026-12-26 05:26; scoring 01:58-05:25, 10.3 s per question; evaluate 05:25)

On the 1,200 questions (`results/llm_listwise/summary.csv`, `paired.csv`, `cost.csv`):

| list | Hit@1 | re-weighted | coverage@15 | re-weighted | Hit@1 Multiple | Hit@1 Single |
|---|---|---|---|---|---|---|
| none | 0.2208 | 0.3071 | 0.4983 | 0.6038 | 0.0100 | 0.4317 |
| llmrr_none (pointwise B2) | 0.3025 | 0.4019 | 0.5167 | 0.6246 | 0.0550 | 0.5500 |
| **llmlw_none (listwise)** | **0.2967** | **0.3905** | **0.5125** | **0.6156** | 0.0600 | 0.5333 |
| tear_window_date | 0.5217 | 0.6274 | 0.7758 | 0.8357 | 0.2767 | 0.7667 |
| kgxc_tear_window_date_dr (final) | 0.8300 | 0.8757 | 0.9200 | 0.9500 | 0.7317 | 0.9283 |

Paired, listwise minus baseline (95% bootstrap interval; gains / losses; McNemar p):
- Hit@1: vs none +0.076 [0.058, 0.095] (115 / 24, p < 1e-4); vs pointwise B2 -0.006 [-0.026, 0.015] (74 / 81, p 0.63);
  vs tear_window_date -0.225 [-0.253, -0.198]; vs final -0.533 [-0.563, -0.504] (8 / 648).
- coverage@15: vs none +0.014 [0.004, 0.024] (p 0.006); vs B2 -0.004 [-0.013, 0.004]; vs tear_window_date -0.263
  [-0.289, -0.238]; vs final -0.408 [-0.436, -0.379].

Parsing: 681 outputs listed all 20 identifiers, 519 were partial (319 listed 19, 133 listed two to four, mostly three
like the format example), none unparseable, none reached the 160-token limit; the top fact changed for 697 questions.
Cost: 10.3 s per question (input 655 tokens, output 81 tokens on average) on the 16 GB M2, against 11.5 s for B2's 20
pointwise calls. The expectation was met: the listwise reranker improves on `none` about as much as the pointwise one
(no difference between them), and stays far below the lists with the time window and the KG lookups.
