# Temp-R1 with and without TEAR in its search calls

Predictions: `results/plugin_strong_system/dev_bench`; baseline questions: 24.

## Accuracy

| arm   | group_type   | group             |   n |     em |    sys |   sys_us |   em_date |
|:------|:-------------|:------------------|----:|-------:|-------:|---------:|----------:|
| none  | all          | all               |  24 | 0.75   | 0.75   |   0.75   |    0.75   |
| none  | qtype        | after_first       |   4 | 0.25   | 0.25   |   0.25   |    0.25   |
| none  | qtype        | before_after      |   4 | 1      | 1      |   1      |    1      |
| none  | qtype        | before_last       |   4 | 0.5    | 0.5    |   0.5    |    0.5    |
| none  | qtype        | equal             |   4 | 1      | 1      |   1      |    1      |
| none  | qtype        | equal_multi       |   4 | 0.75   | 0.75   |   0.75   |    0.75   |
| none  | qtype        | first_last        |   4 | 1      | 1      |   1      |    1      |
| none  | qlabel       | Multiple          |  12 | 0.5    | 0.5    |   0.5    |    0.5    |
| none  | qlabel       | Single            |  12 | 1      | 1      |   1      |    1      |
| none  | answer_type  | entity            |  18 | 0.6667 | 0.6667 |   0.6667 |    0.6667 |
| none  | answer_type  | time              |   6 | 1      | 1      |   1      |    1      |
| none  | reweighted   | test distribution |  24 | 0.842  | 0.842  |   0.842  |    0.842  |

## Process diagnostics

| arm   |   n |   answered |   valid_format |   searches_per_question |   search_calls_changed |   questions_with_changed_call |   shown_facts_contain_gold |   cap_hits |   truncated_contexts |   new_tokens_per_question |   secs_per_question |   fully_cached_trajectories |
|:------|----:|-----------:|---------------:|------------------------:|-----------------------:|------------------------------:|---------------------------:|-----------:|---------------------:|--------------------------:|--------------------:|----------------------------:|
| none  |  24 |          1 |         0.9583 |                     1.5 |                      0 |                             0 |                          1 |          1 |                    0 |                   365.458 |             56.0917 |                           0 |
