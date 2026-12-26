# Temp-R1 with and without TEAR in its search calls

Predictions: `results/plugin_strong_system/pred`; baseline questions: 600.

## Accuracy

| arm               | group_type   | group             |   n |     em |    sys |   sys_us |   em_date |
|:------------------|:-------------|:------------------|----:|-------:|-------:|---------:|----------:|
| none              | all          | all               | 600 | 0.7317 | 0.7317 |   0.7317 |    0.7317 |
| none              | qtype        | after_first       | 100 | 0.46   | 0.46   |   0.46   |    0.46   |
| none              | qtype        | before_after      | 100 | 0.82   | 0.82   |   0.82   |    0.82   |
| none              | qtype        | before_last       | 100 | 0.59   | 0.59   |   0.59   |    0.59   |
| none              | qtype        | equal             | 100 | 0.91   | 0.91   |   0.91   |    0.91   |
| none              | qtype        | equal_multi       | 100 | 0.67   | 0.67   |   0.67   |    0.67   |
| none              | qtype        | first_last        | 100 | 0.94   | 0.94   |   0.94   |    0.94   |
| none              | qlabel       | Multiple          | 300 | 0.5733 | 0.5733 |   0.5733 |    0.5733 |
| none              | qlabel       | Single            | 300 | 0.89   | 0.89   |   0.89   |    0.89   |
| none              | answer_type  | entity            | 464 | 0.6616 | 0.6616 |   0.6616 |    0.6616 |
| none              | answer_type  | time              | 136 | 0.9706 | 0.9706 |   0.9706 |    0.9706 |
| none              | reweighted   | test distribution | 600 | 0.7951 | 0.7951 |   0.7951 |    0.7951 |
| tear_window       | all          | all               | 600 | 0.5717 | 0.5717 |   0.5717 |    0.5717 |
| tear_window       | qtype        | after_first       | 100 | 0.09   | 0.09   |   0.09   |    0.09   |
| tear_window       | qtype        | before_after      | 100 | 0.76   | 0.76   |   0.76   |    0.76   |
| tear_window       | qtype        | before_last       | 100 | 0.16   | 0.16   |   0.16   |    0.16   |
| tear_window       | qtype        | equal             | 100 | 0.92   | 0.92   |   0.92   |    0.92   |
| tear_window       | qtype        | equal_multi       | 100 | 0.51   | 0.51   |   0.51   |    0.51   |
| tear_window       | qtype        | first_last        | 100 | 0.99   | 0.99   |   0.99   |    0.99   |
| tear_window       | qlabel       | Multiple          | 300 | 0.2533 | 0.2533 |   0.2533 |    0.2533 |
| tear_window       | qlabel       | Single            | 300 | 0.89   | 0.89   |   0.89   |    0.89   |
| tear_window       | answer_type  | entity            | 464 | 0.4461 | 0.4461 |   0.4461 |    0.4461 |
| tear_window       | answer_type  | time              | 136 | 1      | 1      |   1      |    1      |
| tear_window       | reweighted   | test distribution | 600 | 0.6946 | 0.6946 |   0.6946 |    0.6946 |
| tear_window_top30 | all          | all               | 600 | 0.715  | 0.7167 |   0.7167 |    0.715  |
| tear_window_top30 | qtype        | after_first       | 100 | 0.42   | 0.42   |   0.42   |    0.42   |
| tear_window_top30 | qtype        | before_after      | 100 | 0.84   | 0.84   |   0.84   |    0.84   |
| tear_window_top30 | qtype        | before_last       | 100 | 0.55   | 0.56   |   0.56   |    0.55   |
| tear_window_top30 | qtype        | equal             | 100 | 0.91   | 0.91   |   0.91   |    0.91   |
| tear_window_top30 | qtype        | equal_multi       | 100 | 0.67   | 0.67   |   0.67   |    0.67   |
| tear_window_top30 | qtype        | first_last        | 100 | 0.9    | 0.9    |   0.9    |    0.9    |
| tear_window_top30 | qlabel       | Multiple          | 300 | 0.5467 | 0.55   |   0.55   |    0.5467 |
| tear_window_top30 | qlabel       | Single            | 300 | 0.8833 | 0.8833 |   0.8833 |    0.8833 |
| tear_window_top30 | answer_type  | entity            | 464 | 0.6487 | 0.6509 |   0.6509 |    0.6487 |
| tear_window_top30 | answer_type  | time              | 136 | 0.9412 | 0.9412 |   0.9412 |    0.9412 |
| tear_window_top30 | reweighted   | test distribution | 600 | 0.7823 | 0.7835 |   0.7835 |    0.7823 |

## Paired comparison with the baseline

| arm               | baseline   | group_type   | group             | measure          |   n |   base |   with_arm |    diff |   ci_low |   ci_high |   bootstrap_p |   mcnemar_p |   gains |   losses |
|:------------------|:-----------|:-------------|:------------------|:-----------------|----:|-------:|-----------:|--------:|---------:|----------:|--------------:|------------:|--------:|---------:|
| tear_window       | none       | all          | all               | em               | 600 | 0.7317 |     0.5717 | -0.16   |  -0.1984 |   -0.1217 |        0      |      0      |      30 |      126 |
| tear_window       | none       | all          | all               | sys              | 600 | 0.7317 |     0.5717 | -0.16   |  -0.1984 |   -0.1217 |        0      |      0      |      30 |      126 |
| tear_window       | none       | all          | all               | sys_us           | 600 | 0.7317 |     0.5717 | -0.16   |  -0.1984 |   -0.1217 |        0      |      0      |      30 |      126 |
| tear_window       | none       | all          | all               | em_date          | 600 | 0.7317 |     0.5717 | -0.16   |  -0.1984 |   -0.1217 |        0      |      0      |      30 |      126 |
| tear_window       | none       | all          | all               | shown_has_answer | 600 | 0.9017 |     0.875  | -0.0267 |  -0.0567 |    0.0017 |        0.075  |      0.0894 |      31 |       47 |
| tear_window       | none       | qtype        | after_first       | em               | 100 | 0.46   |     0.09   | -0.37   |  -0.47   |   -0.27   |        0      |      0      |       2 |       39 |
| tear_window       | none       | qtype        | after_first       | sys              | 100 | 0.46   |     0.09   | -0.37   |  -0.47   |   -0.27   |        0      |      0      |       2 |       39 |
| tear_window       | none       | qtype        | after_first       | sys_us           | 100 | 0.46   |     0.09   | -0.37   |  -0.47   |   -0.27   |        0      |      0      |       2 |       39 |
| tear_window       | none       | qtype        | after_first       | em_date          | 100 | 0.46   |     0.09   | -0.37   |  -0.47   |   -0.27   |        0      |      0      |       2 |       39 |
| tear_window       | none       | qtype        | after_first       | shown_has_answer | 100 | 0.75   |     0.76   |  0.01   |  -0.09   |    0.11   |        0.93   |      1      |      13 |       12 |
| tear_window       | none       | qtype        | before_after      | em               | 100 | 0.82   |     0.76   | -0.06   |  -0.17   |    0.05   |        0.333  |      0.3768 |      13 |       19 |
| tear_window       | none       | qtype        | before_after      | sys              | 100 | 0.82   |     0.76   | -0.06   |  -0.17   |    0.05   |        0.333  |      0.3768 |      13 |       19 |
| tear_window       | none       | qtype        | before_after      | sys_us           | 100 | 0.82   |     0.76   | -0.06   |  -0.17   |    0.05   |        0.333  |      0.3768 |      13 |       19 |
| tear_window       | none       | qtype        | before_after      | em_date          | 100 | 0.82   |     0.76   | -0.06   |  -0.17   |    0.05   |        0.333  |      0.3768 |      13 |       19 |
| tear_window       | none       | qtype        | before_after      | shown_has_answer | 100 | 0.99   |     0.98   | -0.01   |  -0.05   |    0.02   |        0.8044 |      1      |       1 |        2 |
| tear_window       | none       | qtype        | before_last       | em               | 100 | 0.59   |     0.16   | -0.43   |  -0.53   |   -0.33   |        0      |      0      |       2 |       45 |
| tear_window       | none       | qtype        | before_last       | sys              | 100 | 0.59   |     0.16   | -0.43   |  -0.53   |   -0.33   |        0      |      0      |       2 |       45 |
| tear_window       | none       | qtype        | before_last       | sys_us           | 100 | 0.59   |     0.16   | -0.43   |  -0.53   |   -0.33   |        0      |      0      |       2 |       45 |
| tear_window       | none       | qtype        | before_last       | em_date          | 100 | 0.59   |     0.16   | -0.43   |  -0.53   |   -0.33   |        0      |      0      |       2 |       45 |
| tear_window       | none       | qtype        | before_last       | shown_has_answer | 100 | 0.83   |     0.8    | -0.03   |  -0.13   |    0.07   |        0.6108 |      0.6892 |      11 |       14 |
| tear_window       | none       | qtype        | equal             | em               | 100 | 0.91   |     0.92   |  0.01   |   0      |    0.03   |        0.7268 |      1      |       1 |        0 |
| tear_window       | none       | qtype        | equal             | sys              | 100 | 0.91   |     0.92   |  0.01   |   0      |    0.03   |        0.7268 |      1      |       1 |        0 |
| tear_window       | none       | qtype        | equal             | sys_us           | 100 | 0.91   |     0.92   |  0.01   |   0      |    0.03   |        0.7268 |      1      |       1 |        0 |
| tear_window       | none       | qtype        | equal             | em_date          | 100 | 0.91   |     0.92   |  0.01   |   0      |    0.03   |        0.7268 |      1      |       1 |        0 |
| tear_window       | none       | qtype        | equal             | shown_has_answer | 100 | 0.95   |     0.96   |  0.01   |   0      |    0.03   |        0.7268 |      1      |       1 |        0 |
| tear_window       | none       | qtype        | equal_multi       | em               | 100 | 0.67   |     0.51   | -0.16   |  -0.26   |   -0.06   |        0.0038 |      0.0062 |       7 |       23 |
| tear_window       | none       | qtype        | equal_multi       | sys              | 100 | 0.67   |     0.51   | -0.16   |  -0.26   |   -0.06   |        0.0038 |      0.0062 |       7 |       23 |
| tear_window       | none       | qtype        | equal_multi       | sys_us           | 100 | 0.67   |     0.51   | -0.16   |  -0.26   |   -0.06   |        0.0038 |      0.0062 |       7 |       23 |
| tear_window       | none       | qtype        | equal_multi       | em_date          | 100 | 0.67   |     0.51   | -0.16   |  -0.26   |   -0.06   |        0.0038 |      0.0062 |       7 |       23 |
| tear_window       | none       | qtype        | equal_multi       | shown_has_answer | 100 | 0.91   |     0.76   | -0.15   |  -0.24   |   -0.06   |        0.0014 |      0.0026 |       4 |       19 |
| tear_window       | none       | qtype        | first_last        | em               | 100 | 0.94   |     0.99   |  0.05   |   0.01   |    0.1    |        0.0118 |      0.0625 |       5 |        0 |
| tear_window       | none       | qtype        | first_last        | sys              | 100 | 0.94   |     0.99   |  0.05   |   0.01   |    0.1    |        0.0118 |      0.0625 |       5 |        0 |
| tear_window       | none       | qtype        | first_last        | sys_us           | 100 | 0.94   |     0.99   |  0.05   |   0.01   |    0.1    |        0.0118 |      0.0625 |       5 |        0 |
| tear_window       | none       | qtype        | first_last        | em_date          | 100 | 0.94   |     0.99   |  0.05   |   0.01   |    0.1    |        0.0118 |      0.0625 |       5 |        0 |
| tear_window       | none       | qtype        | first_last        | shown_has_answer | 100 | 0.98   |     0.99   |  0.01   |   0      |    0.03   |        0.7266 |      1      |       1 |        0 |
| tear_window       | none       | qlabel       | Multiple          | em               | 300 | 0.5733 |     0.2533 | -0.32   |  -0.38   |   -0.26   |        0      |      0      |      11 |      107 |
| tear_window       | none       | qlabel       | Multiple          | sys              | 300 | 0.5733 |     0.2533 | -0.32   |  -0.38   |   -0.26   |        0      |      0      |      11 |      107 |
| tear_window       | none       | qlabel       | Multiple          | sys_us           | 300 | 0.5733 |     0.2533 | -0.32   |  -0.38   |   -0.26   |        0      |      0      |      11 |      107 |
| tear_window       | none       | qlabel       | Multiple          | em_date          | 300 | 0.5733 |     0.2533 | -0.32   |  -0.38   |   -0.26   |        0      |      0      |      11 |      107 |
| tear_window       | none       | qlabel       | Multiple          | shown_has_answer | 300 | 0.83   |     0.7733 | -0.0567 |  -0.1133 |   -0.0033 |        0.048  |      0.0611 |      28 |       45 |
| tear_window       | none       | qlabel       | Single            | em               | 300 | 0.89   |     0.89   |  0      |  -0.04   |    0.04   |        1      |      0.8711 |      19 |       19 |
| tear_window       | none       | qlabel       | Single            | sys              | 300 | 0.89   |     0.89   |  0      |  -0.04   |    0.04   |        1      |      0.8711 |      19 |       19 |
| tear_window       | none       | qlabel       | Single            | sys_us           | 300 | 0.89   |     0.89   |  0      |  -0.04   |    0.04   |        1      |      0.8711 |      19 |       19 |
| tear_window       | none       | qlabel       | Single            | em_date          | 300 | 0.89   |     0.89   |  0      |  -0.04   |    0.04   |        1      |      0.8711 |      19 |       19 |
| tear_window       | none       | qlabel       | Single            | shown_has_answer | 300 | 0.9733 |     0.9767 |  0.0033 |  -0.01   |    0.0167 |        0.8246 |      1      |       3 |        2 |
| tear_window       | none       | answer_type  | entity            | em               | 464 | 0.6616 |     0.4461 | -0.2155 |  -0.2629 |   -0.1659 |        0      |      0      |      26 |      126 |
| tear_window       | none       | answer_type  | entity            | sys              | 464 | 0.6616 |     0.4461 | -0.2155 |  -0.2629 |   -0.1659 |        0      |      0      |      26 |      126 |
| tear_window       | none       | answer_type  | entity            | sys_us           | 464 | 0.6616 |     0.4461 | -0.2155 |  -0.2629 |   -0.1659 |        0      |      0      |      26 |      126 |
| tear_window       | none       | answer_type  | entity            | em_date          | 464 | 0.6616 |     0.4461 | -0.2155 |  -0.2629 |   -0.1659 |        0      |      0      |      26 |      126 |
| tear_window       | none       | answer_type  | entity            | shown_has_answer | 464 | 0.8728 |     0.8384 | -0.0345 |  -0.0711 |    0.0022 |        0.0778 |      0.0894 |      31 |       47 |
| tear_window       | none       | answer_type  | time              | em               | 136 | 0.9706 |     1      |  0.0294 |   0.0074 |    0.0588 |        0.036  |      0.125  |       4 |        0 |
| tear_window       | none       | answer_type  | time              | sys              | 136 | 0.9706 |     1      |  0.0294 |   0.0074 |    0.0588 |        0.036  |      0.125  |       4 |        0 |
| tear_window       | none       | answer_type  | time              | sys_us           | 136 | 0.9706 |     1      |  0.0294 |   0.0074 |    0.0588 |        0.036  |      0.125  |       4 |        0 |
| tear_window       | none       | answer_type  | time              | em_date          | 136 | 0.9706 |     1      |  0.0294 |   0.0074 |    0.0588 |        0.036  |      0.125  |       4 |        0 |
| tear_window       | none       | answer_type  | time              | shown_has_answer | 136 | 1      |     1      |  0      |   0      |    0      |        1      |      1      |       0 |        0 |
| tear_window       | none       | reweighted   | test distribution | em               | 600 | 0.7951 |     0.6946 | -0.1005 |  -0.1309 |   -0.071  |      nan      |    nan      |     nan |      nan |
| tear_window       | none       | reweighted   | test distribution | sys              | 600 | 0.7951 |     0.6946 | -0.1005 |  -0.1309 |   -0.071  |      nan      |    nan      |     nan |      nan |
| tear_window       | none       | reweighted   | test distribution | sys_us           | 600 | 0.7951 |     0.6946 | -0.1005 |  -0.1309 |   -0.071  |      nan      |    nan      |     nan |      nan |
| tear_window       | none       | reweighted   | test distribution | em_date          | 600 | 0.7951 |     0.6946 | -0.1005 |  -0.1309 |   -0.071  |      nan      |    nan      |     nan |      nan |
| tear_window_top30 | none       | all          | all               | em               | 600 | 0.7317 |     0.715  | -0.0167 |  -0.04   |    0.005  |        0.1658 |      0.1939 |      19 |       29 |
| tear_window_top30 | none       | all          | all               | sys              | 600 | 0.7317 |     0.7167 | -0.015  |  -0.0383 |    0.0067 |        0.2202 |      0.2531 |      20 |       29 |
| tear_window_top30 | none       | all          | all               | sys_us           | 600 | 0.7317 |     0.7167 | -0.015  |  -0.0383 |    0.0067 |        0.2202 |      0.2531 |      20 |       29 |
| tear_window_top30 | none       | all          | all               | em_date          | 600 | 0.7317 |     0.715  | -0.0167 |  -0.04   |    0.005  |        0.1658 |      0.1939 |      19 |       29 |
| tear_window_top30 | none       | all          | all               | shown_has_answer | 600 | 0.9017 |     0.8933 | -0.0083 |  -0.02   |    0.0033 |        0.196  |      0.2668 |       4 |        9 |
| tear_window_top30 | none       | qtype        | after_first       | em               | 100 | 0.46   |     0.42   | -0.04   |  -0.12   |    0.04   |        0.4094 |      0.4807 |       7 |       11 |
| tear_window_top30 | none       | qtype        | after_first       | sys              | 100 | 0.46   |     0.42   | -0.04   |  -0.12   |    0.04   |        0.4094 |      0.4807 |       7 |       11 |
| tear_window_top30 | none       | qtype        | after_first       | sys_us           | 100 | 0.46   |     0.42   | -0.04   |  -0.12   |    0.04   |        0.4094 |      0.4807 |       7 |       11 |
| tear_window_top30 | none       | qtype        | after_first       | em_date          | 100 | 0.46   |     0.42   | -0.04   |  -0.12   |    0.04   |        0.4094 |      0.4807 |       7 |       11 |
| tear_window_top30 | none       | qtype        | after_first       | shown_has_answer | 100 | 0.75   |     0.71   | -0.04   |  -0.1    |    0.01   |        0.2002 |      0.2891 |       2 |        6 |
| tear_window_top30 | none       | qtype        | before_after      | em               | 100 | 0.82   |     0.84   |  0.02   |  -0.03   |    0.07   |        0.5312 |      0.6875 |       4 |        2 |
| tear_window_top30 | none       | qtype        | before_after      | sys              | 100 | 0.82   |     0.84   |  0.02   |  -0.03   |    0.07   |        0.5312 |      0.6875 |       4 |        2 |
| tear_window_top30 | none       | qtype        | before_after      | sys_us           | 100 | 0.82   |     0.84   |  0.02   |  -0.03   |    0.07   |        0.5312 |      0.6875 |       4 |        2 |
| tear_window_top30 | none       | qtype        | before_after      | em_date          | 100 | 0.82   |     0.84   |  0.02   |  -0.03   |    0.07   |        0.5312 |      0.6875 |       4 |        2 |
| tear_window_top30 | none       | qtype        | before_after      | shown_has_answer | 100 | 0.99   |     0.99   |  0      |   0      |    0      |        1      |      1      |       0 |        0 |
| tear_window_top30 | none       | qtype        | before_last       | em               | 100 | 0.59   |     0.55   | -0.04   |  -0.11   |    0.03   |        0.29   |      0.3877 |       4 |        8 |
| tear_window_top30 | none       | qtype        | before_last       | sys              | 100 | 0.59   |     0.56   | -0.03   |  -0.1    |    0.04   |        0.4674 |      0.5811 |       5 |        8 |
| tear_window_top30 | none       | qtype        | before_last       | sys_us           | 100 | 0.59   |     0.56   | -0.03   |  -0.1    |    0.04   |        0.4674 |      0.5811 |       5 |        8 |
| tear_window_top30 | none       | qtype        | before_last       | em_date          | 100 | 0.59   |     0.55   | -0.04   |  -0.11   |    0.03   |        0.29   |      0.3877 |       4 |        8 |
| tear_window_top30 | none       | qtype        | before_last       | shown_has_answer | 100 | 0.83   |     0.83   |  0      |  -0.04   |    0.04   |        1      |      1      |       2 |        2 |
| tear_window_top30 | none       | qtype        | equal             | em               | 100 | 0.91   |     0.91   |  0      |   0      |    0      |        1      |      1      |       0 |        0 |
| tear_window_top30 | none       | qtype        | equal             | sys              | 100 | 0.91   |     0.91   |  0      |   0      |    0      |        1      |      1      |       0 |        0 |
| tear_window_top30 | none       | qtype        | equal             | sys_us           | 100 | 0.91   |     0.91   |  0      |   0      |    0      |        1      |      1      |       0 |        0 |
| tear_window_top30 | none       | qtype        | equal             | em_date          | 100 | 0.91   |     0.91   |  0      |   0      |    0      |        1      |      1      |       0 |        0 |
| tear_window_top30 | none       | qtype        | equal             | shown_has_answer | 100 | 0.95   |     0.95   |  0      |   0      |    0      |        1      |      1      |       0 |        0 |
| tear_window_top30 | none       | qtype        | equal_multi       | em               | 100 | 0.67   |     0.67   |  0      |  -0.05   |    0.05   |        1      |      1      |       3 |        3 |
| tear_window_top30 | none       | qtype        | equal_multi       | sys              | 100 | 0.67   |     0.67   |  0      |  -0.05   |    0.05   |        1      |      1      |       3 |        3 |
| tear_window_top30 | none       | qtype        | equal_multi       | sys_us           | 100 | 0.67   |     0.67   |  0      |  -0.05   |    0.05   |        1      |      1      |       3 |        3 |
| tear_window_top30 | none       | qtype        | equal_multi       | em_date          | 100 | 0.67   |     0.67   |  0      |  -0.05   |    0.05   |        1      |      1      |       3 |        3 |
| tear_window_top30 | none       | qtype        | equal_multi       | shown_has_answer | 100 | 0.91   |     0.9    | -0.01   |  -0.03   |    0      |        0.7058 |      1      |       0 |        1 |
| tear_window_top30 | none       | qtype        | first_last        | em               | 100 | 0.94   |     0.9    | -0.04   |  -0.09   |    0      |        0.137  |      0.2188 |       1 |        5 |
| tear_window_top30 | none       | qtype        | first_last        | sys              | 100 | 0.94   |     0.9    | -0.04   |  -0.09   |    0      |        0.137  |      0.2188 |       1 |        5 |
| tear_window_top30 | none       | qtype        | first_last        | sys_us           | 100 | 0.94   |     0.9    | -0.04   |  -0.09   |    0      |        0.137  |      0.2188 |       1 |        5 |
| tear_window_top30 | none       | qtype        | first_last        | em_date          | 100 | 0.94   |     0.9    | -0.04   |  -0.09   |    0      |        0.137  |      0.2188 |       1 |        5 |
| tear_window_top30 | none       | qtype        | first_last        | shown_has_answer | 100 | 0.98   |     0.98   |  0      |   0      |    0      |        1      |      1      |       0 |        0 |
| tear_window_top30 | none       | qlabel       | Multiple          | em               | 300 | 0.5733 |     0.5467 | -0.0267 |  -0.0667 |    0.0133 |        0.2064 |      0.2433 |      14 |       22 |
| tear_window_top30 | none       | qlabel       | Multiple          | sys              | 300 | 0.5733 |     0.55   | -0.0233 |  -0.0633 |    0.0167 |        0.2834 |      0.3239 |      15 |       22 |
| tear_window_top30 | none       | qlabel       | Multiple          | sys_us           | 300 | 0.5733 |     0.55   | -0.0233 |  -0.0633 |    0.0167 |        0.2834 |      0.3239 |      15 |       22 |
| tear_window_top30 | none       | qlabel       | Multiple          | em_date          | 300 | 0.5733 |     0.5467 | -0.0267 |  -0.0667 |    0.0133 |        0.2064 |      0.2433 |      14 |       22 |
| tear_window_top30 | none       | qlabel       | Multiple          | shown_has_answer | 300 | 0.83   |     0.8133 | -0.0167 |  -0.04   |    0.0067 |        0.1978 |      0.2668 |       4 |        9 |
| tear_window_top30 | none       | qlabel       | Single            | em               | 300 | 0.89   |     0.8833 | -0.0067 |  -0.03   |    0.0167 |        0.673  |      0.7744 |       5 |        7 |
| tear_window_top30 | none       | qlabel       | Single            | sys              | 300 | 0.89   |     0.8833 | -0.0067 |  -0.03   |    0.0167 |        0.673  |      0.7744 |       5 |        7 |
| tear_window_top30 | none       | qlabel       | Single            | sys_us           | 300 | 0.89   |     0.8833 | -0.0067 |  -0.03   |    0.0167 |        0.673  |      0.7744 |       5 |        7 |
| tear_window_top30 | none       | qlabel       | Single            | em_date          | 300 | 0.89   |     0.8833 | -0.0067 |  -0.03   |    0.0167 |        0.673  |      0.7744 |       5 |        7 |
| tear_window_top30 | none       | qlabel       | Single            | shown_has_answer | 300 | 0.9733 |     0.9733 |  0      |   0      |    0      |        1      |      1      |       0 |        0 |
| tear_window_top30 | none       | answer_type  | entity            | em               | 464 | 0.6616 |     0.6487 | -0.0129 |  -0.0409 |    0.0151 |        0.3882 |      0.4404 |      18 |       24 |
| tear_window_top30 | none       | answer_type  | entity            | sys              | 464 | 0.6616 |     0.6509 | -0.0108 |  -0.0388 |    0.0172 |        0.4902 |      0.5419 |      19 |       24 |
| tear_window_top30 | none       | answer_type  | entity            | sys_us           | 464 | 0.6616 |     0.6509 | -0.0108 |  -0.0388 |    0.0172 |        0.4902 |      0.5419 |      19 |       24 |
| tear_window_top30 | none       | answer_type  | entity            | em_date          | 464 | 0.6616 |     0.6487 | -0.0129 |  -0.0409 |    0.0151 |        0.3882 |      0.4404 |      18 |       24 |
| tear_window_top30 | none       | answer_type  | entity            | shown_has_answer | 464 | 0.8728 |     0.8621 | -0.0108 |  -0.0259 |    0.0043 |        0.2108 |      0.2668 |       4 |        9 |
| tear_window_top30 | none       | answer_type  | time              | em               | 136 | 0.9706 |     0.9412 | -0.0294 |  -0.0662 |    0      |        0.133  |      0.2188 |       1 |        5 |
| tear_window_top30 | none       | answer_type  | time              | sys              | 136 | 0.9706 |     0.9412 | -0.0294 |  -0.0662 |    0      |        0.133  |      0.2188 |       1 |        5 |
| tear_window_top30 | none       | answer_type  | time              | sys_us           | 136 | 0.9706 |     0.9412 | -0.0294 |  -0.0662 |    0      |        0.133  |      0.2188 |       1 |        5 |
| tear_window_top30 | none       | answer_type  | time              | em_date          | 136 | 0.9706 |     0.9412 | -0.0294 |  -0.0662 |    0      |        0.133  |      0.2188 |       1 |        5 |
| tear_window_top30 | none       | answer_type  | time              | shown_has_answer | 136 | 1      |     1      |  0      |   0      |    0      |        1      |      1      |       0 |        0 |
| tear_window_top30 | none       | reweighted   | test distribution | em               | 600 | 0.7951 |     0.7823 | -0.0128 |  -0.0311 |    0.0055 |      nan      |    nan      |     nan |      nan |
| tear_window_top30 | none       | reweighted   | test distribution | sys              | 600 | 0.7951 |     0.7835 | -0.0116 |  -0.03   |    0.0069 |      nan      |    nan      |     nan |      nan |
| tear_window_top30 | none       | reweighted   | test distribution | sys_us           | 600 | 0.7951 |     0.7835 | -0.0116 |  -0.03   |    0.0069 |      nan      |    nan      |     nan |      nan |
| tear_window_top30 | none       | reweighted   | test distribution | em_date          | 600 | 0.7951 |     0.7823 | -0.0128 |  -0.0311 |    0.0055 |      nan      |    nan      |     nan |      nan |

## Process diagnostics

| arm               |   n |   answered |   valid_format |   searches_per_question |   search_calls_changed |   questions_with_changed_call |   shown_facts_contain_gold |   cap_hits |   truncated_contexts |   new_tokens_per_question |   secs_per_question |   fully_cached_trajectories |
|:------------------|----:|-----------:|---------------:|------------------------:|-----------------------:|------------------------------:|---------------------------:|-----------:|---------------------:|--------------------------:|--------------------:|----------------------------:|
| none              | 600 |     0.9667 |         0.93   |                  1.5917 |                 0      |                        0      |                     0.9017 |         22 |                    0 |                   362.588 |            312.472  |                           0 |
| tear_window       | 600 |     0.8183 |         0.7317 |                  1.74   |                 0.9531 |                        0.92   |                     0.875  |         64 |                    0 |                   520.892 |            228.837  |                          48 |
| tear_window_top30 | 600 |     0.975  |         0.9283 |                  1.5733 |                 0.9428 |                        0.9183 |                     0.8933 |         28 |                    1 |                   384.083 |             40.0478 |                          49 |
