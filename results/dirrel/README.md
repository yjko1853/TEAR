# 방향 규칙(D)과 관계 단서 규칙(C) 결과 요약 (2026-12-20)

등록문 `results/prereg_dirrel.md`(22:19 등록, 결과 절은 실행 뒤 덧붙임). 코드 `tear/rerank/dirrel.py`, `scripts/55_dirrel_devy_sample.py`, `scripts/56_dirrel_eval.py`, `logs/build_dirrel_devy.sh`, `logs/run_dirrel.sh`.

| 데이터 | TEAR+GC | +D+C | +D+C+R1 |
|---|---|---|---|
| 설계 dev(devx 7,200) | 0.820 | 0.853 | 0.864 |
| 검증 dev(devy 6,001, 설계에 안 씀) | 0.832 | 0.854 | 0.864 |
| ICEWS18 dev 1,200 | 0.844 | 0.856 | 0.854 |
| **시험 MultiTQ all-mpnet** | 0.822 | **0.847** (+0.025, 1,433/78) | 0.858 |
| **시험 MultiTQ bge** | 0.847 | **0.864** (+0.017, 995/66) | 0.875 |
| 시험 ICEWS18 6,000 | 0.846 | 0.860 | 0.860 |
| 시험 바꿔 쓴 질문 600 | 0.503 | 0.505 | 0.532 |

시험 날짜 답: all-mpnet 0.861 → 0.930, bge 0.894 → 0.942. 파일: `<ds>_<split>_{llmfree,pairs,changed,mask_rates}.csv`.

정정(12-20 23:30): bge +D+C+R1은 0.87546이라 반올림하면 0.875이다(처음에 0.876으로 적었음). all-mpnet 차이의 95% 구간 하한은 0.02345로 0.023이다.
