# B1 주제 개체 부분그래프 기준선 결과 (2026-12-22)

등록문 `results/prereg_review_baselines.md`의 **B1**(23:05 등록, 코드 작성 전). B2는 이 폴더와 무관하다.
코드 `scripts/58_entity_subgraph_baseline.py`(numpy만 사용, torch·faiss·GPU 없음).

```
.venv/bin/python -I scripts/58_entity_subgraph_baseline.py build    # 23:10:44–23:11:53, 68 s (점검 18 s 포함), logs/entity_subgraph_build.log
.venv/bin/python -I scripts/58_entity_subgraph_baseline.py report   # 23:20:42–23:23:08, 145 s, logs/entity_subgraph_report.log
```

## 무엇을 만들었나

- `entsub_hardwindow_date`: 질문의 주제 개체(규칙 라벨 `slots_rule_v2.json`의 `topic_entity`가 KG 어휘에 그대로 있으면 채택,
  `kgexec.resolve_inputs`와 같은 판정, 정답 주석 미사용)를 주어나 목적어로 가진 KG 사실 전부를 후보로 하고,
  질문 임베딩과 사실 임베딩의 코사인(두 임베딩 모두 단위 길이라 내적과 같음)으로 정렬한 뒤 `hardwindow_date`의 유효 구간
  (본문 또는 접지된 앵커의 before/after 날짜, 같은 기간 구간, 명시 기간)을 `baselines.hardwindow_scores`로 적용했다
  (구간 밖 사실은 유효 사실 뒤로).
- `entsub_chrono_date`: 위 목록에서 first/last 단서가 있는 질문(`chrono_direction`, 24,158문항)만 유효 사실 중 가장 비슷한
  30개를 `chrono_perm`으로 날짜순 정렬(first 오름차순, last 내림차순, 같은 날짜는 유사도 순).
- 저장: `cache/multitq_orig/rerank/entsub_{hardwindow,chrono}_date_rule_v2_ground_exact_anydate_top30_ids.npy`
  (int32, 54,584×30, `question_order.json` 순서).

## 실행 중 점검(모두 통과)

1. 여기서 계산한 구간과 단서 방향이 `build_features`(logs/run_date_window.sh의 인자)의 `window_date`·`chrono_dir`과
   모든 질문의 풀 후보 1,000개 전부에서 같다.
2. 그 구간으로 `hardwindow_scores`를 풀에 적용하면 저장된 `hardwindow_date` 목록이 행 단위로 똑같이 재현된다.
3. 평가기(`scripts/41_kgx_eval.py`·`50_promote_gc_llmfree.py`의 LLM-free Hit@1과 첫 정답 사실 순위 기반 coverage@15)가
   저장값을 그대로 재현한다: `kgx0_tear_window_date_dr` Hit@1 0.846750(Multiple 0.750191, results/dirrel),
   `hardwindow_date` 0.398065 / coverage@15 0.757438(results/date_window), `kgx0_hardwindow_date` 0.787648 / 0.930346
   (results/promote_gc). 참고 행 `chrono`의 coverage@15 0.554906도 `results/multitq_orig_coverage_main_...csv`와 같다.
4. (별도 확인, 스크립트 밖) 무작위 61문항을 float64 내적과 전체 lexsort로 독립 계산한 목록이 두 설정 모두 저장 목록과 일치.

## 대체·부분그래프 통계(`build_stats.json`, 문항별 `build_per_question.csv`)

- 주제 개체 미해결로 `hardwindow_date` 목록을 그대로 쓴 문항: **1개**(quid 3027645, 규칙 라벨의 topic이 빈 문자열,
  `topic_source = none`). 나머지 54,583문항은 1,733개 주제 개체로 해결.
- 부분그래프 크기: 평균 16,316, 중앙값 5,334, 최대 52,890(China). 30개 미만 2,314문항, 15개 미만 1,302문항.
- 유효 사실이 하나도 없는 문항 16개(목록은 유사도 순 그대로). first/last 단서 문항 중 유효 사실이 30개 미만이라 그 수만큼만
  정렬한 문항 1,435개(그중 0개라 정렬하지 않은 문항 2개).

## 등록문에 정해지지 않아 여기서 정한 것

- **30개 미만 부분그래프의 빈자리**: `hardwindow_date` 목록에서 아직 없는 사실을 순서대로 채웠다(2,314문항).
  이 채움을 빼고 부분그래프 사실만 센 coverage@15도 `summary.csv`의 `coverage15_subgraph_only`로 주었다
  (전체 0.7819 / 0.7500, 채움 포함 0.7834 / 0.7515). Hit@1은 채움의 영향을 받지 않는다(빈 부분그래프 없음).
- **유효 사실이 30개 미만일 때 날짜 정렬 범위**: 유효 사실만(P = min(30, 유효 수)) 정렬하고 구간 밖 사실은 뒤에 둔다.
- **동점**: 같은 코사인은 사실 번호 오름차순(안정 정렬).
- **주제 개체 판정**: `resolve_inputs`의 개체 판정(라벨이 KG 어휘에 있음)만 따랐고, 답 슬롯이 subject/object여야 한다는
  조회 적용 조건은 B1에 필요 없어 적용하지 않았다(시각 답 질문도 부분그래프 사용).
- **검정 함수**: `tear/evaluation/significance.py`의 `paired_bootstrap`(10,000회, seed 0)과 `mcnemar`(불일치 쌍 25 미만이면
  정확 이항검정, 아니면 연속성 보정 카이제곱; 이번 132개 비교 중 정확검정은 1개). 이전 스크립트의 `sig`와 절차는 같고
  부트스트랩 난수를 나눠 뽑는 단위만 달라 구간 끝자리가 그 방식과 다를 수 있다. p = 0은 배정밀도 아래(1e-300 미만).

## 주요 결과(54,584문항, coverage@15 / LLM-free Hit@1)

| 설정 | 전체 | Single | Multiple | 개체 답 | 시각 답 |
|---|---|---|---|---|---|
| entsub_hardwindow_date | 0.7834 / 0.4092 | 0.9386 / 0.5529 | 0.3997 / 0.0541 | 0.7138 / 0.2788 | 0.9529 / 0.7270 |
| entsub_chrono_date | 0.7515 / 0.3379 | 0.8705 / 0.4278 | 0.4573 / 0.1155 | 0.7383 / 0.3055 | 0.7836 / 0.4167 |
| hardwindow_date (Hard window + date) | 0.7574 / 0.3981 | 0.9163 / 0.5393 | 0.3648 / 0.0488 | 0.6706 / 0.2580 | 0.9690 / 0.7394 |
| kgx0_hardwindow_date (Hard window + GC) | 0.9303 / 0.7876 | 0.9684 / 0.8049 | 0.8363 / 0.7449 | 0.9145 / 0.8074 | 0.9690 / 0.7394 |
| kgx0_tear_window_date_dr (TEAR+GC+DR) | 0.9533 / 0.8467 | 0.9858 / 0.8858 | 0.8730 / 0.7502 | 0.9371 / 0.8127 | 0.9929 / 0.9297 |
| chrono (참고: 풀 위 Chronological sort) | 0.5549 / 0.1870 | 0.6811 / 0.2480 | 0.2430 / 0.0361 | 0.4690 / 0.0968 | 0.7642 / 0.4066 |

질문 유형별 값은 `summary.csv`(group_type = qtype).

## 짝 비교(B1 − 비교 설정, 95% 부트스트랩 구간, McNemar p, 얻은/잃은 문항)

| B1 설정 | 비교 | 지표 | 묶음 | 차 | 95% 구간 | p | 얻음 | 잃음 |
|---|---|---|---|---|---|---|---|---|
| entsub_hardwindow_date | hardwindow_date | Hit@1 | 전체 | +0.0112 | [+0.0097, +0.0126] | 3.2e-50 | 1140 | 530 |
| entsub_hardwindow_date | hardwindow_date | Hit@1 | Multiple | +0.0053 | [+0.0037, +0.0069] | 5.7e-10 | 129 | 46 |
| entsub_hardwindow_date | kgx0_hardwindow_date | Hit@1 | 전체 | −0.3784 | [−0.3826, −0.3742] | 0 | 385 | 21040 |
| entsub_hardwindow_date | kgx0_hardwindow_date | Hit@1 | Multiple | −0.6908 | [−0.6982, −0.6833] | 0 | 86 | 10946 |
| entsub_hardwindow_date | kgx0_tear_window_date_dr | Hit@1 | 전체 | −0.4375 | [−0.4418, −0.4332] | 0 | 382 | 24263 |
| entsub_hardwindow_date | kgx0_tear_window_date_dr | Hit@1 | Multiple | −0.6961 | [−0.7036, −0.6886] | 0 | 89 | 11032 |
| entsub_chrono_date | hardwindow_date | Hit@1 | 전체 | −0.0602 | [−0.0636, −0.0568] | 7.6e-257 | 2961 | 6247 |
| entsub_chrono_date | hardwindow_date | Hit@1 | Multiple | +0.0667 | [+0.0616, +0.0719] | 5.6e-136 | 1416 | 367 |
| entsub_chrono_date | kgx0_hardwindow_date | Hit@1 | 전체 | −0.4498 | [−0.4543, −0.4454] | 0 | 876 | 25427 |
| entsub_chrono_date | kgx0_hardwindow_date | Hit@1 | Multiple | −0.6294 | [−0.6372, −0.6216] | 0 | 118 | 10012 |
| entsub_chrono_date | kgx0_tear_window_date_dr | Hit@1 | 전체 | −0.5089 | [−0.5133, −0.5046] | 0 | 363 | 28140 |
| entsub_chrono_date | kgx0_tear_window_date_dr | Hit@1 | Multiple | −0.6347 | [−0.6426, −0.6268] | 0 | 105 | 10082 |
| entsub_hardwindow_date | hardwindow_date | cov@15 | 전체 | +0.0260 | [+0.0239, +0.0279] | 2.9e-146 | 2220 | 803 |
| entsub_hardwindow_date | kgx0_hardwindow_date | cov@15 | 전체 | −0.1469 | [−0.1501, −0.1438] | 0 | 302 | 8323 |
| entsub_hardwindow_date | kgx0_tear_window_date_dr | cov@15 | 전체 | −0.1699 | [−0.1732, −0.1666] | 0 | 245 | 9521 |
| entsub_chrono_date | hardwindow_date | cov@15 | 전체 | −0.0060 | [−0.0091, −0.0030] | 1.2e-04 | 3397 | 3722 |
| entsub_chrono_date | kgx0_hardwindow_date | cov@15 | 전체 | −0.1789 | [−0.1823, −0.1754] | 0 | 495 | 10258 |
| entsub_chrono_date | kgx0_tear_window_date_dr | cov@15 | 전체 | −0.2019 | [−0.2053, −0.1983] | 0 | 278 | 11296 |

Single, 질문 유형, 답 유형별 비교와 coverage@15의 Multiple 비교는 `paired.csv`.

요약: 두 B1 설정 모두 TEAR+GC+DR(0.847)과 Hard window + GC(0.788)에 크게 못 미친다(Hit@1 −0.38~−0.51).
부분그래프 + 구간은 같은 구간을 풀에 적용한 `hardwindow_date`보다 Hit@1 +0.011, coverage@15 +0.026 높다. 날짜 정렬을
더한 `entsub_chrono_date`는 `hardwindow_date`보다 Multiple 질문에서 +0.067이지만, first_last(부분그래프 + 구간의 0.621 →
0.157)와 시각 답 질문(0.727 → 0.417)에서 크게 잃어 전체로는 −0.060이다.

## 파일

- `summary.csv`: 설정 × 묶음(overall, Single/Multiple, 질문 유형 6개, 답 유형 2개): n, coverage15, llmfree_hit1,
  (B1만) coverage15_subgraph_only
- `paired.csv`: B1 설정 × 비교 설정 3개 × 지표 2개(llmfree_hit1, coverage15) × 묶음 11개: base, var, diff, ci_low, ci_high,
  mcnemar_p, mcnemar_method, gains, losses
- `per_question.csv`: 문항별 각 설정의 Hit@1 정오와 첫 정답 사실 순위(99 = 상위 30에 없음)
- `build_stats.json`, `build_per_question.csv`: 대체 문항, 부분그래프 크기, 유효 사실 수, 정렬 범위, 채운 수
