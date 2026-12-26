# 날짜 답 질문의 오답 분석 (개발 문항, 2026-12-20)

목적: TEAR+GC에서 가장 약한 날짜 답 질문(시험 집합의 29.1%, 15,884문항; LLM 없는 1위 사실 0.861, bge 0.894, 상위 시스템 0.94~0.97)의 오답 원인을 시험 문항을 보지 않고 찾는다.

자료: 개발 문항 7,200개(`cache/multitq_orig/questions_devx.json`) 가운데 날짜 답 2,168개(equal 600, first_last 1,568).
목록은 `cache/multitq_orig/rerank_devx/tear_window_date_rule_v2_ground_exact_anydate_top30_ids.npy`.
그룹 완성은 개체 답에만 쓰므로 날짜 답에서는 TEAR+GC와 `tear_window_date`의 1위가 같다(시험 표에서도 둘 다 0.861).
실행: `tear-revision/`에서 `.venv/bin/python results/time_err_dev/time_err_dev.py <출력.csv>`, `time_err_dir.py`.

## 결과

- 개발 문항 정답률 0.874(equal 0.895, first_last 0.865), 오답 274개.
- 단위(연·월·일)를 잘못 읽은 오답은 없음. 답 슬롯을 날짜가 아닌 것으로 읽은 오답 13개(0.6%).
- 오답의 83.6%는 정답 날짜를 가진, 질문 속 개체의 사실이 상위 15개 안에 있음. 순서만 고치면 이론상 날짜 답 정답률을 약 0.98까지 올릴 수 있다는 상한.
- 자동 분류(`time_err_dev.csv`의 `cls`): 같은 두 개체 사이 다른 관계의 사실이 정답 날짜를 가짐 176, 질문 개체는 맞고 상대나 관계가 다름 42, 같은 사건의 다른 발생 날짜 29, 슬롯 오류 13, 1위 사실에 질문 개체 없음 14.
- 방향(주어와 목적어가 뒤바뀜) 검사(`time_err_dir.py`): 1위 사실을 뒤집은 사건 (o, r, s)가 정답 날짜를 가진 오답 70개(first_last 51, equal 19). first_last에서는 그 가운데 49개가 뒤집은 사건의 처음 또는 마지막 날짜를 고르면 정답이 됨. 뒤집은 사실이 상위 15개 안에 있는 경우 66개.
- 무작위 30개를 직접 읽은 분류(관계가 겹치는 경우가 있어 대략): 주어와 목적어가 뒤바뀜 13~15, 관계 선택 오류 약 9(질문은 optimistic/negative comments인데 1위는 Make statement, "want to / intention"인데 1위는 Engage in …, request인데 Make a visit, optimistic과 pessimistic 혼동 등), 개체 변형 약 3(Foreign Affairs (Malaysia) 대신 Malaysia 등), 나머지는 같은 사건의 여러 날짜, 슬롯 오류, 전혀 다른 개체.

## 해석과 다음 단계(설계는 개발 문항에서만)

1. 방향 규칙: 질문 문법에서 행위자와 대상을 읽어(능동태 "When did X verb Y" → X가 주어, 수동태 "was X verb-ed by Y", "receive a visit from Y" → Y가 주어) 역할이 뒤바뀐 후보를 낮춘다. ATC와 같은 방식의 규칙이며, 날짜 답 오답의 약 26~45%가 대상.
2. 관계 단서 규칙: 질문의 동사와 수식어를 ICEWS 관계 이름의 낱말(optimistic, pessimistic, intent, appeal or request, visit, accuse, conventional/unconventional 등)과 맞춰, 질문이 고른 하위 관계와 다른 후보를 낮춘다. 오답의 약 30%가 대상.
3. 둘이 날짜 답 오답의 절반을 고치면 날짜 답 정답률은 시험 기준 약 0.86 → 0.92, 전체는 약 +1.8점(82.2 → 약 84.0, bge 84.7 → 약 86.2)으로 추정. 개체 답 질문에도 방향 오류가 있으므로(관계 방향은 원고 한계 절에 적힌 약점) 추가 이득이 있을 수 있음. 추정일 뿐이며, 규칙을 개발 문항에서 정하고 등록한 뒤 시험에 한 번만 돌려야 확인됨.
