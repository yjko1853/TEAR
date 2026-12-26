#!/bin/bash
# Stated-period extension (results/prereg_date_window.md): rerank with the period a question states after 'in' / 'on'
# (tear.temporal.explicit_period) for the main pool, the bge pool and the generated ICEWS18 questions, then LLM-free
# Hit@1 and coverage@15. Only the two new arrays per dataset are written (cache/<ds>/rerank/{hardwindow,tear_window}_date_*);
# CSV outputs go to results/date_window/. CPU only, 2 threads, a few minutes. Usage: bash logs/run_date_window.sh
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 HF_HUB_OFFLINE=1
P=".venv/bin/python -I"
OUT=results/date_window; mkdir -p $OUT
COMMON="--atc_match exact --date_granularity any --date_parser v2 --equal_window --date_window --tag rule_v2_ground_exact"
SET=none,hardwindow,hardwindow_date,atc,tear_window,tear_window_date
step() { echo "[$(date '+%F %T')] $1"; }
for DS in multitq_orig multitq_bge icews18; do
  D=cache/$DS
  step "$DS rerank"
  $P scripts/05_rerank.py --dataset $DS --slots $D/slots_rule_v2.json --anchors $D/anchors.json $COMMON \
     --rerankers $SET --results_dir $OUT || exit 1
  step "$DS LLM-free"
  mv -f $OUT/${DS}_coverage_main_rule_v2_ground_exact_anydate.csv $OUT/${DS}_coverage_main_date_window.csv
  $P scripts/06_llmfree_eval.py --dataset $DS --tag rule_v2_ground_exact_anydate --slots $D/slots_rule_v2.json \
     --baseline none --rerankers $SET --results_dir $OUT || exit 1
done
step "done"
