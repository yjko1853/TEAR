#!/bin/bash
# Role-direction and relation-cue penalties (results/prereg_dirrel.md): lists, LLM-free Hit@1 and paired tests on the test
# questions of the main pool, the bge pool, the generated ICEWS18 questions and the paraphrased questions. CPU only, no LLM,
# 2 threads, nice. New files only: cache/<ds>/rerank/*_dr_* and results/dirrel/<ds>_test_*.csv.
# Usage: caffeinate -i bash logs/run_dirrel.sh
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 HF_HUB_OFFLINE=1
P="nice -n 15 .venv/bin/python -I"
step() { echo "[$(date '+%F %T')] $1"; }
for DS in multitq_orig multitq_bge icews18 multitq_para; do
  step "$DS"
  $P scripts/56_dirrel_eval.py $DS --split test > logs/dirrel_eval_$DS.log 2>&1 || { echo "failed: $DS"; exit 1; }
done
step "done"
