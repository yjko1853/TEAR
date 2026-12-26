#!/bin/bash
# Follow-up rules for the KG lookup (results/prereg_kgx.md): test evaluation for the main pool, the bge pool, the generated
# ICEWS18 questions and the paraphrased questions. CPU only, no LLM, 2 threads, nice. New files only
# (cache/<ds>/rerank/{kgx,kgx0}_*, results/kg_group/kgx_*). Usage: bash logs/run_kgx.sh
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 HF_HUB_OFFLINE=1
P="nice -n 15 .venv/bin/python -I"
step() { echo "[$(date '+%F %T')] $1"; }
for DS in multitq_orig multitq_bge icews18 multitq_para; do
  step "$DS"
  $P scripts/41_kgx_eval.py $DS > logs/kgx_eval_$DS.log 2>&1 || { echo "failed: $DS"; exit 1; }
done
step "done"
