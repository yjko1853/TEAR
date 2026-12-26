#!/bin/bash
# KG-lookup extension (results/prereg_kg_group.md): lists, LLM-free Hit@1, coverage@k and paired tests for the main pool,
# the bge pool, the generated ICEWS18 questions and the paraphrased questions. CPU only, no LLM, 2 threads, nice (a reader
# may hold the GPU). New files only: cache/<ds>/rerank/{kg,kgp}_*_top30_ids.npy and results/kg_group/.
# Usage: bash logs/run_kg_group.sh
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 HF_HUB_OFFLINE=1
P="nice -n 15 .venv/bin/python -I"
step() { echo "[$(date '+%F %T')] $1"; }
if [ ! -f cache/multitq_para/rerank/tear_window_date_rule_v2_ground_exact_anydate_top30_ids.npy ]; then
  step "base lists of the paraphrase pool with the stated-period extension (no date in these questions: equal to tear_window)"
  $P scripts/05_rerank.py --dataset multitq_para --slots cache/multitq_para/slots_rule_v2.json --atc_match exact \
     --date_granularity any --date_parser v2 --anchors cache/multitq_para/anchors.json --equal_window --date_window \
     --tag rule_v2_ground_exact --rerankers hardwindow_date,tear_window_date --results_dir results/kg_group/para_rerank || exit 1
fi
for DS in multitq_orig multitq_bge icews18 multitq_para; do
  step "$DS"
  $P scripts/36_kg_group_eval.py $DS > logs/kg_group_eval_$DS.log 2>&1 || { echo "failed: $DS"; exit 1; }
done
step "done"
