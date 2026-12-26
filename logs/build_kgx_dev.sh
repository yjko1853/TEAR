#!/bin/bash
# Wider dev pool for the follow-up design (results/prereg_kgx.md): the 4,000 dev questions of build_kg_group_dev.sh plus equal and
# first_last questions, same code as the test run, CPU only, nice. New files only (suffix _devx).
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 HF_HUB_OFFLINE=1
P="nice -n 15 .venv/bin/python -I"
DS=multitq_orig; D=cache/$DS
step() { echo "[$(date '+%F %T')] $1"; }
[ -f $D/top1000_devx_ids.npy ] || { step "1 encode + search"; $P scripts/03_search.py --dataset $DS --questions questions_devx.json --suffix _devx \
    --engine numpy --device cpu --torch_threads 2 --batch 64 || exit 1; }
[ -f $D/topic_ner_all_devx.json ] || { step "2 NER"; $P scripts/04_label_slots.py --dataset $DS --method ner --labels all \
    --verify_sample 0 --torch_threads 2 --device cpu --questions questions_devx.json --suffix _devx || exit 1; }
step "3 labels"
$P scripts/04_label_slots.py --dataset $DS --method rule --rule_version v2 --questions questions_devx.json \
    --ner_topics $D/topic_ner_all_devx.json --out $D/slots_rule_v2_devx.json || exit 1
if [ ! -f $D/anchors_devx.json ]; then
  step "4 anchors"
  cp -p results/${DS}_anchor_resolution.csv results/${DS}_anchor_resolution.csv.keep
  $P scripts/14_ground_anchors.py --dataset $DS --questions questions_devx.json --qemb q_emb_devx.npy \
      --slots $D/slots_rule_v2_devx.json --out $D/anchors_devx.json --device cpu --threads 2 || exit 1
  mv results/${DS}_anchor_resolution.csv results/kg_group/${DS}_devx_anchor_resolution.csv
  mv results/${DS}_anchor_resolution.csv.keep results/${DS}_anchor_resolution.csv
fi
step "5 rerank"
$P scripts/05_rerank.py --dataset $DS --questions questions_devx.json --suffix _devx --slots $D/slots_rule_v2_devx.json \
    --atc_match exact --date_granularity any --date_parser v2 --anchors $D/anchors_devx.json --equal_window --date_window \
    --tag rule_v2_ground_exact --rerankers none,hardwindow,atc,tear_window,hardwindow_date,tear_window_date \
    --results_dir results/kg_group/devx_rerank --rerank_dir $D/rerank_devx || exit 1
step "done"
