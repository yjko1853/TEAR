#!/bin/bash
# Held-out dev pool for the direction / relation-cue rules (designed on _devx): 6,000 dev questions not in questions_devx.json,
# same code and arguments as logs/build_kgx_dev.sh, CPU only, nice. New files only (suffix _devy).
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 HF_HUB_OFFLINE=1
P="nice -n 15 .venv/bin/python -I"
DS=multitq_orig; D=cache/$DS
step() { echo "[$(date '+%F %T')] $1"; }
[ -f $D/questions_devy.json ] || { step "0 sample"; $P scripts/55_dirrel_devy_sample.py || exit 1; }
[ -f $D/top1000_devy_ids.npy ] || { step "1 encode + search"; $P scripts/03_search.py --dataset $DS --questions questions_devy.json --suffix _devy \
    --engine numpy --device cpu --torch_threads 2 --batch 64 || exit 1; }
[ -f $D/topic_ner_all_devy.json ] || { step "2 NER"; $P scripts/04_label_slots.py --dataset $DS --method ner --labels all \
    --verify_sample 0 --torch_threads 2 --device cpu --questions questions_devy.json --suffix _devy || exit 1; }
step "3 labels"
[ -f $D/slots_rule_v2_devy.json ] || { $P scripts/04_label_slots.py --dataset $DS --method rule --rule_version v2 --questions questions_devy.json \
    --ner_topics $D/topic_ner_all_devy.json --out $D/slots_rule_v2_devy.json || exit 1; }
if [ ! -f $D/anchors_devy.json ]; then
  step "4 anchors"
  cp -p results/${DS}_anchor_resolution.csv results/${DS}_anchor_resolution.csv.keep
  $P scripts/14_ground_anchors.py --dataset $DS --questions questions_devy.json --qemb q_emb_devy.npy \
      --slots $D/slots_rule_v2_devy.json --out $D/anchors_devy.json --device cpu --threads 2 || exit 1
  mkdir -p results/dirrel
  mv results/${DS}_anchor_resolution.csv results/dirrel/${DS}_devy_anchor_resolution.csv
  mv results/${DS}_anchor_resolution.csv.keep results/${DS}_anchor_resolution.csv
fi
step "5 rerank"
$P scripts/05_rerank.py --dataset $DS --questions questions_devy.json --suffix _devy --slots $D/slots_rule_v2_devy.json \
    --atc_match exact --date_granularity any --date_parser v2 --anchors $D/anchors_devy.json --equal_window --date_window \
    --tag rule_v2_ground_exact --rerankers tear_window_date \
    --results_dir results/dirrel/devy_rerank --rerank_dir $D/rerank_devy || exit 1
step "done"
