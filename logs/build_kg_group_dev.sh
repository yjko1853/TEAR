#!/bin/bash
# Dev pool for the KG-lookup rule (results/prereg_kg_group.md): the retrieval, labels, anchor grounding and the
# tear_window_date / hardwindow_date lists of the main setting for the 4,000 sampled MultiTQ dev questions
# (scripts/34_kg_group_dev_sample.py), same code as the test run, CPU only (a reader may hold the GPU), 2 threads, nice.
# New files only: cache/multitq_orig/{q_emb_dev,top1000_dev_*,topic_ner_all_dev,slots_rule_v2_dev,anchors_dev}.* and rerank_dev/.
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 HF_HUB_OFFLINE=1
P="nice -n 15 .venv/bin/python -I"
DS=multitq_orig; D=cache/$DS
step() { echo "[$(date '+%F %T')] $1"; }
[ -f $D/top1000_dev_ids.npy ] || { step "1 encode + exact search (dev)"; $P scripts/03_search.py --dataset $DS --questions questions_dev.json --suffix _dev \
    --engine numpy --device cpu --torch_threads 2 --batch 64 || exit 1; }
[ -f $D/topic_ner_all_dev.json ] || { step "2 NER topic fallback (dev)"; $P scripts/04_label_slots.py --dataset $DS --method ner --labels all \
    --verify_sample 0 --torch_threads 2 --device cpu --questions questions_dev.json --suffix _dev || exit 1; }
step "3 rule v2 labels (dev)"
$P scripts/04_label_slots.py --dataset $DS --method rule --rule_version v2 --questions questions_dev.json \
    --ner_topics $D/topic_ner_all_dev.json --out $D/slots_rule_v2_dev.json || exit 1
if [ ! -f $D/anchors_dev.json ]; then
  step "4 anchor grounding (dev)"
  cp -p results/${DS}_anchor_resolution.csv results/${DS}_anchor_resolution.csv.keep
  $P scripts/14_ground_anchors.py --dataset $DS --questions questions_dev.json --qemb q_emb_dev.npy \
      --slots $D/slots_rule_v2_dev.json --out $D/anchors_dev.json --device cpu --threads 2 || exit 1
  mv results/${DS}_anchor_resolution.csv results/kg_group/${DS}_dev_anchor_resolution.csv
  mv results/${DS}_anchor_resolution.csv.keep results/${DS}_anchor_resolution.csv
fi
step "5 rerank (dev): main setting and stated-period extension"
$P scripts/05_rerank.py --dataset $DS --questions questions_dev.json --suffix _dev --slots $D/slots_rule_v2_dev.json \
    --atc_match exact --date_granularity any --date_parser v2 --anchors $D/anchors_dev.json --equal_window --date_window \
    --tag rule_v2_ground_exact --rerankers none,hardwindow,atc,tear_window,hardwindow_date,tear_window_date \
    --results_dir results/kg_group/dev_rerank --rerank_dir $D/rerank_dev || exit 1
step "done"
