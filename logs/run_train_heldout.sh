#!/bin/bash
# Held-out check on MultiTQ train questions (results/prereg_review11_train_heldout.md; scripts/75_train_heldout.py).
# Same code and arguments as logs/build_dirrel_devy.sh (the pipeline of the main setting on another question file), CPU only,
# nice, new files only (suffix _train). Usage: bash logs/run_train_heldout.sh
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 HF_HUB_OFFLINE=1
P="nice -n 15 .venv/bin/python -I"
DS=multitq_orig; D=cache/$DS
step() { echo "[$(date '+%F %T')] $1"; }
[ -f $D/questions_train.json ] || { step "0 sample"; $P scripts/75_train_heldout.py sample || exit 1; }
[ -f $D/top1000_train_ids.npy ] || { step "1 encode + search"; $P scripts/03_search.py --dataset $DS --questions questions_train.json --suffix _train \
    --engine numpy --device cpu --torch_threads 2 --batch 64 || exit 1; }
[ -f $D/topic_ner_all_train.json ] || { step "2 NER"; $P scripts/04_label_slots.py --dataset $DS --method ner --labels all \
    --verify_sample 0 --torch_threads 2 --device cpu --questions questions_train.json --suffix _train || exit 1; }
step "3 labels"
[ -f $D/slots_rule_v2_train.json ] || { $P scripts/04_label_slots.py --dataset $DS --method rule --rule_version v2 --questions questions_train.json \
    --ner_topics $D/topic_ner_all_train.json --out $D/slots_rule_v2_train.json || exit 1; }
if [ ! -f $D/anchors_train.json ]; then
  step "4 anchors"
  cp -p results/${DS}_anchor_resolution.csv results/${DS}_anchor_resolution.csv.keep
  $P scripts/14_ground_anchors.py --dataset $DS --questions questions_train.json --qemb q_emb_train.npy \
      --slots $D/slots_rule_v2_train.json --out $D/anchors_train.json --device cpu --threads 2 || exit 1
  mkdir -p results/train_heldout
  mv results/${DS}_anchor_resolution.csv results/train_heldout/${DS}_train_anchor_resolution.csv
  mv results/${DS}_anchor_resolution.csv.keep results/${DS}_anchor_resolution.csv
fi
step "5 same code on the test split (must reproduce the saved lists; stops otherwise)"
[ -f results/train_heldout/test_per_question.csv ] || { $P scripts/75_train_heldout.py eval --split test || exit 1; }
step "6 lists and scores (train)"
$P scripts/75_train_heldout.py eval --split train || exit 1
step "7 compare"
$P scripts/75_train_heldout.py compare || exit 1
step "done"
