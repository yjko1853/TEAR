#!/bin/bash
# Readers on the KG-lookup list (results/prereg_kg_reader.md): kgp_tear_window_date, prompt v3, k = 15, greedy, batch 1.
#   1. Qwen2.5-7B-Instruct-4bit, 48 new tokens, the 6,000 questions of sample_6000.json (the manuscript's reader runs).
#   2. Qwen2.5-14B-Instruct-4bit, 256 new tokens, the 1,200 questions of sample_stronger_reader.json.
# Before each run, predictions are copied from the lists the same reader has already read whose top-15 list is
# identical (scripts/14; greedy decoding). Only the questions whose list changed are read. Resumable: rerun to continue.
# Usage: caffeinate -is bash logs/run_kg_reader.sh
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
TAG=rule_v2_ground_exact_anydate
SET=kgp_tear_window_date
PY=".venv-mlx/bin/python -I"
PYC=".venv/bin/python -I"
LOG=logs/kg_reader.log
PRED=results/kg_reader/pred
mkdir -p $PRED
log() { echo "[$(date '+%F %T')] $1" | tee -a $LOG; }
if pgrep -f "07_read_with_llm.py" >/dev/null; then echo "another reader is running; not starting" | tee -a $LOG; exit 2; fi

log "start 7B ($SET, 48 tokens, sample_6000)"
$PYC scripts/14_reuse_across_settings.py --dataset multitq_orig --tag $TAG --pred_dir $PRED --source_dir results/qwen_ground_date \
  --target $SET --sources tear_window_date,hardwindow_date --prompt v3 | tee -a $LOG
$PYC scripts/14_reuse_across_settings.py --dataset multitq_orig --tag $TAG --pred_dir $PRED --source_dir results/qwen_ground \
  --target $SET --sources tear_window,hardwindow,none --prompt v3 | tee -a $LOG
log "reading 7B"
$PY scripts/07_read_with_llm.py --dataset multitq_orig --setting $SET --tag $TAG --questions questions.json \
  --sample sample_6000.json --prompt v3 --k 15 --batch 1 --start 0 --end 6000 --pred_dir $PRED \
  2>&1 | grep -v -i warning | tail -1 | tee -a $LOG

M14=mlx-community/Qwen2.5-14B-Instruct-4bit
N14=$(basename $M14)
log "start 14B ($SET, 256 tokens, sample_stronger_reader)"
$PYC scripts/14_reuse_across_settings.py --dataset multitq_orig --tag $TAG --pred_dir $PRED --source_dir results/stronger_reader_date/pred \
  --target $SET --sources tear_window_date,hardwindow_date --sample sample_stronger_reader.json --prompt v3 --model $N14 | tee -a $LOG
$PYC scripts/14_reuse_across_settings.py --dataset multitq_orig --tag $TAG --pred_dir $PRED --source_dir results/stronger_reader/pred \
  --target $SET --sources tear_window,hardwindow,none --sample sample_stronger_reader.json --prompt v3 --model $N14 | tee -a $LOG
log "reading 14B"
$PY scripts/07_read_with_llm.py --dataset multitq_orig --setting $SET --tag $TAG --questions questions.json \
  --sample sample_stronger_reader.json --prompt v3 --k 15 --batch 1 --max_tokens 256 --pred_dir $PRED \
  --model $M14 2>&1 | grep -v -i warning | tail -1 | tee -a $LOG
log "done"
