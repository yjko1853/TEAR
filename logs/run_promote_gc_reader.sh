#!/bin/bash
# Experiment 5 (results/prereg_promote_gc_reader.md): the readers on kgx0_tear_window_promote_date.
#   run 1: Qwen2.5-7B-Instruct-4bit, 48 new tokens, sample_6000.json
#   run 2 (optional, only with the argument "14b"): Qwen2.5-14B-Instruct-4bit, 256 new tokens, sample_stronger_reader.json
# Prompt v3, k = 15, greedy, batch 1. Predictions are copied from every list the same reader has already read whose
# top-15 list is identical (scripts/14); only the remaining questions are read. Resumable: rerun to continue.
# Usage: caffeinate -is bash logs/run_promote_gc_reader.sh [7b|14b]
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
TAG=rule_v2_ground_exact_anydate
PY=".venv-mlx/bin/python -I"
PYC=".venv/bin/python -I"
LOG=logs/promote_gc_reader.log
PRED=results/promote_gc_reader/pred
S=kgx0_tear_window_promote_date
WHICH=${1:-7b}
mkdir -p $PRED
log() { echo "[$(date '+%F %T')] $1" | tee -a $LOG; }
if pgrep -f "07_read_with_llm.py" >/dev/null; then log "another reader is running; not starting"; exit 3; fi

if [ "$WHICH" = "7b" ]; then
  copy() {  # source_dir sources
    $PYC scripts/14_reuse_across_settings.py --dataset multitq_orig --tag $TAG --pred_dir $PRED --source_dir "$1" \
      --target $S --sources "$2" --prompt v3 | tee -a $LOG
  }
  log "start 7B ($S, run 1)"
  copy results/kg_reader/pred kgx0_tear_window_date,kgp_tear_window_date,kgx_tear_window_date,kgx0_hardwindow_date,kgp_hardwindow_date
  copy results/qwen_ground_date tear_window_date,hardwindow_date
  copy results/qwen_ground_promote tear_window_promote,tr_promote
  copy results/qwen_ground tear_window,hardwindow,none
  log "reading 7B $S"
  $PY scripts/07_read_with_llm.py --dataset multitq_orig --setting $S --tag $TAG --questions questions.json \
    --sample sample_6000.json --prompt v3 --k 15 --batch 1 --start 0 --end 6000 --pred_dir $PRED \
    2>&1 | grep -v -i warning | tail -1 | tee -a $LOG
else
  M=mlx-community/Qwen2.5-14B-Instruct-4bit
  copy() {
    $PYC scripts/14_reuse_across_settings.py --dataset multitq_orig --tag $TAG --pred_dir $PRED --source_dir "$1" \
      --target $S --sources "$2" --prompt v3 --sample sample_stronger_reader.json --model Qwen2.5-14B-Instruct-4bit | tee -a $LOG
  }
  log "start 14B ($S, run 2)"
  copy results/kg_reader/pred kgx0_tear_window_date,kgp_tear_window_date
  copy results/stronger_reader_date/pred tear_window_date,hardwindow_date
  copy results/stronger_reader/pred tear_window,hardwindow,none
  log "reading 14B $S"
  $PY scripts/07_read_with_llm.py --dataset multitq_orig --setting $S --tag $TAG --questions questions.json \
    --sample sample_stronger_reader.json --model $M --max_tokens 256 --prompt v3 --k 15 --batch 1 --start 0 --end 1200 \
    --pred_dir $PRED 2>&1 | grep -v -i warning | tail -1 | tee -a $LOG
fi
log "done ($WHICH)"
