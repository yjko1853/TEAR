#!/bin/bash
# Q8 of results/prereg_review3_ce_quant.md: Qwen2.5-7B-Instruct-8bit on the 1,200 questions; heada, tear_window, none.
cd "$(dirname "$0")/.."
LOG=logs/reader_8bit.log
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
PYM=".venv-mlx/bin/python -I"; PYC=".venv/bin/python -I"
M8=mlx-community/Qwen2.5-7B-Instruct-8bit; TAG=rule_v2_ground_exact_anydate; PRED=results/reader_8bit/pred
log "start heada (TEAR+GC+DR)"
$PYM scripts/61_reader_8bit.py read_heada 2>&1 | tee -a $LOG
for S in tear_window none; do
  log "start $S v3"
  $PYM scripts/07_read_with_llm.py --dataset multitq_orig --setting $S --tag $TAG --sample sample_stronger_reader.json \
    --prompt v3 --model $M8 --max_tokens 48 --k 15 --pred_dir $PRED 2>&1 | grep -v Warning | tee -a $LOG
done
log "score"
$PYC scripts/61_reader_8bit.py score 2>&1 | tee -a $LOG
log "done"
