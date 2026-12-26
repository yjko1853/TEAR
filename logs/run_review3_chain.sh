#!/bin/bash
# results/prereg_review3_ce_quant.md: B3 scoring (both models), lists, report; then Q8 once the 8-bit model is downloaded.
cd "$(dirname "$0")/.."
LOG=logs/review3_chain.log
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
PYC=".venv/bin/python -I"
for M in minilm bge; do
  log "B3 score $M"
  $PYC scripts/60_cross_encoder_baseline.py score $M 2>&1 | grep -v -i warning | tee -a $LOG
done
log "B3 lists"; $PYC scripts/60_cross_encoder_baseline.py lists 2>&1 | tee -a $LOG
log "B3 report"; $PYC scripts/60_cross_encoder_baseline.py report 2>&1 | tee -a $LOG
until grep -q "done mlx-community/Qwen2.5-7B-Instruct-8bit" logs/download_review3_models.log; do sleep 60; done
log "Q8 start"; bash logs/run_reader_8bit.sh
log "chain done"
