#!/bin/bash
# Listwise LLM reranker baseline (results/prereg_review11_listwise.md): rank llmlw_none (resumable), then evaluate (CPU).
# Usage: caffeinate -is bash logs/run_llm_listwise.sh
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
PY=".venv-mlx/bin/python -I"
PYC=".venv/bin/python -I"
LOG=logs/llm_listwise.log
log() { echo "[$(date '+%F %T')] $1" | tee -a $LOG; }
log "start score none"
$PY scripts/74_llm_listwise_baseline.py score none 2>&1 | grep -v -i warning | tee -a $LOG
log "start evaluate"
$PYC scripts/74_llm_listwise_baseline.py evaluate 2>&1 | grep -v -i warning | tee -a $LOG
log "done"
