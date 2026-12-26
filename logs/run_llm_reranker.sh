#!/bin/bash
# Baseline B2 of results/prereg_review_baselines.md (local LLM reranker, Qwen2.5-7B-Instruct-4bit, 1,200 questions).
# Waits until the readers of experiment 7 (logs/run_dirrel_reader.sh) have finished, so that one model is in memory at a
# time, then: check (cached vs. uncached scores), score (resumable), evaluate (CPU).
# Usage: caffeinate -is bash logs/run_llm_reranker.sh
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
PY=".venv-mlx/bin/python -I"
PYC=".venv/bin/python -I"
LOG=logs/llm_reranker.log
log() { echo "[$(date '+%F %T')] $1" | tee -a $LOG; }
log "waiting for the experiment 7 readers"
while pgrep -f "run_dirrel_reader.sh|57_dirrel_reader.py" >/dev/null; do sleep 60; done
log "experiment 7 finished; start check"
$PY scripts/59_llm_reranker_baseline.py check 2>&1 | grep -v -i warning | tee -a $LOG
log "start score"
$PY scripts/59_llm_reranker_baseline.py score 2>&1 | grep -v -i warning | tee -a $LOG
log "start evaluate"
$PYC scripts/59_llm_reranker_baseline.py evaluate 2>&1 | grep -v -i warning | tee -a $LOG
log "done"
