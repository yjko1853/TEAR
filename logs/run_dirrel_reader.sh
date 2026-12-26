#!/bin/bash
# Experiment 7 (results/prereg_dirrel_reader.md): the 7B and 14B readers on the TEAR+GC+DR lists, prompts heada and v3.
#   order: 7B heada, 14B heada (primary measures first), score; 7B v3, 14B v3, score. Every stage runs whatever the last showed.
# Resumable: rerun to continue. Usage: caffeinate -is bash logs/run_dirrel_reader.sh
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
PY=".venv-mlx/bin/python -I"
PYC=".venv/bin/python -I"
LOG=logs/dirrel_reader.log
log() { echo "[$(date '+%F %T')] $1" | tee -a $LOG; }
if pgrep -f "07_read_with_llm.py|_reader.py read" | grep -v $$ >/dev/null; then log "another reader is running; not starting"; exit 3; fi
for stage in "7b heada" "14b heada" "SCORE" "7b v3" "14b v3" "SCORE"; do
  if [ "$stage" = "SCORE" ]; then
    log "scoring"
    $PYC scripts/57_dirrel_reader.py score 2>&1 | grep -v -i warning | tee -a $LOG
  else
    log "start $stage"
    $PY scripts/57_dirrel_reader.py read $stage 2>&1 | grep -v -i warning | tee -a $LOG
    log "finished $stage"
  fi
done
log "done"
