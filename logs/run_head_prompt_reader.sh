#!/bin/bash
# Experiment 6 (results/prereg_head_prompt_reader.md): prompt heada on the TEAR+GC lists.
#   run 1: Qwen2.5-7B-Instruct-4bit (48 new tokens, sample_6000.json), then score
#   run 2: Qwen2.5-14B-Instruct-4bit (256 new tokens, sample_stronger_reader.json), only if (Q) is positive, then score
# Resumable: rerun to continue. Usage: caffeinate -is bash logs/run_head_prompt_reader.sh
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
PY=".venv-mlx/bin/python -I"
PYC=".venv/bin/python -I"
LOG=logs/head_prompt_reader.log
log() { echo "[$(date '+%F %T')] $1" | tee -a $LOG; }
if pgrep -f "07_read_with_llm.py|54_head_prompt_reader.py read" | grep -v $$ >/dev/null; then log "another reader is running; not starting"; exit 3; fi
log "start run 1 (7B)"
$PY scripts/54_head_prompt_reader.py read 7b 2>&1 | grep -v -i warning | tee -a $LOG
log "run 1 finished; scoring"
$PYC scripts/54_head_prompt_reader.py score 2>&1 | grep -v -i warning | tee -a $LOG
POS=$($PYC -c "
import re,sys
t=open('results/head_prompt_reader/decisions.txt').read()
m=re.search(r'^\(Q\) 7B.*?: ([+-][0-9.]+) \[', t, re.M)
print('yes' if m and float(m.group(1))>0 else 'no')")
log "(Q) positive: $POS"
if [ "$POS" = "yes" ]; then
  log "start run 2 (14B)"
  $PY scripts/54_head_prompt_reader.py read 14b 2>&1 | grep -v -i warning | tee -a $LOG
  log "run 2 finished; scoring"
  $PYC scripts/54_head_prompt_reader.py score 2>&1 | grep -v -i warning | tee -a $LOG
else
  log "run 2 not made ((Q) not positive)"
fi
log "done"
