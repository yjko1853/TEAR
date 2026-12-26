#!/bin/bash
# Optional runs of results/prereg_kg_reader.md (addition of 2026-12-15): the 7B reader on the Hard-window lookup lists.
#   3. Qwen2.5-7B-Instruct-4bit, 48 new tokens, sample_6000.json, kgp_hardwindow_date
#   7. the same reader, kgx0_hardwindow_date
# Prompt v3, k = 15, greedy, batch 1. Waits until logs/run_kg_reader_kgx0.sh has finished and starts only if both
# kgx0_tear_window_date files are complete. Predictions are copied from every list the 7B reader has already read whose
# top-15 list is identical (scripts/14); only the remaining questions are read. Resumable: rerun to continue.
# Usage: caffeinate -is bash logs/run_kg_reader_hw.sh
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
TAG=rule_v2_ground_exact_anydate
PY=".venv-mlx/bin/python -I"
PYC=".venv/bin/python -I"
LOG=logs/kg_reader_hw.log
PRED=results/kg_reader/pred
N7=Qwen2.5-7B-Instruct-4bit
N14=Qwen2.5-14B-Instruct-4bit
log() { echo "[$(date '+%F %T')] $1" | tee -a $LOG; }
lines() { [ -f "$1" ] && wc -l < "$1" | tr -d ' ' || echo 0; }

log "waiting for logs/run_kg_reader_kgx0.sh to finish"
while pgrep -f "run_kg_reader_kgx0\.sh" >/dev/null || pgrep -f "07_read_with_llm.py" >/dev/null; do sleep 30; done
A=$(lines $PRED/kgx0_tear_window_date_${TAG}__${N7}__k15__p-v3.jsonl)
B=$(lines $PRED/kgx0_tear_window_date_${TAG}__${N14}__k15__p-v3.jsonl)
if [ "$A" != "6000" ] || [ "$B" != "1200" ]; then
  log "kgx0_tear_window_date is not complete (7B $A of 6000, 14B $B of 1200); not starting"; exit 3
fi

copy7() {  # target source_dir sources
  $PYC scripts/14_reuse_across_settings.py --dataset multitq_orig --tag $TAG --pred_dir $PRED --source_dir "$2" \
    --target "$1" --sources "$3" --prompt v3 | tee -a $LOG
}
read7() {  # setting
  $PY scripts/07_read_with_llm.py --dataset multitq_orig --setting "$1" --tag $TAG --questions questions.json \
    --sample sample_6000.json --prompt v3 --k 15 --batch 1 --start 0 --end 6000 --pred_dir $PRED \
    2>&1 | grep -v -i warning | tail -1 | tee -a $LOG
}
have() { [ "$(lines $PRED/${1}_${TAG}__${N7}__k15__p-v3.jsonl)" = "6000" ]; }
SRC_KG=kgp_tear_window_date,kgx0_tear_window_date
have kgx_tear_window_date && SRC_KG=$SRC_KG,kgx_tear_window_date

S=kgp_hardwindow_date
log "start 7B ($S, optional run 3)"
copy7 $S results/qwen_ground_date hardwindow_date,tear_window_date
copy7 $S results/qwen_ground hardwindow,tear_window,none
copy7 $S $PRED $SRC_KG
log "reading 7B $S"
read7 $S

S=kgx0_hardwindow_date
log "start 7B ($S, optional run 7)"
copy7 $S $PRED kgp_hardwindow_date,$SRC_KG
copy7 $S results/qwen_ground_date hardwindow_date,tear_window_date
copy7 $S results/qwen_ground hardwindow,tear_window,none
log "reading 7B $S"
read7 $S
log "done"
