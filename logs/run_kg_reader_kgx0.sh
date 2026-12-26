#!/bin/bash
# Readers on the lists of the follow-up lookup rules (results/prereg_kg_reader.md, addition of 2026-12-14):
#   4. Qwen2.5-7B-Instruct-4bit, 48 new tokens, sample_6000.json, kgx0_tear_window_date
#   5. Qwen2.5-14B-Instruct-4bit, 256 new tokens, sample_stronger_reader.json, kgx0_tear_window_date
#   6. (optional) Qwen2.5-7B-Instruct-4bit, sample_6000.json, kgx_tear_window_date
# Prompt v3, k = 15, greedy, batch 1. The script first waits until logs/run_kg_reader.sh (kgp_tear_window_date, both
# readers) has finished, and does not start unless both of its prediction files are complete. Predictions are copied
# from the lists the same reader has already read whose top-15 list is identical (scripts/14); only the questions
# whose list changed are read. Resumable: rerun to continue.
# Usage: caffeinate -is bash logs/run_kg_reader_kgx0.sh
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
TAG=rule_v2_ground_exact_anydate
PY=".venv-mlx/bin/python -I"
PYC=".venv/bin/python -I"
LOG=logs/kg_reader_kgx0.log
PRED=results/kg_reader/pred
N7=Qwen2.5-7B-Instruct-4bit
M14=mlx-community/Qwen2.5-14B-Instruct-4bit
N14=$(basename $M14)
log() { echo "[$(date '+%F %T')] $1" | tee -a $LOG; }
lines() { [ -f "$1" ] && wc -l < "$1" | tr -d ' ' || echo 0; }

log "waiting for logs/run_kg_reader.sh to finish"
while pgrep -f "run_kg_reader\.sh" >/dev/null || pgrep -f "07_read_with_llm.py" >/dev/null; do sleep 30; done
A=$(lines $PRED/kgp_tear_window_date_${TAG}__${N7}__k15__p-v3.jsonl)
B=$(lines $PRED/kgp_tear_window_date_${TAG}__${N14}__k15__p-v3.jsonl)
if [ "$A" != "6000" ] || [ "$B" != "1200" ]; then
  log "kgp_tear_window_date is not complete (7B $A of 6000, 14B $B of 1200); not starting"; exit 3
fi

copy7() {  # target source_dir sources
  $PYC scripts/14_reuse_across_settings.py --dataset multitq_orig --tag $TAG --pred_dir $PRED --source_dir "$2" \
    --target "$1" --sources "$3" --prompt v3 | tee -a $LOG
}
copy14() {
  $PYC scripts/14_reuse_across_settings.py --dataset multitq_orig --tag $TAG --pred_dir $PRED --source_dir "$2" \
    --target "$1" --sources "$3" --sample sample_stronger_reader.json --prompt v3 --model $N14 | tee -a $LOG
}
read7() {  # setting
  $PY scripts/07_read_with_llm.py --dataset multitq_orig --setting "$1" --tag $TAG --questions questions.json \
    --sample sample_6000.json --prompt v3 --k 15 --batch 1 --start 0 --end 6000 --pred_dir $PRED \
    2>&1 | grep -v -i warning | tail -1 | tee -a $LOG
}
read14() {
  $PY scripts/07_read_with_llm.py --dataset multitq_orig --setting "$1" --tag $TAG --questions questions.json \
    --sample sample_stronger_reader.json --prompt v3 --k 15 --batch 1 --max_tokens 256 --pred_dir $PRED \
    --model $M14 2>&1 | grep -v -i warning | tail -1 | tee -a $LOG
}

S=kgx0_tear_window_date
log "start 7B ($S, 48 tokens, sample_6000)"
copy7 $S $PRED kgp_tear_window_date
copy7 $S results/qwen_ground_date tear_window_date,hardwindow_date
copy7 $S results/qwen_ground tear_window,hardwindow,none
log "reading 7B $S"
read7 $S

log "start 14B ($S, 256 tokens, sample_stronger_reader)"
copy14 $S $PRED kgp_tear_window_date
copy14 $S results/stronger_reader_date/pred tear_window_date,hardwindow_date
copy14 $S results/stronger_reader/pred tear_window,hardwindow,none
log "reading 14B $S"
read14 $S
log "kgx0 done"

S=kgx_tear_window_date
log "start 7B ($S, optional run 6)"
copy7 $S $PRED kgx0_tear_window_date,kgp_tear_window_date
copy7 $S results/qwen_ground_date tear_window_date,hardwindow_date
copy7 $S results/qwen_ground tear_window,hardwindow,none
log "reading 7B $S"
read7 $S
log "done"
