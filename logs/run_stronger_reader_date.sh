#!/bin/bash
# 14B reader on the stated-period lists (results/prereg_stronger_reader_date.md): Qwen2.5-14B-Instruct-4bit, prompt v3,
# k = 15, greedy, 256 new tokens, the 1,200 questions of sample_stronger_reader.json, settings tear_window_date then
# hardwindow_date. Before each setting, predictions are copied from the settings the 14B reader has already read whose
# top-15 list is identical (scripts/14; greedy decoding): results/stronger_reader/pred, and for the second setting also
# the first setting of this run. Only the questions whose list changed are read. Resumable: rerun to continue.
# Usage: caffeinate -is bash logs/run_stronger_reader_date.sh
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
TAG=rule_v2_ground_exact_anydate
MODEL=mlx-community/Qwen2.5-14B-Instruct-4bit
MNAME=$(basename $MODEL)
PY=".venv-mlx/bin/python -I"
PYC=".venv/bin/python -I"
LOG=logs/stronger_reader_date.log
OLD=results/stronger_reader/pred
PRED=results/stronger_reader_date/pred
mkdir -p $PRED
log() { echo "[$(date '+%F %T')] $1" | tee -a $LOG; }
copy() {  # target source_dir sources
  $PYC scripts/14_reuse_across_settings.py --dataset multitq_orig --tag $TAG --pred_dir $PRED --source_dir "$2" \
    --target "$1" --sources "$3" --sample sample_stronger_reader.json --prompt v3 --model $MNAME | tee -a $LOG
}
read07() {  # setting
  $PY scripts/07_read_with_llm.py --dataset multitq_orig --setting "$1" --tag $TAG --questions questions.json \
    --sample sample_stronger_reader.json --prompt v3 --k 15 --batch 1 --max_tokens 256 --pred_dir $PRED \
    --model $MODEL 2>&1 | grep -v -i warning | tail -1 | tee -a $LOG
}
if pgrep -f "07_read_with_llm.py" >/dev/null; then echo "another reader is running; not starting" | tee -a $LOG; exit 2; fi
log "start ($MNAME, 256 tokens, settings: tear_window_date hardwindow_date)"
copy tear_window_date $OLD tear_window,hardwindow,none
log "reading tear_window_date"
read07 tear_window_date
copy hardwindow_date $OLD hardwindow,tear_window,none
copy hardwindow_date $PRED tear_window_date
log "reading hardwindow_date"
read07 hardwindow_date
log "done"
