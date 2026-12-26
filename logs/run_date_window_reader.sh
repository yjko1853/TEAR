#!/bin/bash
# Reader for the stated-period extension (results/prereg_date_window.md): Qwen2.5-7B-Instruct-4bit, prompt v3, 48 new
# tokens, k = 15, greedy, batch 1, MultiTQ 6,000-question sample, settings tear_window_date then hardwindow_date.
# Before each run, predictions are copied from the settings already read whose top-15 list is identical (scripts/14;
# greedy decoding): the unaffected questions from results/qwen_ground, and for the second setting the questions whose
# list equals the first extension's. Only the questions whose list changed are read. Resumable.
# Usage: caffeinate -dims bash logs/run_date_window_reader.sh
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
TAG=rule_v2_ground_exact_anydate
PY=".venv-mlx/bin/python -I"
PYC=".venv/bin/python -I"
LOG=logs/date_window_reader.log
OUT=results/qwen_ground_date
mkdir -p $OUT

read_set() {  # target other_extension
  $PYC scripts/14_reuse_across_settings.py --dataset multitq_orig --tag $TAG --pred_dir $OUT --source_dir results/qwen_ground \
    --target "$1" --sources hardwindow,tear_window,none,tear,atc,tr,timer4 --prompt v3 | tee -a $LOG
  $PYC scripts/14_reuse_across_settings.py --dataset multitq_orig --tag $TAG --pred_dir $OUT --source_dir $OUT \
    --target "$1" --sources "$2" --prompt v3 | tee -a $LOG
  echo "[$(date '+%F %T')] multitq_orig sample_6000 $1" | tee -a $LOG
  $PY scripts/07_read_with_llm.py --dataset multitq_orig --setting "$1" --tag $TAG --questions questions.json \
    --sample sample_6000.json --prompt v3 --k 15 --batch 1 --start 0 --end 6000 --pred_dir $OUT \
    2>&1 | grep -v -i warning | tail -1 | tee -a $LOG
}

if pgrep -f "07_read_with_llm.py" >/dev/null; then echo "another reader is running; not starting" | tee -a $LOG; exit 2; fi
read_set tear_window_date hardwindow_date
read_set hardwindow_date tear_window_date
echo "[$(date '+%F %T')] all done" | tee -a $LOG
