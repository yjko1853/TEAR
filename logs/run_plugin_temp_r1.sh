#!/bin/bash
# Plug-in experiment on Temp-R1 (results/prereg_plugin_strong_system.md). Resumable: rerun to continue.
#   bash logs/run_plugin_temp_r1.sh dev            24 dev questions, baseline arm (timing rule + fidelity check)
#   bash logs/run_plugin_temp_r1.sh smoke          6 test questions outside the 6,000 sample, all arms (not analysed)
#   bash logs/run_plugin_temp_r1.sh main N         N questions per type, arms none + tear_window (primary pair)
#   bash logs/run_plugin_temp_r1.sh secondary N    adds tear_window_top30 on the same questions
set -u
cd "$(dirname "$0")/.."
PY=".venv-mlx/bin/python -I scripts/36_temp_r1_agent.py"
OUT=results/plugin_strong_system
case "$1" in
  dev)   $PY --split dev --n_per_type 4 --arms none --out_dir $OUT/dev_bench --tag dev ;;
  smoke) $PY --split test --outside_sample --n_per_type 1 --arms none,tear_window,tear_window_top30 --out_dir $OUT/smoke --tag smoke ;;
  main)  $PY --split test --n_per_type "$2" --arms none,tear_window --out_dir $OUT/pred --tag main ;;
  secondary) $PY --split test --n_per_type "$2" --arms none,tear_window,tear_window_top30 --out_dir $OUT/pred --tag main ;;
  *) echo "usage: $0 dev|smoke|main N|secondary N"; exit 1 ;;
esac
