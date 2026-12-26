#!/bin/bash
# Downloads for the plug-in experiment on Temp-R1 (2026-12-06). Official sources only; sizes and sources are
# recorded in TEAR_작업_히스토리.md before this script was first run.
#   1. GitHub zjukg/Temp-R1 (shallow clone, ~114 MB): corpus, test questions, reference source (never executed)
#   2. HF intfloat/e5-base-v2 (~440 MB): Temp-R1's retrieval encoder
#   3. HF kakakanina/Temp-R1-MultiTQ-Llama3.1-8B-instruct (32.1 GB, fp32 safetensors): released checkpoint
# Resumable: rerun to continue.
set -u
cd "$(dirname "$0")/.."
LOG=logs/download_temp_r1.log
HF=.venv-mlx/bin/hf
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1
{
  echo "=== $(date '+%F %T') start"
  if [ ! -d external/Temp-R1/.git ]; then
    git clone --depth 1 https://github.com/zjukg/Temp-R1 external/Temp-R1 || echo "CLONE FAILED"
  fi
  (cd external/Temp-R1 && git log -1 --format='Temp-R1 commit %H %cI')
  echo "=== $(date '+%F %T') e5-base-v2"
  $HF download intfloat/e5-base-v2 --include "*.json" "model.safetensors" "vocab.txt" --exclude "onnx/*" "openvino/*" \
    || echo "E5 FAILED"
  echo "=== $(date '+%F %T') Temp-R1 checkpoint"
  for try in 1 2 3 4 5; do
    $HF download kakakanina/Temp-R1-MultiTQ-Llama3.1-8B-instruct && break
    echo "retry $try"; sleep 20
  done
  echo "=== $(date '+%F %T') done"
} >> "$LOG" 2>&1
