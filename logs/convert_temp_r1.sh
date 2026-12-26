#!/bin/bash
# Waits for logs/download_temp_r1.sh to finish, checks the checkpoint files, converts to MLX 4-bit (scripts/38).
set -u
cd "$(dirname "$0")/.."
LOG=logs/convert_temp_r1.log
SNAP=$(ls -d "$HOME"/.cache/huggingface/hub/models--kakakanina--Temp-R1-MultiTQ-Llama3.1-8B-instruct/snapshots/*/ | head -1)
{
  echo "=== $(date '+%F %T') waiting for the download"
  until tail -1 logs/download_temp_r1.log | grep -q "=== .* done"; do sleep 15; done
  n=$(ls -L "$SNAP"/model-0000?-of-00007.safetensors 2>/dev/null | wc -l | tr -d ' ')
  echo "=== $(date '+%F %T') download script ended; shards present: $n"
  ls -laL "$SNAP" | awk '{print $5, $9}'
  if [ "$n" != "7" ] || [ ! -f "$SNAP/tokenizer_config.json" ]; then echo "INCOMPLETE CHECKPOINT"; exit 2; fi
  shasum -a 256 "$SNAP"/model-0000?-of-00007.safetensors
  .venv-mlx/bin/python -I scripts/38_temp_r1_convert_mlx.py --src "$SNAP" --dst cache/temp_r1/mlx_4bit || { echo "CONVERT FAILED"; exit 3; }
  ls -la cache/temp_r1/mlx_4bit
  echo "=== $(date '+%F %T') done"
} >> "$LOG" 2>&1
