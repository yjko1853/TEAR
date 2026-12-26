#!/bin/bash
# Downloads approved by the user on 2026-12-23 ("Download both"): two cross-encoders and the 8-bit 7B reader.
cd "$(dirname "$0")/.."
.venv/bin/python -I - <<'PY'
from huggingface_hub import snapshot_download
pats = ["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "vocab*", "merges*", "special_tokens*", "sentencepiece*"]
for rid in ["cross-encoder/ms-marco-MiniLM-L-6-v2", "BAAI/bge-reranker-base", "mlx-community/Qwen2.5-7B-Instruct-8bit"]:
    p = snapshot_download(rid, allow_patterns=pats)
    print("done", rid, p, flush=True)
PY
