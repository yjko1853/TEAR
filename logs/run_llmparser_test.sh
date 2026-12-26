#!/bin/zsh
# registered test run (results/prereg_review9_llm_parser.md); started after registration
cd "$(dirname "$0")/.." || exit 1
echo "start $(date '+%F %T')"
shasum -a 256 scripts/66_llm_parser.py
for st in test_para439 test_orig439; do
  .venv-mlx/bin/python -I scripts/66_llm_parser.py parse --set $st --model q14 2>&1 | grep -v Fetching
  .venv/bin/python -I scripts/66_llm_parser.py resolve --set $st --model q14
done
.venv/bin/python -I scripts/66_llm_parser.py eval_mtq --model q14 2>&1 | grep -v "features"
echo "mtq done $(date '+%F %T')"
for st in tl_icews tl_cron; do
  .venv-mlx/bin/python -I scripts/66_llm_parser.py parse --set $st --model q14 2>&1 | grep -v Fetching
  .venv/bin/python -I scripts/66_llm_parser.py resolve --set $st --model q14
done
.venv/bin/python -I scripts/66_llm_parser.py eval_tl --model q14 2>&1 | grep -v "features"
echo "end $(date '+%F %T')"
