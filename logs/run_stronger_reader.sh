#!/bin/bash
# Stronger-reader experiment (results/prereg_stronger_reader.md): Qwen2.5-14B-Instruct-4bit, prompt v3, k = 15.
#   bash logs/run_stronger_reader.sh bench [TOKENS]     30-question speed and format check (setting none; default 48)
#   bash logs/run_stronger_reader.sh main N [TOKENS] [SETTINGS]
#        N per type; settings default "none tear_window hardwindow" (read in this order, copies where lists are equal)
# Resumable: rerun to continue. Use with caffeinate -is.
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
TAG=rule_v2_ground_exact_anydate
MODEL=mlx-community/Qwen2.5-14B-Instruct-4bit
MNAME=$(basename $MODEL)
PY=".venv-mlx/bin/python -I"
PYC=".venv/bin/python -I"
LOG=logs/stronger_reader.log
log() { echo "[$(date '+%F %T')] $1" | tee -a $LOG; }
read07() {  # setting sample pred_dir tokens
  $PY scripts/07_read_with_llm.py --dataset multitq_orig --setting "$1" --tag $TAG --questions questions.json \
    --sample "$2" --prompt v3 --k 15 --batch 1 --max_tokens "$4" --pred_dir "$3" --model $MODEL 2>&1 \
    | grep -v -i warning | tail -1 | tee -a $LOG
}
case "$1" in
  bench)
    TOK=${2:-48}; PRED=results/stronger_reader/bench_t$TOK; mkdir -p $PRED
    [ -f cache/multitq_orig/sample_stronger_reader_bench.json ] || $PYC scripts/39_stronger_reader_sample.py --bench | tee -a $LOG
    log "bench start ($MNAME, $TOK tokens)"
    read07 none sample_stronger_reader_bench.json $PRED $TOK
    $PYC - "$PRED/none_${TAG}__${MNAME}__k15__p-v3.jsonl" <<'PYEOF' | tee -a $LOG
import json, re, sys
rs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
pat = re.compile(r"\[.*\]", re.S)
nb = sum(bool(pat.search(r["prediction"])) for r in rs)
ns = sum(r["prediction"].lstrip().startswith("[") for r in rs)
print("format check: %d of %d outputs hold a bracketed list; %d start with it" % (nb, len(rs), ns))
PYEOF
    log "bench done" ;;
  main)
    N=$2; TOK=${3:-48}; SETS=${4:-"none tear_window hardwindow"}; PRED=results/stronger_reader/pred; mkdir -p $PRED
    $PYC scripts/39_stronger_reader_sample.py --n_per_type "$N" | tee -a $LOG
    log "main start ($MNAME, n per type $N, $TOK tokens, settings: $SETS)"
    done_sets=""
    for s in $SETS; do
      if [ -n "$done_sets" ]; then
        $PYC scripts/14_reuse_across_settings.py --dataset multitq_orig --tag $TAG --pred_dir $PRED --target "$s" \
          --sources "$done_sets" --sample sample_stronger_reader.json --prompt v3 --model $MNAME | tee -a $LOG
      fi
      log "reading $s"
      read07 "$s" sample_stronger_reader.json $PRED $TOK
      done_sets="${done_sets:+$done_sets,}$s"
    done
    log "main done" ;;
  *) echo "usage: $0 bench [TOKENS] | main N [TOKENS] [SETTINGS]"; exit 1 ;;
esac
