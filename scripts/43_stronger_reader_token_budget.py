"""Post hoc check of the stronger-reader experiment (not pre-registered): the same token budget for both readers.

The 14B reader was read with at most 256 new tokens (registered format rule), the 7B reader's existing predictions with
at most 48. Decoding is greedy, so the first 48 tokens of a 256-token output are the output a 48-token run would have
given. This script re-tokenises every 14B output with the model's own tokenizer, keeps the first 48 tokens and writes
the cut predictions to results/stronger_reader/pred_cut48/. Scoring is then done by the registered report script:

  .venv-mlx/bin/python -I scripts/43_stronger_reader_token_budget.py
  .venv/bin/python -I scripts/40_stronger_reader_report.py --pred_dir results/stronger_reader/pred_cut48 \
      --out_dir results/stronger_reader/cut48

Validation printed by the script: for the 30 speed-check questions both a 48-token output (bench_t48) and a 256-token
output (bench_t256) exist; the cut of the latter is compared with the former.
Only the tokenizer is loaded (no model, no network).
"""
import glob
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from transformers import AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen2.5-14B-Instruct-4bit"
NAME = "{s}_rule_v2_ground_exact_anydate__" + MODEL + "__k15__p-v3.jsonl"
BUDGET = 48


def main():
    snap = sorted(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--mlx-community--" + MODEL + "/snapshots/*")))
    if not snap:
        sys.exit("snapshot of " + MODEL + " not found")
    tok = AutoTokenizer.from_pretrained(snap[-1])

    def cut(text):
        ids = tok.encode(text, add_special_tokens=False)
        return (tok.decode(ids[:BUDGET]) if len(ids) > BUDGET else text), len(ids)

    R = ROOT / "results" / "stronger_reader"
    a = {json.loads(l)["quid"]: json.loads(l)["prediction"] for l in open(R / "bench_t48" / NAME.format(s="none"))}
    b = {json.loads(l)["quid"]: json.loads(l)["prediction"] for l in open(R / "bench_t256" / NAME.format(s="none"))}
    same = sum(cut(b[k])[0].strip() == a[k].strip() for k in a)
    print("validation on the speed-check questions: cut of the 256-token output equals the 48-token output in "
          "%d of %d" % (same, len(a)))
    out = R / "pred_cut48"; out.mkdir(exist_ok=True)
    for s in ("none", "tear_window", "hardwindow"):
        rs = [json.loads(l) for l in open(R / "pred" / NAME.format(s=s)) if l.strip()]
        n_cut = 0; n_tok = 0
        with open(out / NAME.format(s=s), "w") as f:
            for r in rs:
                r["prediction"], n = cut(r["prediction"]); n_cut += n > BUDGET; n_tok += n
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("%s: %d outputs, %d longer than %d tokens (cut), mean length %.1f tokens"
              % (s, len(rs), n_cut, BUDGET, n_tok / len(rs)))


if __name__ == "__main__":
    main()
