"""Stronger-reader experiment (results/prereg_stronger_reader.md): the question subsets.

Within each question type the 1,000 quids of cache/multitq_orig/sample_6000.json are shuffled exactly as in the
Temp-R1 plug-in experiment (scripts/36_temp_r1_agent.py ordered_questions: numpy default_rng(20261206), types in a
fixed order), so n = 100 gives the same 600 questions.

  --bench           cache/multitq_orig/sample_stronger_reader_bench.json: positions 201-205 of every type (30 questions
                    for the speed check; never part of the evaluation subset, whose n is at most 200)
  --n_per_type N    cache/multitq_orig/sample_stronger_reader.json: the first N of every type
Run: .venv/bin/python -I scripts/39_stronger_reader_sample.py --bench
"""
import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--n_per_type", type=int, default=0)
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("agent", ROOT / "scripts" / "36_temp_r1_agent.py")
    agent = importlib.util.module_from_spec(spec); spec.loader.exec_module(agent)
    d = ROOT / "cache" / "multitq_orig"
    if args.bench:
        qs = agent.ordered_questions("test", 205)[200 * 6:]
        out, n = d / "sample_stronger_reader_bench.json", 5
    elif args.n_per_type:
        assert args.n_per_type <= 200
        qs = agent.ordered_questions("test", args.n_per_type)
        out, n = d / "sample_stronger_reader.json", args.n_per_type
    else:
        sys.exit("give --bench or --n_per_type")
    quids = [str(q["quid"]) for q in qs]
    assert len(set(quids)) == len(quids) == 6 * n
    out.write_text(json.dumps({"seed": agent.SEED, "n_per_qtype": n, "source": "sample_6000.json", "quids": quids}))
    print(len(quids), dict(Counter(q["qtype"] for q in qs)), "->", out)


if __name__ == "__main__":
    main()
