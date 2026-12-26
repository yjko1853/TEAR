"""Development sample for the KG-lookup rule (results/prereg_kg_group.md): MultiTQ dev questions of the types the rule
could touch, in the cache layout of the test pool (cache/multitq_orig/questions_dev.json; 'rewrite' = the original
question, as in questions.json). Counts per type are fixed here, seed 14; the test split is not read.

  .venv/bin/python -I scripts/34_kg_group_dev_sample.py
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.data.multitq import DEFAULT_TEST  # noqa: E402

COUNTS = {"after_first": 1000, "before_last": 1000, "before_after": 1000, "equal_multi": 600, "first_last": 400}


def main():
    dev = json.load(open(Path(DEFAULT_TEST).with_name("dev.json")))
    rng = random.Random(14)
    out = []
    for qt, n in COUNTS.items():
        pool = sorted((q for q in dev if q["qtype"] == qt), key=lambda q: q["quid"])
        for q in rng.sample(pool, n):
            out.append({"quid": q["quid"], "question": q["question"], "rewrite": q["question"], "answers": q["answers"],
                        "answer_type": q["answer_type"], "qtype": q["qtype"], "qlabel": q["qlabel"],
                        "time_level": q["time_level"]})
    dst = ROOT / "cache" / "multitq_orig" / "questions_dev.json"
    assert not dst.exists(), "questions_dev.json exists; the dev sample is fixed once"
    json.dump(out, open(dst, "w"), ensure_ascii=False)
    print(len(out), "dev questions ->", dst)


if __name__ == "__main__":
    main()
