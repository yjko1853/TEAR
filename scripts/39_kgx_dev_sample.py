"""Wider dev sample for the follow-up design (results/prereg_kgx.md): the 4,000 questions of scripts/34 first (same order),
then more equal and first_last questions (entity and time answers). Seed 15; MultiTQ dev only; test not read.
  .venv/bin/python -I scripts/39_kgx_dev_sample.py   ->   cache/multitq_orig/questions_devx.json"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.data.multitq import DEFAULT_TEST  # noqa: E402

EXTRA = [("equal", "entity", 1000), ("equal", "time", 600), ("first_last", "time", 1200), ("first_last", "entity", 400)]


def main():
    dev = json.load(open(Path(DEFAULT_TEST).with_name("dev.json")))
    old = json.load(open(ROOT / "cache" / "multitq_orig" / "questions_dev.json"))
    have = {q["quid"] for q in old}
    out = list(old); rng = random.Random(15)
    for qt, at, n in EXTRA:
        pool = sorted((q for q in dev if q["qtype"] == qt and q["answer_type"] == at and q["quid"] not in have), key=lambda q: q["quid"])
        for q in rng.sample(pool, n):
            out.append({"quid": q["quid"], "question": q["question"], "rewrite": q["question"], "answers": q["answers"],
                        "answer_type": q["answer_type"], "qtype": q["qtype"], "qlabel": q["qlabel"], "time_level": q["time_level"]})
    dst = ROOT / "cache" / "multitq_orig" / "questions_devx.json"
    assert not dst.exists()
    json.dump(out, open(dst, "w"), ensure_ascii=False)
    print(len(out), "->", dst)


if __name__ == "__main__":
    main()
