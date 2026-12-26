"""Held-out dev sample for the direction and relation-cue rules (designed on questions_devx.json): 6,000 MultiTQ dev
questions that are not in questions_devx.json, drawn per (qtype, answer_type) cell in proportion to the test composition.
Seed 20; MultiTQ dev only (the test file is read for its cell counts, not its questions' answers or lists).
  .venv/bin/python -I scripts/55_dirrel_devy_sample.py   ->   cache/multitq_orig/questions_devy.json"""
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.data.multitq import DEFAULT_TEST  # noqa: E402

N = 6000


def main():
    dev = json.load(open(Path(DEFAULT_TEST).with_name("dev.json")))
    test = json.load(open(ROOT / "cache" / "multitq_orig" / "questions.json"))
    have = {q["quid"] for q in json.load(open(ROOT / "cache" / "multitq_orig" / "questions_devx.json"))}
    share = collections.Counter((q["qtype"], q["answer_type"]) for q in test)
    tot = sum(share.values())
    out = []; rng = random.Random(20)
    for (qt, at), c in sorted(share.items()):
        n = round(N * c / tot)
        pool = sorted((q for q in dev if q["qtype"] == qt and q["answer_type"] == at and q["quid"] not in have), key=lambda q: q["quid"])
        for q in rng.sample(pool, min(n, len(pool))):
            out.append({"quid": q["quid"], "question": q["question"], "rewrite": q["question"], "answers": q["answers"],
                        "answer_type": q["answer_type"], "qtype": q["qtype"], "qlabel": q["qlabel"], "time_level": q["time_level"]})
    dst = ROOT / "cache" / "multitq_orig" / "questions_devy.json"
    assert not dst.exists()
    json.dump(out, open(dst, "w"), ensure_ascii=False)
    print(len(out), "->", dst, dict(collections.Counter((q["qtype"], q["answer_type"]) for q in out)))


if __name__ == "__main__":
    main()
