"""Pack / unpack the released artefacts (artifacts/README.md). numpy only; no model, no network.

  python -I artifacts/artifacts.py unpack [--cache cache] [--force]
      artifacts/<ds>/*.npz      -> cache/<ds>/<rerank_dir>/<setting>_<tag>_top30_ids.npy + question_order.json
      artifacts/<ds>/*.json.gz  -> cache/<ds>/<name>.json (byte-identical to the files the pipeline wrote)
      artifacts/<ds>/*.json     -> cache/<ds>/<name>.json
      Existing files are kept unless --force.
  python -I artifacts/artifacts.py pack --cache <path to a full cache/> [--out artifacts]
      rebuilds the artefacts from a cache/ written by the pipeline (how this folder was made).
  python -I artifacts/artifacts.py pack-extra --cache <path to a full cache/> [--out artifacts]
      adds the TR-promote variant's lists (*_top30_promote.npz, settings tr_promote, tear_promote, tear_window_promote;
      scripts/28) and the first/last-cue reader samples, and refreshes SHA256SUMS; the other files are left as they are.
  python -I artifacts/artifacts.py pack-ext --cache <path to a full cache/> [--out artifacts]
      adds the lists of the extensions added after v2.1 (stated period, group completion, DR and its cues in group
      completion; *_top30_ext.npz), of the later baselines (*_top30_baselines.npz), the paraphrase lists, the LLM-parser
      outputs and the 1,200-question sample of the 14B reader (EXT below), and refreshes SHA256SUMS.

Each .npz holds one reranking run: ids (questions x settings x 30, int32; fact i = line i of cache/<ds>/sentences.txt),
settings (reranker names, axis 1), question_ids (row order, = rerank/question_order.json), tag and rerank_dir.
The settings are stacked on axis 1 so that zlib sees the largely shared lists of one question together.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TAG = "rule_v2_ground_exact_anydate"
SETTINGS = ["none", "timer4", "timer4_sym", "chrono", "hardwindow", "atc", "tr", "tear", "tear_window"]
# dataset -> (rerank directories to pack, JSON files to gzip, JSON files to copy as is)
SPEC = {
    "multitq_orig": (["rerank"], ["slots_rule_v2.json", "anchors.json", "sample_6000.json",
                      "sample_6000_dateslot.json"], []),
    "multitq_bge": (["rerank"], ["anchors.json"], []),
    "icews18": (["rerank", "rerank_dev"],
                ["questions.json", "questions_dev.json", "slots_rule_v2.json", "slots_rule_v2_dev.json",
                 "anchors.json", "anchors_dev.json", "sample_6000.json"],
                ["questions.meta.json", "questions_dev.meta.json"]),
    "multitq_para_src": ([], ["sample.json", "paraphrases.json"], []),
}


PROMOTE = ["tr_promote", "tear_promote", "tear_window_promote"]
# dataset -> (rerank directories with the promote arrays, JSON files to gzip): the TR-promote experiment (scripts/28)
EXTRA = {
    "multitq_orig": (["rerank"], ["sample_firstlast_cue_3000.json", "sample_first_last_1000.json"]),
    "icews18": (["rerank"], ["sample_reader2000_first_last.json"]),
}


GC = ["hardwindow_date", "tear_window_date", "kg_hardwindow_date", "kg_tear_window_date", "kgp_hardwindow_date",
      "kgp_tear_window_date", "kgx0_hardwindow_date", "kgx0_tear_window_date", "kgx_hardwindow_date",
      "kgx_tear_window_date", "tear_window_date_dr", "kgx0_tear_window_date_dr", "kgx_tear_window_date_dr",
      "kgxc_tear_window_date_dr"]
BASELINES = ["ce_minilm_none", "ce_minilm_hwdate", "ce_bge_none", "ce_bge_hwdate", "entsub_hardwindow_date",
             "entsub_chrono_date", "llmrr_none", "llmlw_none"]
PARA = ["none", "timer4", "timer4_sym", "chrono", "atc", "tr", "tear", "hardwindow", "tear_window", "hardwindow_date",
        "tear_window_date", "kg_hardwindow_date", "kg_tear_window_date", "kgp_hardwindow_date", "kgp_tear_window_date",
        "kgx0_tear_window_date", "kgx_tear_window_date", "tear_window_date_dr", "kgx0_tear_window_date_dr",
        "kgx_tear_window_date_dr", "kgxc_tear_window_date_dr"]
# dataset -> ([(rerank dir, file suffix, settings)], JSON files to gzip): lists and files added after v2.1
EXT = {
    "multitq_orig": ([("rerank", "_ext", GC + ["kgp_tear_window_promote_date", "kgx0_tear_window_promote_date",
                                                "tear_window_promote_date"]),
                      ("rerank", "_baselines", BASELINES)],
                     ["sample_stronger_reader.json", "llmparse_test_orig439__q14__p5.json",
                      "llmparse_test_orig439__q14__p5_fields.json", "llmparser_dev_paraphrases.json"]),
    "multitq_bge": ([("rerank", "_ext", [s for s in GC if s != "kgx0_hardwindow_date"] + ["kgx0_hardwindow_date"])], []),
    "icews18": ([("rerank", "_ext", [s for s in GC if s != "kgx0_hardwindow_date"] + ["kgx0_hardwindow_date"])], []),
    "multitq_para": ([("rerank", "", PARA)],
                     ["anchors.json", "slots_rule_v2.json", "llmparse_test_para439__q14__p5.json",
                      "llmparse_test_para439__q14__p5_fields.json"]),
    "cron": ([], ["llmparse_tl_cron__q14__p5.json", "llmparse_tl_cron__q14__p5_fields.json"]),
    "icews": ([], ["llmparse_tl_icews__q14__p5.json", "llmparse_tl_icews__q14__p5_fields.json"]),
}


def _npz_name(rerank_dir: str, suffix: str = "") -> str:
    return f"{rerank_dir}_{TAG}_top30{suffix}.npz"


def _write_npz(src: Path, p: Path, settings: list, rd: str) -> None:
    arrs = [np.load(src / f"{s}_{TAG}_top30_ids.npy") for s in settings]
    ids = np.stack(arrs, axis=1).astype(np.int32)
    order = json.loads((src / "question_order.json").read_text(encoding="utf-8"))
    qids = np.asarray(order["question_ids"], dtype=np.int64)
    assert ids.shape[0] == len(qids), (p, ids.shape, len(qids))
    np.savez_compressed(p, ids=ids, settings=np.asarray(settings), question_ids=qids, tag=np.asarray(TAG),
                        rerank_dir=np.asarray(rd))
    z = np.load(p)
    for j, s in enumerate(settings):  # round-trip check
        assert np.array_equal(z["ids"][:, j, :], arrs[j]), (p, s)


def _gzip_json(cache: Path, ds: str, name: str, od: Path) -> Path:
    raw = (cache / ds / name).read_bytes()
    p = od / f"{name}.gz"
    with open(p, "wb") as f, gzip.GzipFile(filename=name, mode="wb", fileobj=f, compresslevel=9, mtime=0) as g:
        g.write(raw)
    assert gzip.decompress(p.read_bytes()) == raw
    return p


def _sums(out: Path) -> None:
    lines = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.suffix in {".npz", ".gz", ".json"} and p.parent != out:
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}")
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def pack_extra(cache: Path, out: Path) -> None:
    for ds, (rdirs, gz) in EXTRA.items():
        od = out / ds
        od.mkdir(parents=True, exist_ok=True)
        for rd in rdirs:
            p = od / _npz_name(rd, "_promote")
            _write_npz(cache / ds / rd, p, PROMOTE, rd)
            print(f"{p.relative_to(out)}  ids {np.load(p)['ids'].shape}")
        for name in gz:
            print(f"{_gzip_json(cache, ds, name, od).relative_to(out)}")
    _sums(out)


def pack_ext(cache: Path, out: Path) -> None:
    for ds, (runs, gz) in EXT.items():
        od = out / ds
        od.mkdir(parents=True, exist_ok=True)
        for rd, suffix, settings in runs:
            p = od / _npz_name(rd, suffix)
            _write_npz(cache / ds / rd, p, settings, rd)
            print(f"{p.relative_to(out)}  ids {np.load(p)['ids'].shape}  {p.stat().st_size / 1e6:.1f} MB")
        for name in gz:
            print(f"{_gzip_json(cache, ds, name, od).relative_to(out)}")
    _sums(out)


def pack(cache: Path, out: Path) -> None:
    lines = []
    for ds, (rdirs, gz, plain) in SPEC.items():
        od = out / ds
        od.mkdir(parents=True, exist_ok=True)
        for rd in rdirs:
            src = cache / ds / rd
            arrs = [np.load(src / f"{s}_{TAG}_top30_ids.npy") for s in SETTINGS]
            ids = np.stack(arrs, axis=1).astype(np.int32)
            order = json.loads((src / "question_order.json").read_text(encoding="utf-8"))
            qids = np.asarray(order["question_ids"], dtype=np.int64)
            assert ids.shape[0] == len(qids), (ds, rd, ids.shape, len(qids))
            p = od / _npz_name(rd)
            np.savez_compressed(p, ids=ids, settings=np.asarray(SETTINGS), question_ids=qids,
                                tag=np.asarray(TAG), rerank_dir=np.asarray(rd))
            z = np.load(p)
            for j, s in enumerate(SETTINGS):  # round-trip check
                assert np.array_equal(z["ids"][:, j, :], arrs[j]), (ds, rd, s)
            print(f"{p.relative_to(out)}  ids {ids.shape}")
        for name in gz:
            raw = (cache / ds / name).read_bytes()
            p = od / f"{name}.gz"
            with open(p, "wb") as f, gzip.GzipFile(filename=name, mode="wb", fileobj=f, compresslevel=9, mtime=0) as g:
                g.write(raw)
            assert gzip.decompress(p.read_bytes()) == raw
            print(f"{p.relative_to(out)}")
        for name in plain:
            shutil.copyfile(cache / ds / name, od / name)
            print(f"{(od / name).relative_to(out)}")
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.suffix in {".npz", ".gz", ".json"} and p.parent != out:
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}")
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write(p: Path, data: bytes, force: bool) -> bool:
    if p.exists() and not force:
        return False
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return True


def unpack(cache: Path, force: bool) -> None:
    n_new = n_kept = 0
    for ds in list(SPEC) + [d for d in EXT if d not in SPEC]:
        ad = HERE / ds
        cd = cache / ds
        for p in sorted(ad.glob("*.npz")):
            z = np.load(p)
            rd, tag = str(z["rerank_dir"]), str(z["tag"])
            order = json.dumps({"question_ids": [int(q) for q in z["question_ids"]]}).encode("utf-8")
            ok = _write(cd / rd / "question_order.json", order, force)
            n_new, n_kept = n_new + ok, n_kept + (not ok)
            for j, s in enumerate(z["settings"]):
                t = cd / rd / f"{s}_{tag}_top30_ids.npy"
                if t.exists() and not force:
                    n_kept += 1
                    continue
                t.parent.mkdir(parents=True, exist_ok=True)
                np.save(t, np.ascontiguousarray(z["ids"][:, j, :]))
                n_new += 1
        for p in sorted(ad.glob("*.json.gz")):
            ok = _write(cd / p.name[:-3], gzip.decompress(p.read_bytes()), force)
            n_new, n_kept = n_new + ok, n_kept + (not ok)
        for p in sorted(ad.glob("*.json")):
            ok = _write(cd / p.name, p.read_bytes(), force)
            n_new, n_kept = n_new + ok, n_kept + (not ok)
    print(f"written {n_new} files under {cache}, kept {n_kept} existing (use --force to overwrite)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("unpack")
    u.add_argument("--cache", type=Path, default=ROOT / "cache")
    u.add_argument("--force", action="store_true")
    for name in ("pack", "pack-extra", "pack-ext"):
        k = sub.add_parser(name)
        k.add_argument("--cache", type=Path, required=True)
        k.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()
    if args.cmd == "pack":
        pack(args.cache.resolve(), args.out.resolve())
    elif args.cmd == "pack-extra":
        pack_extra(args.cache.resolve(), args.out.resolve())
    elif args.cmd == "pack-ext":
        pack_ext(args.cache.resolve(), args.out.resolve())
    else:
        unpack(args.cache.resolve(), args.force)


if __name__ == "__main__":
    main()
