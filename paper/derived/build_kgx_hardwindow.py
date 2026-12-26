"""Group completion (final rule set, tear/rerank/kgx.py) on top of the Hard window list, for the ablation row
"Hard window + GC" of the manuscript. Written 2026-12-14 by the final-review session; results/prereg_kgx.md registered
the lists on top of tear_window_date only, so these lists are an addition that the note did not plan (stated in its
Deviations section and in the history document).

Run from the repository root:  .venv/bin/python -I paper/derived/build_kgx_hardwindow.py <dataset> [...]
New files only: cache/<ds>/rerank/{kgx0,kgx}_hardwindow_date_rule_v2_ground_exact_anydate_top30_ids.npy
(kgx0 = without the listing-order tie rule R1, kgx = with it). Check built in: kgx_list with every flag off on the
hardwindow_date list must reproduce the saved kgp_hardwindow_date list exactly; nothing is written otherwise."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from tear.data.multitq import stage_query  # noqa: E402
from tear.rerank.kgx import KGIndexX, kgx_list  # noqa: E402

TAG = "rule_v2_ground_exact_anydate"
for ds in sys.argv[1:]:
    D = Path("cache") / ds; rdir = D / "rerank"
    qs = json.load(open(D / "questions.json")); slots = json.load(open(D / "slots_rule_v2.json"))
    anchors = json.load(open(D / "anchors.json")); voc = json.load(open(D / "vocab.json"))
    ents = voc["entities"]; rels = voc.get("relations") or voc["predicates"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    F = np.load(D / "facts.npz"); idx = KGIndexX(F["s_id"], F["r_id"], F["o_id"], F["t_days"], len(ents), len(rels))
    femb = np.load(D / "fact_emb.npy", mmap_mode="r"); qemb = np.load(D / "q_emb.npy", mmap_mode="r")
    order = [str(x) for x in json.load(open(rdir / "question_order.json"))["question_ids"]]
    assert [str(q["quid"]) for q in qs] == order
    base = np.load(rdir / f"hardwindow_date_{TAG}_top30_ids.npy")
    kgp = np.load(rdir / f"kgp_hardwindow_date_{TAG}_top30_ids.npy")

    def build(**flags):
        return np.stack([kgx_list(base[i], i, stage_query(q), slots.get(str(q["quid"])), anchors.get(str(q["quid"])),
                                  idx, femb, qemb, e2i, r2i, F, **flags) for i, q in enumerate(qs)]).astype(np.int32)

    off = build(ties=False, e1=False, e2=False, f1=False)
    assert np.array_equal(off, kgp), f"{ds}: flags off does not reproduce kgp_hardwindow_date"
    print(ds, "flags off reproduces kgp_hardwindow_date exactly", flush=True)
    for nm, flags in (("kgx0_hardwindow_date", {"ties": False}), ("kgx_hardwindow_date", {})):
        arr = build(**flags); dst = rdir / f"{nm}_{TAG}_top30_ids.npy"
        assert not dst.exists() or np.array_equal(np.load(dst), arr), f"{dst} exists with other content"
        np.save(dst, arr)
        print(ds, nm, arr.shape, "top-15 differs from kgp_hardwindow_date:",
              int((arr[:, :15] != kgp[:, :15]).any(1).sum()), flush=True)
