"""Post hoc (review 10, 2026-12-25): the paraphrase test of the LLM parser (scripts/66_llm_parser.py eval_mtq, registered in
results/prereg_review9_llm_parser.md) repeated with the final list, kgxc_tear_window_date_dr (relation cues also in case
(iii) of group completion, tear/rerank/kgxc.py), in place of kgx0_tear_window_date_dr. Rule and LLM (q14, p5) fields only.

Reads the cached parses; writes results/llm_parser/final_list_check.csv (per wording x parser: hit1 with kgx0 and with kgxc,
and the number of questions whose top-1 fact differs) and final_list_rows.csv (per question).
Run from tear-revision/:  .venv/bin/python -I scripts/73_llm_parser_final.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("p66", ROOT / "scripts" / "66_llm_parser.py")
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)

from tear.data.multitq import stage_query  # noqa: E402
from tear.rerank.kgx import KGIndexX  # noqa: E402
from tear.rerank.kgxc import kgxc_list  # noqa: E402

MODEL = "q14"
rows, per = [], {}
for wording, name in (("orig", "test_orig439"), ("para", "test_para439")):
    ds, items = P.question_set(name)
    keys = [k for k, _ in items]
    pool, qemb = P.subset_pool(ds, keys, "test")
    R = P._rule_fields_test(ds, keys)
    L = P.load(P.C / ds / f"llmparse_{name}__{MODEL}__{P.PV}_fields.json")
    voc = P.load(P.C / ds / "vocab.json"); ents = voc["entities"]; rels = voc["relations"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    Fk = np.load(P.C / ds / "facts.npz"); idx = KGIndexX(Fk["s_id"], Fk["r_id"], Fk["o_id"], Fk["t_days"], len(ents), len(rels))
    femb = np.load(P.C / ds / "fact_emb.npy", mmap_mode="r")
    for lab, Fd in (("rule", R), ("llm", L)):
        sl, an = P.fields_to_dicts(Fd)
        lists = P.tear_gc_dr(pool, qemb, sl, an, ds)
        dr, old = lists["tear_window_date_dr"], lists["kgx0_tear_window_date_dr"]
        new = np.stack([kgxc_list(dr[i], i, stage_query(q), sl.get(pool.key(q)), an.get(pool.key(q)), idx, femb, qemb, e2i,
                                  r2i, Fk, rels) for i, q in enumerate(pool.qs)]).astype(np.int32)
        h_old, h_new = P._hits(old, keys, pool, sl, ds), P._hits(new, keys, pool, sl, ds)
        rows.append({"wording": wording, "parser": lab, "n": len(keys), "hit1_kgx0": h_old.mean(), "hit1_kgxc": h_new.mean(),
                     "top1_differs": int((old[:, 0] != new[:, 0]).sum()), "hit_differs": int((h_old != h_new).sum())})
        per[f"{wording}_{lab}_kgx0"] = h_old; per[f"{wording}_{lab}_kgxc"] = h_new
        print(rows[-1], flush=True)
    per["quid_" + wording] = keys
assert per["quid_orig"] == per["quid_para"]
df = pd.DataFrame(rows)
df.to_csv(P.OUT / "final_list_check.csv", index=False)
pd.DataFrame({"quid": per.pop("quid_orig"), **{k: v for k, v in per.items() if not k.startswith("quid")}}).to_csv(
    P.OUT / "final_list_rows.csv", index=False)
print(df.round(4).to_string(index=False))
