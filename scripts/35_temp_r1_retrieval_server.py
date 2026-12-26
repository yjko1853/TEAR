"""Plug-in experiment on Temp-R1 (results/prereg_plugin_strong_system.md), stage 2: the retrieval service.

Stands in for Temp-R1's retrieval server (search_r1/search/retrieval_server.py: e5-base-v2 query encoder with the
'query: ' prefix, exact inner product, top 30) and is the one place where TEAR is inserted. It speaks JSON lines on
stdin / stdout so that it can run as a child of the MLX agent (scripts/36): torch lives here, MLX in the parent, and
FAISS is not used (the exact search is a numpy matrix product over cache/temp_r1/e5_fact_emb.npy).

request   {"op": "search", "quid": "3000026" or null, "query": "...", "arm": "none", "topk": 30}
response  {"ids": [...], "scores": [...], "contents": [...], "base_ids": [...], "changed": bool, "meta": {...}}

arms
  none               the retriever's top-k for the agent's query (the system as released)
  tear_window        pool = the retriever's top 1,000 for the agent's query; TEAR's scores (tear.rerank, unchanged, main
                     setting of the manuscript) reorder the pool; the top-k of the new order is returned
  tear_window_top30  the same scores applied to the baseline's top-k only (same facts, new order)
Labels (answer slot, topic entity), cues, dates and anchors come from the original question, looked up by quid in
cache/multitq_orig; the agent's query text is used for retrieval only. Fact i of Temp-R1's corpus is fact i of
cache/multitq_orig/facts.npz (checked when the experiment was set up: 461,329 of 461,329 identical).
Run by scripts/36 as: .venv/bin/python -I scripts/35_temp_r1_retrieval_server.py
"""
import json
import os
import sys
from pathlib import Path

PROTO = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")   # protocol channel
sys.stdout = sys.stderr                                                # library prints must not reach it

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from tear.data.candidates import CandidatePool  # noqa: E402
from tear.paths import CACHE  # noqa: E402
from tear.rerank.core import rerank  # noqa: E402
from tear.rerank.features import build_features  # noqa: E402
from tear.utils.io import load_json  # noqa: E402

POOL_N = 1000
LAM = 0.8
MAIN = dict(date_granularity="any", atc_match="exact", date_parser="v2", equal_window=True)   # manuscript main setting


class FactTable(CandidatePool):
    """The fields of CandidatePool that build_features reads, without the cached top-1000 arrays of the manuscript's
    retriever (the candidates here come from Temp-R1's retriever, one search call at a time)."""

    def __init__(self, ds: str = "multitq_orig"):
        d = CACHE / ds
        self.ds, self.d = ds, d
        f = np.load(d / "facts.npz")
        voc = load_json(d / "vocab.json")
        self.ents, self.rels, self.tss = voc["entities"], voc["relations"], voc["timestamps"]
        self.s, self.r, self.o = f["s_id"], f["r_id"], f["o_id"]
        self.ts_start = self.ts_end = f["t_id"]
        self.date = self.start = self.end = f["t_days"].astype(np.int64)
        self.qkey, self.cue_field, self.interval = "quid", "rewrite", False   # multitq_orig: 'rewrite' = the question
        self.E, self.R = len(self.ents), len(self.rels)
        self.sent_lower = None   # only read by the substring ATC rule, which the main setting does not use
        self.qby = {str(q["quid"]): q for q in load_json(d / "questions.json")}
        self.qs, self.ids = [], None

    def view(self, q: dict, cand_ids: np.ndarray) -> "FactTable":
        v = object.__new__(FactTable)
        v.__dict__.update(self.__dict__)
        v.qs, v.ids = [q], cand_ids[None, :]
        return v


class Service:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(2)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained("intfloat/e5-base-v2", use_fast=True)
        self.enc = AutoModel.from_pretrained("intfloat/e5-base-v2").eval()
        d = CACHE / "temp_r1"
        self.emb = np.load(d / "e5_fact_emb.npy")
        self.contents = load_json(d / "corpus_contents.json")
        assert len(self.contents) == self.emb.shape[0]
        self.table = FactTable()
        assert len(self.table.s) == self.emb.shape[0]
        self.slots = load_json(CACHE / "multitq_orig" / "slots_rule_v2.json")
        self.anchors = load_json(CACHE / "multitq_orig" / "anchors.json")

    def encode_query(self, query: str) -> np.ndarray:
        torch = self.torch
        inputs = self.tok(["query: " + query], max_length=256, padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            out = self.enc(**inputs, return_dict=True)
            mask = inputs["attention_mask"]
            last = out.last_hidden_state.masked_fill(~mask[..., None].bool(), 0.0)
            emb = torch.nn.functional.normalize(last.sum(dim=1) / mask.sum(dim=1)[..., None], dim=-1)
        return emb[0].numpy().astype(np.float32)

    def top(self, query: str, n: int):
        scores = self.emb @ self.encode_query(query)
        idx = np.argpartition(-scores, n)[:n]
        idx = idx[np.lexsort((idx, -scores[idx]))]   # by score, ties by fact id
        return idx.astype(np.int64), scores[idx].astype(np.float32)

    def tear_order(self, quid: str, ids: np.ndarray, sims: np.ndarray):
        """TEAR's permutation of the candidates (indices into ids) and which rules fired."""
        q = self.table.qby[quid]
        F = build_features(self.table.view(q, ids), self.slots, anchors=self.anchors, **MAIN)
        perm = rerank("tear_window", sims[None, :], F, LAM, LAM)[0]
        m = F["meta"].iloc[0]
        meta = {"slot": m["slot"], "topic": m["topic"], "tr_fired": bool(m["tr_fired"]),
                "has_window": bool(m["has_window"]), "anchor_used": bool(m.get("anchor_used", False)),
                "n_atc": int(F["atc"][0].sum()), "n_tr_nonrep": int(F["tr"][0].sum()) if m["tr_fired"] else 0,
                "n_in_window": int(F["window"][0].sum()), "pool": int(len(ids))}
        return perm, meta

    def search(self, req: dict) -> dict:
        arm, k, quid = req.get("arm", "none"), int(req.get("topk", 30)), req.get("quid")
        ids, sims = self.top(req["query"], POOL_N)
        base = ids[:k]
        meta = {}
        if arm == "none":
            out_ids, out_sc = base, sims[:k]
        elif arm == "tear_window":
            perm, meta = self.tear_order(str(quid), ids, sims)
            out_ids, out_sc = ids[perm[:k]], sims[perm[:k]]
        elif arm == "tear_window_top30":
            perm, meta = self.tear_order(str(quid), base, sims[:k])
            out_ids, out_sc = base[perm], sims[:k][perm]
        else:
            raise ValueError(arm)
        return {"ids": [int(i) for i in out_ids], "scores": [float(x) for x in out_sc],
                "contents": [self.contents[int(i)] for i in out_ids], "base_ids": [int(i) for i in base],
                "changed": bool(list(out_ids) != list(base)), "meta": meta}


def main():
    svc = Service()
    PROTO.write(json.dumps({"ready": True, "facts": int(svc.emb.shape[0])}) + "\n")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = {"ok": True} if req.get("op") == "ping" else svc.search(req)
        except Exception as e:   # the agent decides what to do with a failed call
            resp = {"error": f"{type(e).__name__}: {e}"}
        PROTO.write(json.dumps(resp, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
