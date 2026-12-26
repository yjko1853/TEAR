"""Plug-in experiment on Temp-R1 (results/prereg_plugin_strong_system.md), stage 1: the system's fact index.

Encodes Temp-R1's corpus (external/Temp-R1/corpus/full_kg.jsonl, 461,329 facts 'S R O on DATE') with
intfloat/e5-base-v2 the way Temp-R1's index builder does (search_r1/search/index_builder.py as called by
build_index.sh): 'passage: ' prefix, max length 256, mean pooling over the attention mask, L2 normalisation. The
embeddings are kept in float32 (the original encodes in fp16 on a GPU). The exact inner-product search over this matrix
(scripts/35) replaces the FAISS flat index, so torch and faiss never share a process.

Output: cache/temp_r1/e5_fact_emb.npy (N x 768 float32), cache/temp_r1/corpus_contents.json (list of N strings).
Resumable: chunks are written to cache/temp_r1/e5_parts/ and concatenated at the end.
Run with the retrieval environment: .venv/bin/python -I scripts/34_temp_r1_encode_corpus.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from tear.paths import CACHE, EXTERNAL  # noqa: E402

E5 = "intfloat/e5-base-v2"


def load_e5(device: str):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(E5, use_fast=True)
    model = AutoModel.from_pretrained(E5).eval().to(device)
    return tok, model, torch


def encode(texts, tok, model, torch, device: str, prefix: str, max_length: int = 256) -> np.ndarray:
    """Temp-R1's Encoder.encode: prefix, tokenise (max_length, padding, truncation), mean pooling, L2 normalise."""
    inputs = tok([prefix + t for t in texts], max_length=max_length, padding=True, truncation=True,
                 return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs, return_dict=True)
        mask = inputs["attention_mask"]
        last = out.last_hidden_state.masked_fill(~mask[..., None].bool(), 0.0)
        emb = last.sum(dim=1) / mask.sum(dim=1)[..., None]
        emb = torch.nn.functional.normalize(emb, dim=-1)
    return emb.detach().cpu().numpy().astype(np.float32, order="C")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=16384)
    args = ap.parse_args()
    out_dir = CACHE / "temp_r1"; parts = out_dir / "e5_parts"
    parts.mkdir(parents=True, exist_ok=True)
    contents = []
    with open(EXTERNAL / "Temp-R1" / "corpus" / "full_kg.jsonl", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            d = json.loads(line)
            assert d["id"] == str(i)
            contents.append(d["contents"])
    (out_dir / "corpus_contents.json").write_text(json.dumps(contents, ensure_ascii=False))
    n = len(contents)
    print(f"{n} facts; first: {contents[0]}", flush=True)
    tok, model, torch = load_e5(args.device)
    torch.set_num_threads(2)
    t0 = time.time()
    for ci, lo in enumerate(range(0, n, args.chunk)):
        p = parts / f"part_{ci:04d}.npy"
        if p.exists():
            continue
        embs = [encode(contents[b:b + args.batch], tok, model, torch, args.device, "passage: ")
                for b in range(lo, min(n, lo + args.chunk), args.batch)]
        np.save(p, np.concatenate(embs))
        print(f"chunk {ci} ({min(n, lo + args.chunk)}/{n}) {time.time() - t0:.0f}s", flush=True)
    files = sorted(parts.glob("part_*.npy"))
    emb = np.concatenate([np.load(f) for f in files])
    assert emb.shape == (n, 768), emb.shape
    np.save(out_dir / "e5_fact_emb.npy", emb)
    print(f"saved {emb.shape} norms {np.linalg.norm(emb[:3], axis=1)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
