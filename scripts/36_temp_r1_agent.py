"""Plug-in experiment on Temp-R1 (results/prereg_plugin_strong_system.md), stage 3: the agent loop on MLX.

A port of Temp-R1's inference loop (external/Temp-R1/search_r1/llm_agent/generation.py as configured by
scripts/multitq/evaluate.sh; the clone is read, never executed) for one question at a time with greedy decoding:

  prompt   the template of scripts/data_process/multitq_search.py (read from that file), one user message, the
           checkpoint's chat template with the generation prompt
  turn     generate until the first </search> or </answer> (the original generates on and cuts there); the action is
           the first complete <search> or <answer> block
  search   observation "\n\n<information>" + "Doc i(Title: <fact>) \n" lines + "</information>\n\n", first 2,400 tokens
  invalid  the original "My previous action is invalid ..." message
  limits   3 turns with search + one final generation without search; rolling context = last 6,200 tokens; segments
           are tokenised separately and concatenated (as the original does); at most 1,024 new tokens per turn
  answer   content of the last <answer>...</answer> of the assistant text

The retrieval service (scripts/35) runs as a child process with the retrieval environment; the arm name is passed with
every search call, and nothing else differs between arms. Generations are cached by the exact context token ids, so
arms share every generation whose context is identical (greedy decoding), and an interrupted run resumes.

Outputs: <out_dir>/<arm>.jsonl (one line per question, with the full assistant text and every search call),
cache/temp_r1/gen_cache_<tag>.jsonl. Run with the MLX environment:
  .venv-mlx/bin/python -I scripts/36_temp_r1_agent.py --split dev --n_per_type 4 --arms none --out_dir results/plugin_strong_system/dev_bench
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

CACHE, EXTERNAL, RESULTS, LOGS = ROOT / "cache", ROOT / "external", ROOT / "results", ROOT / "logs"
MODEL_DIR = CACHE / "temp_r1" / "mlx_4bit"
QTYPES = ["after_first", "before_after", "before_last", "equal", "equal_multi", "first_last"]
SEED = 20261206
MAX_TURNS, TOPK = 3, 30                       # evaluate.sh: max_turns=3, retriever.topk=30
MAX_PROMPT, MAX_OBS, MAX_NEW = 6200, 2400, 1024   # evaluate.sh: 6200, 2400; 1024 is this port's cap (original 5000)
INVALID = ("\nMy previous action is invalid. If I want to search, I should put the query between <search> and "
           "</search>. If I want to give the final answer, I should put the answer between <answer> and </answer>. "
           "Let me try again.\n")


def load_template() -> str:
    """The active f-string of make_prefix in Temp-R1's multitq_search.py, with {question} left as the placeholder."""
    src = (EXTERNAL / "Temp-R1" / "scripts" / "data_process" / "multitq_search.py").read_text(encoding="utf-8")
    blocks = re.findall(r'^        prefix = f"""(.*?)"""', src, re.S | re.M)
    assert len(blocks) == 1, len(blocks)
    t = blocks[0]
    assert t.count("{question}") == 1 and t.replace("{question}", "").count("{") == 0 and "}" not in t.replace(
        "{question}", "")
    return t


def clean_question(q: str) -> str:
    q = q.strip()
    return q + "?" if q and q[-1] != "?" else q


def passages2string(contents) -> str:
    out = ""
    for i, content in enumerate(contents):
        title = content.split("\n")[0]
        text = "\n".join(content.split("\n")[1:])
        out += f"Doc {i + 1}(Title: {title}) {text}\n"
    return out


def cut_response(resp: str) -> str:
    """generation.py _postprocess_responses."""
    if "</search>" in resp:
        return resp.split("</search>")[0] + "</search>"
    if "</answer>" in resp:
        return resp.split("</answer>")[0] + "</answer>"
    return resp


def parse_action(resp: str):
    m = re.search(r"<(search|answer)>(.*?)</\1>", resp, re.DOTALL)
    return (m.group(1), m.group(2).strip()) if m else (None, "")


def extract_solution(content: str):
    """qa_em_format.extract_solution on the assistant text."""
    matches = re.findall(r"<answer>(.*?)</answer>", content, re.DOTALL)
    if not matches:
        return None
    if not [m for m in matches if len(m) < 200]:
        return min(matches, key=len).strip()
    return matches[-1].strip()


class Retriever:
    def __init__(self, log_path: Path):
        self.log = open(log_path, "a")
        self.p = subprocess.Popen([str(ROOT / ".venv" / "bin" / "python"), "-I",
                                   str(ROOT / "scripts" / "35_temp_r1_retrieval_server.py")],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True,
                                  bufsize=1, env={"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
                                                  "OMP_NUM_THREADS": "2", "VECLIB_MAXIMUM_THREADS": "2",
                                                  "PATH": "/usr/bin:/bin", "HOME": str(Path.home())})
        ready = json.loads(self.p.stdout.readline())
        assert ready.get("ready"), ready

    def search(self, quid, query: str, arm: str) -> dict:
        self.p.stdin.write(json.dumps({"op": "search", "quid": quid, "query": query, "arm": arm, "topk": TOPK},
                                      ensure_ascii=False) + "\n")
        self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline())
        if "error" in r:
            raise RuntimeError(r["error"])
        return r

    def close(self):
        try:
            self.p.stdin.close(); self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


class LLM:
    """Greedy generation with one KV cache that is trimmed to the longest common prefix of consecutive contexts."""

    def __init__(self, model_dir: Path, gen_cache_path: Path):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.generate import generate_step
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        self.mx, self.generate_step = mx, generate_step
        self.make_cache, self.trim = make_prompt_cache, trim_prompt_cache
        self.model, self.tokw = load(str(model_dir))
        self.tok = getattr(self.tokw, "_tokenizer", self.tokw)
        self.eos = set(self.tokw.eos_token_ids) | {self.tok.eos_token_id}
        self.kv = self.make_cache(self.model)
        self.kv_tokens = []
        self.gen_cache_path = gen_cache_path
        self.gen_cache = {}
        if gen_cache_path.exists():
            for line in gen_cache_path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line); self.gen_cache[r["k"]] = r
        self.fo = open(gen_cache_path, "a")

    def encode(self, text: str):
        return self.tok.encode(text, add_special_tokens=False)

    def generate(self, ctx: list) -> dict:
        """{'text': raw decoded generation up to the stop, 'n': new tokens, 'cap': hit MAX_NEW, 'cached': bool}."""
        key = hashlib.sha1(np.asarray(ctx, np.int32).tobytes()).hexdigest()
        if key in self.gen_cache:
            return {**self.gen_cache[key], "cached": True, "secs": 0.0}
        mx = self.mx
        valid = min(len(self.kv_tokens), self.kv[0].offset)
        lcp = 0
        for a, b in zip(self.kv_tokens[:valid], ctx):
            if a != b:
                break
            lcp += 1
        lcp = min(lcp, len(ctx) - 1)                       # at least one token must be fed
        extra = self.kv[0].offset - lcp
        if extra > 0:
            self.trim(self.kv, extra)
        if self.kv[0].offset != lcp:                       # cache not trimmable to the prefix: start again
            self.kv = self.make_cache(self.model); lcp = 0
        self.kv_tokens = list(ctx)
        t0 = time.time()
        out, text, cap, eos = [], "", True, False
        for tok_id, _ in self.generate_step(mx.array(ctx[lcp:]), self.model, max_tokens=MAX_NEW,
                                            prompt_cache=self.kv):
            if tok_id in self.eos:
                cap, eos = False, True
                break
            out.append(tok_id); self.kv_tokens.append(tok_id)
            text = self.tok.decode(out, skip_special_tokens=True)
            if "</search>" in text or "</answer>" in text:
                cap = False
                break
        mx.clear_cache()
        rec = {"k": key, "text": text, "n": len(out), "cap": bool(cap and len(out) >= MAX_NEW), "eos": eos}
        self.gen_cache[key] = rec
        self.fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); self.fo.flush()
        return {**rec, "cached": False, "secs": time.time() - t0, "fed": len(ctx) - lcp}


def run_trajectory(llm: LLM, retriever: Retriever, template: str, q: dict, arm: str) -> dict:
    question = clean_question(q["question"])
    prompt = llm.tok.apply_chat_template([{"role": "user", "content": template.replace("{question}", question)}],
                                         add_generation_prompt=True, tokenize=False)
    ids = llm.encode(prompt)
    n_prompt = len(ids)
    assistant, turns, searches = "", [], []
    truncated = False
    t0 = time.time()
    for step in range(MAX_TURNS + 1):
        do_search = step < MAX_TURNS
        if len(ids) > MAX_PROMPT:
            truncated = True
        g = llm.generate(ids[-MAX_PROMPT:])
        resp = cut_response(g["text"])
        action, content = parse_action(resp)
        turns.append({"n": g["n"], "cap": g["cap"], "cached": g["cached"], "secs": round(g["secs"], 2),
                      "action": action})
        ids = ids + llm.encode(resp)
        assistant += resp
        if action == "answer" or not do_search:
            break
        if action == "search":
            r = retriever.search(q["quid"] if arm != "none" else None, content, arm)
            searches.append({"query": content, "ids": r["ids"], "base_ids": r["base_ids"], "changed": r["changed"],
                             "meta": r["meta"]})
            obs = f"\n\n<information>{passages2string(r['contents']).strip()}</information>\n\n"
        else:
            obs = INVALID
        ids = ids + llm.encode(obs)[:MAX_OBS]
        assistant += llm.tok.decode(llm.encode(obs)[:MAX_OBS])
    return {"quid": str(q["quid"]), "arm": arm, "question": q["question"], "answers": q["answers"],
            "qtype": q["qtype"], "qlabel": q["qlabel"], "answer_type": q["answer_type"],
            "time_level": q.get("time_level"), "prediction": extract_solution(assistant), "assistant": assistant,
            "searches": searches, "turns": turns, "n_prompt_tokens": n_prompt, "n_context_tokens": len(ids),
            "truncated": truncated, "secs": round(time.time() - t0, 2)}


def ordered_questions(split: str, n_per_type: int, outside_sample: bool = False) -> list:
    """Per type: seeded shuffle, first n; run order interleaves the types (round i = i-th question of every type)."""
    rng = np.random.default_rng(SEED)
    if split == "dev":
        qs = json.loads((EXTERNAL / "Temp-R1" / "data" / "MultiTQ" / "dev.json").read_text())
        pools = {t: sorted(str(q["quid"]) for q in qs if q["qtype"] == t) for t in QTYPES}
    else:
        qs = json.loads((CACHE / "multitq_orig" / "questions.json").read_text())
        sample = json.loads((CACHE / "multitq_orig" / "sample_6000.json").read_text())["quids"]
        by = {str(q["quid"]): q for q in qs}
        if outside_sample:   # smoke test only: test questions that are not in the reader sample
            used = set(sample)
            pools = {t: sorted(k for k in by if k not in used and by[k]["qtype"] == t) for t in QTYPES}
        else:
            pools = {t: sorted(k for k in sample if by[k]["qtype"] == t) for t in QTYPES}
    by = {str(q["quid"]): q for q in qs}
    picked = {}
    for t in QTYPES:                       # fixed type order, so the draw for a type does not depend on n
        perm = rng.permutation(len(pools[t]))
        picked[t] = [pools[t][i] for i in perm[:n_per_type]]
    return [by[picked[t][i]] for i in range(n_per_type) for t in QTYPES if i < len(picked[t])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--n_per_type", type=int, required=True)
    ap.add_argument("--arms", default="none,tear_window")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--outside_sample", action="store_true", help="smoke test: test questions outside sample_6000")
    ap.add_argument("--tag", default="main", help="generation-cache name")
    ap.add_argument("--model_dir", default=str(MODEL_DIR))
    args = ap.parse_args()
    arms = args.arms.split(",")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    questions = ordered_questions(args.split, args.n_per_type, args.outside_sample)
    (out_dir / "question_order.json").write_text(json.dumps(
        {"split": args.split, "seed": SEED, "n_per_type": args.n_per_type, "outside_sample": args.outside_sample,
         "quids": [str(q["quid"]) for q in questions]}))
    done = {a: set() for a in arms}
    for a in arms:
        p = out_dir / f"{a}.jsonl"
        if p.exists():
            done[a] = {json.loads(l)["quid"] for l in p.read_text().splitlines() if l.strip()}
    todo = [(q, a) for q in questions for a in arms if str(q["quid"]) not in done[a]]
    print(f"{len(questions)} questions x {arms}; {len(todo)} trajectories to run", flush=True)
    if not todo:
        return
    template = load_template()
    llm = LLM(Path(args.model_dir), CACHE / "temp_r1" / f"gen_cache_{args.tag}.jsonl")
    retriever = Retriever(LOGS / "temp_r1_retrieval_server.log")
    files = {a: open(out_dir / f"{a}.jsonl", "a") for a in arms}
    t0 = time.time()
    try:
        for i, (q, a) in enumerate(todo):
            rec = run_trajectory(llm, retriever, template, q, a)
            files[a].write(json.dumps(rec, ensure_ascii=False) + "\n"); files[a].flush()
            if (i + 1) % 10 == 0 or i + 1 == len(todo):
                el = time.time() - t0
                print(f"[{time.strftime('%F %T')}] {i + 1}/{len(todo)} trajectories, {el / (i + 1):.1f} s each, "
                      f"ETA {(len(todo) - i - 1) * el / (i + 1) / 3600:.2f} h", flush=True)
    finally:
        retriever.close()
    print(f"finished {len(todo)} trajectories in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
