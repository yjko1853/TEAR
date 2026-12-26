"""LLM parser swap (9th mock review, D1-2; results/llm_parser/dev_log.md, results/prereg_review9_llm_parser.md).

The rule parser (answer slot, topic entity, event anchor = type + reference phrase) is replaced by a local LLM that
outputs the same fields; the fields go unchanged into the same KG operations (AnchorResolver, ATC, TR, window, stated
period, group completion, DR = the TEAR+GC+DR list kgx0_tear_window_date_dr). Cue words, stated dates and DR's cue words
stay lexical. New files only (cache/<ds>/llmparse_*, results/llm_parser/*); saved lists and labels are read, never written.

Steps (venv in brackets; torch and faiss never in one process, faiss never imported here):
  sets                       [.venv]  dev design / check samples -> results/llm_parser/sets.json
  gen_dev_para               [.venv-mlx] dev paraphrases with the test generator -> cache/multitq_orig/llmparser_dev_paraphrases.json
  parse --set S --model M    [.venv-mlx] LLM output per question -> cache/<ds>/llmparse_<S>__<model>__<pv>.json (resumable)
  resolve --set S --model M  [.venv]  entity mapping + AnchorResolver -> ..._fields.json {key: {slot record, anchor record}}
  dev_report --model M       [.venv]  G1-G3 of results/llm_parser/dev_log.md
  eval_mtq --model M         [.venv]  test: TEAR+GC+DR LLM-free Hit@1 with rule vs LLM fields on the 439 + 439
  eval_tl --model M          [.venv]  test: TimelineKGQA slot accuracy and coverage@15
"""
import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
C = ROOT / "cache"
OUT = ROOT / "results" / "llm_parser"
PV = "p5"   # frozen for the dev check and the test; p4 replaced; # p3 (unbalanced examples) replaced; # p2 (slot names, 0.53 slot agreement on dev_design) replaced; # p1 (JSON output, no prefix cache): 16 dev_design questions only, 10:24, replaced for speed and errors
MODELS = {"q7": "mlx-community/Qwen2.5-7B-Instruct-4bit", "q14": "mlx-community/Qwen2.5-14B-Instruct-4bit"}
MULTI = ("after_first", "before_last", "equal_multi")
# dev questions whose wording (or a variant written from it) appears in the prompt examples: excluded from the dev sets
EXAMPLE_DEV_QUESTIONS = (
    "Who did Juan Carlos I praise last, before France?",
    "Which country was the first to be praised by France after the Tamil rebels?",
    "Who was the first to visit Ireland after Kemal Unakitan?",
    "Who made optimistic remarks about Qatar in the same month as the Qatari leader?",
    "After Xi Jinping, which country was the first to want to engage in diplomatic cooperation with Qatar?",
    "After the government of Bermuda, which country did Japan want to meet first?",
    "After Lesotho, who was the first country to be praised by Xi Jinping?",
    "Who was the last person to visit Iran before the Algerian Ministry of Education?",
    "Who would wish to negotiate with France on the same month of Julie Bishop?",
    "Before France, who last did Wen Jiabao accuse?",
)

MTQ_PROMPT = """You read questions about events between countries, organisations and people (visit, praise, criticise, make a request, sign an agreement, express intent to meet, and so on). In each event a doer acts towards a receiver on some date.
For the question, write one line with five fields separated by " | ":
doer | action | receiver | constraint | reference
- doer, action, receiver: the asked event. The question asks for one participant (introduced by who, whom, which country, and so on): write ? in its place, as doer or as receiver, and copy the other participant's name as written. Write exactly one ?, unless the question asks when; then both participants are named and there is no ?.
- constraint: before, after, same_day, same_month or same_year if the asked event is placed in time relative to another event (words such as before, after, prior to, following, preceding, earlier than, later than, in the same month as, the year when ... did); none if there is no such event. A written date is not an event.
- reference: the person, country or organisation of that other event, copied as written; - if the constraint is none.
Who does the action decides the fields: "Who was the last to praise Iran?" asks for someone who praised Iran, so the line starts "? | praise | Iran". "Who was praised by China?" and "Who received praise from China?" ask for someone China praised: "China | praise | ?". "Which country did Iran negotiate with?": "Iran | negotiate with | ?". Always write the action in the active voice ("reject", not "be rejected by").
Write only the line.

Question: Who was the first to visit Ireland after Kemal Unakitan?
? | visit | Ireland | after | Kemal Unakitan
Question: Who did Juan Carlos I praise last, before France?
Juan Carlos I | praise | ? | before | France
Question: Who was the last person to visit Iran before the Algerian Ministry of Education?
? | visit | Iran | before | the Algerian Ministry of Education
Question: Which country was the first to be praised by France after the Tamil rebels?
France | praise | ? | after | the Tamil rebels
Question: Who made optimistic remarks about Qatar in the same month as the Qatari leader?
? | make optimistic remarks about | Qatar | same_month | the Qatari leader
Question: After the government of Bermuda, which country did Japan want to meet first?
Japan | want to meet | ? | after | the government of Bermuda
Question: After Xi Jinping, which country was the first to want to engage in diplomatic cooperation with Qatar?
? | want to engage in diplomatic cooperation with | Qatar | after | Xi Jinping
Question: Before France, who last did Wen Jiabao accuse?
Wen Jiabao | accuse | ? | before | France
Question: Following Xi Jinping, which country first expressed the wish to cooperate diplomatically with Qatar?
? | wish to cooperate diplomatically with | Qatar | after | Xi Jinping
Question: Which country received praise from Xi Jinping first, after Lesotho had?
Xi Jinping | praise | ? | after | Lesotho
Question: Who was the final visitor to Iran preceding the visit of the Algerian Ministry of Education?
? | visit | Iran | before | the Algerian Ministry of Education
Question: Who wanted to negotiate with France during the month when Julie Bishop did?
? | want to negotiate with | France | same_month | Julie Bishop
Question: Prior to France, whom did Wen Jiabao accuse last?
Wen Jiabao | accuse | ? | before | France
Question: Which country was the first to criticise Japan after Chile?
? | criticise | Japan | after | Chile
Question: Spain was rejected by whom on the same day as the Prime Minister of Italy?
? | reject | Spain | same_day | the Prime Minister of Italy
Question: In which year did Iran last criticise Israel?
Iran | criticise | Israel | none | -
"""
QUESTION_LINE = "Question: {question}\n"
MTQ_VALUES = {"constraint": ("before", "after", "same_day", "same_month", "same_year", "none")}
ANCHOR_TYPE = {"before": "before", "after": "after", "same_day": "day", "same_month": "month", "same_year": "year"}


def mtq_prompt(question: str) -> str:
    return MTQ_PROMPT + QUESTION_LINE.replace("{question}", question)


def parse_line(text: str, values: dict) -> dict | None:
    """'doer | action | receiver | constraint | reference' (first line with five fields; ? marks the asked participant)
    -> {answer: subject / object / time, topic, constraint, reference, event}. TimelineKGQA (values has 'asks'):
    'subject | relation | object | asks' with asks in entity / start / end."""
    tl = "asks" in values
    for ln in (text or "").splitlines():
        parts = [x.strip() for x in ln.split("|")]
        if len(parts) != (4 if tl else 5):
            continue
        doer, act, recv = parts[0], parts[1], parts[2]
        q_d, q_r = doer in ("?", ""), recv in ("?", "")
        if tl:
            asks = parts[3].lower()
            if asks not in values["asks"]:
                return None
            if asks == "entity":
                if q_d == q_r:
                    return None
                ans = "subject" if q_d else "object"
            else:
                ans = asks
            return {"answer": ans, "topic": recv if q_d else doer, "constraint": "none", "reference": "",
                    "event": [doer, act, recv]}
        con = parts[3].lower().replace(" ", "_")
        if con not in values["constraint"] or (q_d and q_r):
            return None
        ans = "subject" if q_d else "object" if q_r else "time"
        return {"answer": ans, "topic": recv if q_d else doer, "constraint": con,
                "reference": "" if parts[4] in ("-", "") else parts[4], "event": [doer, act, recv]}
    return None


def parse_json(text: str, values: dict) -> dict | None:
    """First {...} object of the output with every field present and every closed field in its allowed values."""
    m = re.search(r"\{.*?\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    need = set(values) | {"topic", "reference"}
    if not isinstance(d, dict) or not need <= set(d):
        return None
    for k, allowed in values.items():
        d[k] = str(d[k]).strip().lower()
        if d[k] not in allowed:
            return None
    d["topic"], d["reference"] = str(d["topic"] or "").strip(), str(d["reference"] or "").strip()
    return d


def load(p):
    return json.load(open(p, encoding="utf-8"))


def save(obj, p):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + ".tmp")
    json.dump(obj, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    tmp.replace(p)


# --------------------------------------------------------------------------------------------------- sets
def make_sets():
    from tear.data.paraphrase import in_population
    qs = load(C / "multitq_orig" / "questions_devx.json")
    ex = set(EXAMPLE_DEV_QUESTIONS)
    rng = random.Random(0)
    design, check = [], []
    for t in MULTI:
        pool = sorted(str(q["quid"]) for q in qs if q["qtype"] == t and in_population(q) and q["question"] not in ex)
        pick = rng.sample(pool, 60)
        design += pick[:20]; check += pick[20:]
    out = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "source": "cache/multitq_orig/questions_devx.json",
           "population": "multi-constraint, paraphrase population, prompt-example questions excluded", "seed": 0,
           "dev_design": design, "dev_check": check}
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "sets.json").exists():
        old = load(OUT / "sets.json")
        assert old["dev_design"] == design and old["dev_check"] == check, "sets.json differs"
        print("sets.json unchanged"); return
    save(out, OUT / "sets.json")
    print(f"dev_design {len(design)}, dev_check {len(check)}")


def gen_dev_para():
    """Dev paraphrases with the generator and validity filter of the test paraphrases (scripts/21)."""
    from tear.data import paraphrase as para
    from tear.labeling.rules import build_mentioner
    from tear.reader.mlx_reader import MLXReader
    sets = load(OUT / "sets.json")
    qs = {str(q["quid"]): q for q in load(C / "multitq_orig" / "questions_devx.json")}
    mention = build_mentioner(load(C / "multitq_orig" / "vocab.json")["entities"])
    path = C / "multitq_orig" / "llmparser_dev_paraphrases.json"
    done = load(path) if path.exists() else {}
    todo = [k for k in sets["dev_design"] + sets["dev_check"] if k not in done]
    print(f"dev paraphrases done {len(done)}, todo {len(todo)}", flush=True)
    reader, t0 = MLXReader(max_tokens=80), time.time()
    for i, k in enumerate(todo, 1):
        raw = reader.answer(para.prompt_for(qs[k]["question"]))
        p = para.clean_output(raw)
        done[k] = {"paraphrase": p, "raw": raw, **para.check(qs[k]["question"], p, mention)}
        if i % 20 == 0 or i == len(todo):
            save(done, path)
            print(f"{i}/{len(todo)}  {(time.time() - t0) / i:.2f} s/question", flush=True)
    print(f"valid {sum(v['valid'] for v in done.values())}/{len(done)}")


# --------------------------------------------------------------------------------------------------- question sets
def question_set(name: str):
    """(dataset dir name, [(key, text)]) of a named set."""
    if name.startswith("dev_"):
        sets = load(OUT / "sets.json")
        part, wording = name.rsplit("_", 1)          # dev_design_orig, dev_check_para, ...
        keys = sets[part]
        if wording == "orig":
            qs = {str(q["quid"]): q for q in load(C / "multitq_orig" / "questions_devx.json")}
            return "multitq_orig", [(k, qs[k]["question"]) for k in keys]
        paras = load(C / "multitq_orig" / "llmparser_dev_paraphrases.json")
        return "multitq_orig", [(k, paras[k]["paraphrase"]) for k in keys if paras[k]["valid"]]
    if name in ("test_orig439", "test_para439"):
        from tear.data.multitq import stage_query
        qp = load(C / "multitq_para" / "questions.json")
        valid = [str(q["quid"]) for q in qp if q["paraphrase_valid"]]
        assert len(valid) == 439
        if name == "test_para439":
            by = {str(q["quid"]): q for q in qp}
            return "multitq_para", [(k, stage_query(by[k])) for k in valid]
        q0 = {str(q["quid"]): q for q in load(C / "multitq_orig" / "questions.json")}
        return "multitq_orig", [(k, stage_query(q0[k])) for k in valid]
    if name.startswith(("tl_", "tlval_")):            # tl_icews, tl_cron (test sample), tlval_icews, tlval_cron
        ds = name.split("_", 1)[1]
        if name.startswith("tlval_"):  # noqa
            vs = load(OUT / f"tlval_{ds}.json")
            return ds, [(r["key"], r["question"]) for r in vs]
        sm = load(OUT / f"tl_sample_{ds}.json")
        qs = {str(q["qid"]): q for q in load(C / ds / "questions.json")}
        return ds, [(k, qs[k]["question"]) for k in sm["keys"]]
    raise ValueError(name)


def parse_path(name, model):
    ds, _ = question_set(name) if not name.startswith(("tl_", "tlval_")) else (name.split("_", 1)[1], None)
    return C / ds / f"llmparse_{name}__{model}__{PV}.json"


def run_parse(name: str, model: str, batch: int, limit: int = 0):
    ds, items = question_set(name)
    if limit:
        items = items[:limit]
    tl = name.startswith(("tl_", "tlval_"))
    build = tl_prompt if tl else mtq_prompt
    values = TL_VALUES if tl else MTQ_VALUES
    path = C / ds / f"llmparse_{name}__{model}__{PV}.json"
    done = load(path) if path.exists() else {}
    todo = [(k, t) for k, t in items if k not in done]
    print(f"{name} {model}: done {len(done)}, todo {len(todo)}", flush=True)
    if not todo:
        return
    gen = CachedParser(MODELS[model], TL_PROMPT_PREFIX() if tl else MTQ_PROMPT)
    t0 = time.time()
    for n, (k, t) in enumerate(todo, 1):
        raw = gen(build(t))
        done[k] = {"text": t, "raw": raw, "parsed": parse_line(raw, values)}
        if n % 25 == 0 or n == len(todo):
            save(done, path)
            print(f"{n}/{len(todo)}  {(time.time() - t0) / n:.2f} s/question", flush=True)
    save(done, path)


class CachedParser:
    """Greedy MLX generation with the KV cache of the shared prompt prefix (instructions + examples) computed once and
    trimmed back after each question; the output equals uncached greedy decoding of the same tokens."""

    def __init__(self, model_id: str, prefix_user_text: str, max_tokens: int = 40):
        import mlx.core as mx
        from mlx_lm import generate, load, stream_generate
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        from mlx_lm.sample_utils import make_sampler
        self.mx, self._generate, self._trim, self._stream = mx, generate, trim_prompt_cache, stream_generate
        self.model, self.tok = load(model_id)
        self.sampler, self.max_tokens = make_sampler(temp=0.0), max_tokens
        s = self._chat(prefix_user_text + "Question: X\n")
        self.prefix_ids = self.tok.encode(s[:s.index(prefix_user_text) + len(prefix_user_text)], add_special_tokens=False)
        self.P = len(self.prefix_ids)
        self.cache = make_prompt_cache(self.model)
        self.model(mx.array(self.prefix_ids)[None], cache=self.cache)
        mx.eval([c.state for c in self.cache])
        self.n_uncached = 0

    def _chat(self, user_text: str) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": user_text}], add_generation_prompt=True,
                                            tokenize=False)

    def __call__(self, user_text: str) -> str:
        ids = self.tok.encode(self._chat(user_text), add_special_tokens=False)
        if ids[:self.P] != self.prefix_ids:          # tokenisation differs at the boundary: no cache for this one
            self.n_uncached += 1
            return self._generate(self.model, self.tok, prompt=ids, max_tokens=self.max_tokens, sampler=self.sampler,
                                  verbose=False)
        out = ""
        for r in self._stream(self.model, self.tok, prompt=ids[self.P:], max_tokens=self.max_tokens, sampler=self.sampler,
                              prompt_cache=self.cache):
            out += r.text
            if "\n" in out.strip():       # first line written: stop decoding (greedy, so the line is unchanged)
                break
        self._trim(self.cache, self.cache[0].offset - self.P)
        return out


# --------------------------------------------------------------------------------------------------- TimelineKGQA prompt
TL_PROMPT = """You read questions about facts with a time interval: a subject, a relation, an object, a start date and an end date (for example: X Affiliation To Y from 2001 to 2005; X member of sports team Y; X award received Y; X position held Y).
For the question, write one line with four fields separated by " | ":
subject | relation | object | asks
- subject, relation, object: the asked fact. Write ? for the participant the question asks for and copy the other participant's name as written. Other facts named in the question only fix the time; leave them out.
- asks: entity if the question asks for a participant, start if it asks when the fact began, end if it asks when it ended (then both participants are named and there is no ?).
Write only the line.

{examples}"""
TL_VALUES = {"asks": ("entity", "start", "end")}
TL_EXAMPLES = {}   # filled from results/llm_parser/tl_examples.json (validation questions)


def TL_PROMPT_PREFIX() -> str:  # noqa: N802
    return TL_PROMPT.replace("{examples}", TL_EXAMPLES.get("text", ""))


def tl_prompt(question: str) -> str:
    return TL_PROMPT_PREFIX() + QUESTION_LINE.replace("{question}", question)


# =================================================================================================== numpy / torch steps
TAG = "rule_v2_ground_exact_anydate"


def _encoder():
    from tear.retrieval.encoder import load_encoder
    return load_encoder("cpu", 4)[0]


def _encode(model, texts, batch=64):
    import numpy as np
    if not texts:
        return np.zeros((0, 768), np.float32)
    e = model.encode(list(texts), batch_size=batch, show_progress_bar=False, convert_to_numpy=True)
    return (e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


def _entity_emb(ds, ents, enc):
    import numpy as np
    for p in (C / ds / "entity_emb.npy", C / ds / "llmparser_entity_emb.npy"):
        if p.exists():
            e = np.load(p)
            assert e.shape[0] == len(ents)
            return e
    e = _encode(enc, ents, 256)
    np.save(C / ds / "llmparser_entity_emb.npy", e)
    return e


class EntityMap:
    """LLM string -> KG entity: (1) exact normalised name, (2) longest name / sector entity named in the string
    (tear.labeling.rules matchers), (3) the most similar entity name (all-mpnet-base-v2 cosine >= 0.5, the anchor tau)."""

    def __init__(self, ents, ent_emb, enc, tau=0.5):
        from tear.labeling.rules import _norm, build_mentioner, build_sector_matcher
        self.ents, self.E, self.enc, self.tau, self._norm = ents, ent_emb, enc, tau, _norm
        self.mention, self.sector = build_mentioner(ents), build_sector_matcher(ents)
        self.n2e = {}
        for e in ents:
            self.n2e.setdefault(_norm(e), e)

    def __call__(self, s: str, vec=None):
        import numpy as np
        if not s:
            return None, "empty"
        n = self._norm(s)
        if n in self.n2e:
            return self.n2e[n], "exact"
        c = self.mention(s) + self.sector(s)
        if c:
            return max(c, key=len), "mention"
        if self.E is None:              # TimelineKGQA: names are written as in the KG; no embedding stage
            return None, "unmapped"
        v = vec if vec is not None else _encode(self.enc, [s])[0]
        sims = self.E @ v
        j = int(np.argmax(sims))
        return (self.ents[j], "embedding") if sims[j] >= self.tau else (None, "unmapped")


def resolve(args):
    """LLM output -> slot record and anchor record (AnchorResolver of the rules) per question."""
    import numpy as np
    from tear.labeling.anchor import AnchorResolver
    name, model = args.set, args.model
    ds, items = question_set(name)
    tl = name.startswith(("tl_", "tlval_"))
    P = load(C / ds / f"llmparse_{name}__{model}__{PV}.json")
    voc = load(C / ds / "vocab.json"); ents = voc["entities"]
    enc = None if tl else _encoder()
    emap = EntityMap(ents, None if tl else _entity_emb(ds, ents, enc), enc)
    keys = [k for k, _ in items]
    texts = [t for _, t in items]
    out = {}
    if tl:
        for k in keys:
            d = P[k]["parsed"]
            if d is None:
                out[k] = {"slot": {"answer_slot": None, "topic_entity": "", "topic_source": "llm_invalid"}, "anchor": None}
                continue
            topic, how = emap(d["topic"])
            a = d["answer"]
            rec = {"answer_slot": "timestamp" if a in ("start", "end") else a, "topic_entity": topic or "",
                   "topic_source": f"llm_{how}"}
            if a in ("start", "end"):
                rec["time_end"] = a == "end"
            out[k] = {"slot": rec, "anchor": None}
        save(out, C / ds / f"llmparse_{name}__{model}__{PV}_fields.json")
        print(f"{name}: {len(out)} records"); return
    # MultiTQ: question vectors = the stage's own question embeddings where they exist (test), else encoded here
    if name.startswith("test_"):
        qs_all = load(C / ds / "questions.json")
        pos = {str(q["quid"]): i for i, q in enumerate(qs_all)}
        qemb = np.load(C / ds / "q_emb.npy", mmap_mode="r")
        qv = np.stack([np.asarray(qemb[pos[k]]) for k in keys])
    else:
        qv = _encode(enc, texts)
    res = AnchorResolver(np.load(C / ds / "facts.npz"), ents, voc["relations"], emap.E,
                         np.load(C / ds / "fact_emb.npy", mmap_mode="r"), tau=0.5)
    refs = [(P[k]["parsed"] or {}).get("reference", "") for k in keys]
    xv = _encode(enc, [r or "-" for r in refs])
    from tear.labeling.anchor import anchor_phrase
    rph = [anchor_phrase(t) for t in texts]                    # the rules' anchor phrase (for the hybrid H2)
    rxv = _encode(enc, [p[1] if p else "-" for p in rph])
    for i, k in enumerate(keys):
        d = P[k]["parsed"]
        if d is None:
            out[k] = {"slot": {"answer_slot": None, "topic_entity": "", "topic_source": "llm_invalid"}, "anchor": None}
            continue
        topic, how = emap(d["topic"])
        slot = "timestamp" if d["answer"] == "time" else d["answer"]
        rec = {"answer_slot": slot, "topic_entity": topic or "", "topic_source": f"llm_{how}"}
        anc = None
        if d["constraint"] != "none" and d["reference"]:
            anc = res.resolve(ANCHOR_TYPE[d["constraint"]], d["reference"], slot, topic or "", qv[i], xv[i])
        # H2: LLM slot and topic; the rules' anchor phrase where the rules find one (resolved with the LLM slot and topic),
        # the LLM's reference otherwise
        anc2 = res.resolve(rph[i][0], rph[i][1], slot, topic or "", qv[i], rxv[i]) if rph[i] else anc
        out[k] = {"slot": rec, "anchor": anc, "anchor_h2": anc2}
    save(out, C / ds / f"llmparse_{name}__{model}__{PV}_fields.json")
    print(f"{name}: {len(out)} records; anchors {sum(v['anchor'] is not None for v in out.values())}, resolved "
          f"{sum(bool(v['anchor']) and v['anchor']['status'] == 'resolved' for v in out.values())}")


def rule_fields_dev(name):
    """Rule parse of a dev set (orig: the saved devx labels; para: rules + NER fallback + AnchorResolver run here)."""
    import numpy as np
    from tear.labeling import ner, rules
    from tear.labeling.anchor import AnchorResolver, anchor_phrase
    ds, items = question_set(name)
    part, wording = name.rsplit("_", 1)
    if wording == "orig":
        s = load(C / ds / "slots_rule_v2_devx.json"); a = load(C / ds / "anchors_devx.json")
        return {k: {"slot": s[k], "anchor": a.get(k)} for k, _ in items}
    path = C / ds / f"llmparser_{name}_rulefields.json"
    if path.exists():
        return load(path)
    voc = load(C / ds / "vocab.json"); ents = voc["entities"]
    keys = [k for k, _ in items]; texts = [t for _, t in items]
    spans = ner.run_ner(texts, "cpu", ner.LABEL_IDS["all"])
    nt = ner.topic_entities([{"quid": k} for k in keys], "quid", texts, spans, ner.Matcher(ents))
    labs = rules.label_multitq([{"quid": k, "rewrite": t} for k, t in items], ents, nt, "v2")
    enc = _encoder()
    res = AnchorResolver(np.load(C / ds / "facts.npz"), ents, voc["relations"], _entity_emb(ds, ents, enc),
                         np.load(C / ds / "fact_emb.npy", mmap_mode="r"), tau=0.5)
    qv = _encode(enc, texts)
    out = {}
    for i, (k, t) in enumerate(items):
        ph = anchor_phrase(t)
        anc = None
        if ph:
            anc = res.resolve(ph[0], ph[1], labs[k]["answer_slot"], labs[k]["topic_entity"], qv[i], _encode(enc, [ph[1]])[0])
        out[k] = {"slot": labs[k], "anchor": anc}
    save(out, path)
    return out


def _sig(a, b, seed=0):
    """Paired difference b - a: mean, bootstrap 95% CI (10,000, seed), McNemar p (continuity corrected), b01, b10."""
    import numpy as np
    a = np.asarray(a, bool); b = np.asarray(b, bool); rng = np.random.default_rng(seed)
    b01 = int((~a & b).sum()); b10 = int((a & ~b).sum())
    p = math.erfc(math.sqrt(((abs(b01 - b10) - 1) ** 2 / max(1, b01 + b10)) / 2)) if b01 + b10 else 1.0
    d = b.astype(float) - a.astype(float)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    return {"diff": d.mean(), "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5), "mcnemar_p": p,
            "gained": b01, "lost": b10}


def _key3(f):
    """(slot, topic, anchor type, resolved anchor entity) of a fields record; anchor None when there is none."""
    a = f.get("anchor") or {}
    anc = (a.get("type"), a.get("anchor") if a.get("status") == "resolved" else None) if a else (None, None)
    return (f["slot"].get("answer_slot"), f["slot"].get("topic_entity") or None) + anc


def dev_report(args):
    import pandas as pd
    model = args.model
    rows = []
    for part in ([args.set] if args.set else ("dev_design", "dev_check")):
        ref = rule_fields_dev(f"{part}_orig")                       # rule parse of the original wording
        for wording in ("orig", "para"):
            name = f"{part}_{wording}"
            ds, items = question_set(name)
            P = load(C / ds / f"llmparse_{name}__{model}__{PV}.json")
            L = load(C / ds / f"llmparse_{name}__{model}__{PV}_fields.json")
            R = rule_fields_dev(name)
            keys = [k for k, _ in items]
            n = len(keys)
            rec = {"set": name, "model": model, "n": n,
                   "valid_json": sum(P[k]["parsed"] is not None for k in keys) / n,
                   "llm_slot_eq_rule_orig": sum(L[k]["slot"]["answer_slot"] == ref[k]["slot"]["answer_slot"] for k in keys) / n,
                   "llm_topic_eq_rule_orig": sum((L[k]["slot"]["topic_entity"] or None) == (ref[k]["slot"]["topic_entity"] or None) for k in keys) / n,
                   "llm_all4_eq_rule_orig": sum(_key3(L[k]) == _key3(ref[k]) for k in keys) / n,
                   "rule_all4_eq_rule_orig": sum(_key3(R[k]) == _key3(ref[k]) for k in keys) / n,
                   "rule_slot_eq_rule_orig": sum(R[k]["slot"]["answer_slot"] == ref[k]["slot"]["answer_slot"] for k in keys) / n,
                   "rule_topic_eq_rule_orig": sum((R[k]["slot"]["topic_entity"] or None) == (ref[k]["slot"]["topic_entity"] or None) for k in keys) / n,
                   "h1_all4_eq_rule_orig": sum(_key3(hybrid_fields(R, L, "h1")[k]) == _key3(ref[k]) for k in keys) / n,
                   "h2_all4_eq_rule_orig": sum(_key3(hybrid_fields(R, L, "h2")[k]) == _key3(ref[k]) for k in keys) / n,
                   "llm_anchor_resolved": sum(bool(L[k]["anchor"]) and L[k]["anchor"]["status"] == "resolved" for k in keys) / n,
                   "rule_anchor_resolved": sum(bool(R[k]["anchor"]) and R[k]["anchor"]["status"] == "resolved" for k in keys) / n}
            rows.append(rec)
            if args.verbose:
                for k in keys:
                    if _key3(L[k]) != _key3(ref[k]):
                        print(f"[{name}] {dict(items)[k]}\n   llm {_key3(L[k])}  raw={P[k]['raw'].strip()[:160]}\n   ref {_key3(ref[k])}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"dev_report__{model}__{PV}{'_' + args.set if args.set else ''}.csv", index=False)
    print(df.round(3).T.to_string())


# --------------------------------------------------------------------------------------------------- MultiTQ pipeline
def subset_pool(ds, keys, split="test"):
    """CandidatePool restricted to keys (rows in that order) and the matching question embeddings."""
    import numpy as np
    from tear.data.candidates import CandidatePool
    qf, sfx, qe = {"test": ("questions.json", "", "q_emb.npy"), "devx": ("questions_devx.json", "_devx", "q_emb_devx.npy")}[split]
    pool = CandidatePool(ds, 1000, questions_file=qf, suffix=sfx)
    pos = {pool.key(q): i for i, q in enumerate(pool.qs)}
    idx = np.array([pos[k] for k in keys])
    pool.qs = [pool.qs[i] for i in idx]; pool.ids = pool.ids[idx]; pool.sims = pool.sims[idx]
    qemb = np.asarray(np.load(C / ds / qe, mmap_mode="r")[idx])
    return pool, qemb


def tear_gc_dr(pool, qemb, slots, anchors, ds):
    """Top-30 lists of tear_window_date, tear_window_date_dr and kgx0_tear_window_date_dr (= scripts/56, ties=False)."""
    import numpy as np
    from tear.data.multitq import stage_query
    from tear.rerank.core import rerank
    from tear.rerank.dirrel import dirrel_masks, dirrel_scores
    from tear.rerank.features import build_features
    from tear.rerank.kgx import KGIndexX, kgx_list
    F = build_features(pool, slots, None, "any", "exact", "v2", anchors, True, True)
    base = np.take_along_axis(pool.ids, rerank("tear_window_date", pool.sims, F)[:, :30], axis=1).astype(np.int32)
    dirm, relm = dirrel_masks(pool, slots)
    sc = dirrel_scores(pool.sims, F, dirm, relm)
    dr = np.take_along_axis(pool.ids, np.argsort(-sc, axis=1, kind="stable")[:, :30], axis=1).astype(np.int32)
    voc = load(C / ds / "vocab.json"); ents = voc["entities"]; rels = voc["relations"]
    e2i = {e: i for i, e in enumerate(ents)}; r2i = {r: i for i, r in enumerate(rels)}
    Fk = np.load(C / ds / "facts.npz"); idx = KGIndexX(Fk["s_id"], Fk["r_id"], Fk["o_id"], Fk["t_days"], len(ents), len(rels))
    femb = np.load(C / ds / "fact_emb.npy", mmap_mode="r")
    gc = np.stack([kgx_list(dr[i], i, stage_query(q), slots.get(pool.key(q)), anchors.get(pool.key(q)), idx, femb, qemb,
                            e2i, r2i, Fk, ties=False) for i, q in enumerate(pool.qs)]).astype(np.int32)
    return {"tear_window_date": base, "tear_window_date_dr": dr, "kgx0_tear_window_date_dr": gc}


def _hits(lst, keys, pool, slots, ds):
    import numpy as np
    from tear.evaluation.hits import llmfree_rows
    voc = load(C / ds / "vocab.json"); Fk = np.load(C / ds / "facts.npz")
    qby = {pool.key(q): q for q in pool.qs}
    return np.array([r[4] for r in llmfree_rows(lst[:, 0], keys, qby, slots, Fk, voc["entities"], voc["timestamps"], "x")], bool)


def fields_to_dicts(F):
    slots = {k: v["slot"] for k, v in F.items()}
    anchors = {k: v["anchor"] for k, v in F.items() if v["anchor"] is not None}
    return slots, anchors


def dev_e2e(args):
    """Dev end-to-end check on the dev originals (devx pool): TEAR+GC+DR LLM-free Hit@1, rule vs LLM fields."""
    import pandas as pd
    rows = []
    for part in ([args.set] if args.set else ("dev_design", "dev_check")):
        name = f"{part}_orig"
        ds, items = question_set(name)
        keys = [k for k, _ in items]
        pool, qemb = subset_pool(ds, keys, "devx")
        R = rule_fields_dev(name)
        L = load(C / ds / f"llmparse_{name}__{args.model}__{PV}_fields.json")
        H = {}
        for lab, Fd in (("rule", R), ("llm", L), ("h1", hybrid_fields(R, L, "h1")), ("h2", hybrid_fields(R, L, "h2"))):
            sl, an = fields_to_dicts(Fd)
            lists = tear_gc_dr(pool, qemb, sl, an, ds)
            H[lab] = _hits(lists["kgx0_tear_window_date_dr"], keys, pool, sl, ds)
        for lab in ("llm", "h1", "h2"):
            rows.append({"set": name, "n": len(keys), "parser": lab, "rule": H["rule"].mean(), "variant": H[lab].mean(),
                         **_sig(H["rule"], H[lab])})
    df = pd.DataFrame(rows); df.to_csv(OUT / f"dev_e2e__{args.model}__{PV}{'_' + args.set if args.set else ''}.csv", index=False)
    print(df.round(4).to_string(index=False))


# --------------------------------------------------------------------------------------------------- TimelineKGQA sets
TL_SLOT_TYPES = ("subject", "object", "timestamp_start", "timestamp_end")
TL_N = 500   # test sample per graph (time budget; results/prereg_review9_llm_parser.md)
TL_EXAMPLE_ROWS = [  # validation questions (split == validation); lines written from the question and its answer_type
    ("Royal Victoria Teaching Hospital is Affiliation To by who from 2007-09-16 to 2008-11-24?", "? | Affiliation To | Royal Victoria Teaching Hospital | entity"),
    ("Which organisation is Affiliation To by Conference Consular Chambers of member countries of CEMAC from beginning of time to end of time?", "Conference Consular Chambers of member countries of CEMAC | Affiliation To | ? | entity"),
    ("At what time did Ertharin Cousin finish Affiliation To World Food Program?", "Ertharin Cousin | Affiliation To | World Food Program | end"),
    ("Who starts Affiliation To United Social Democratic Party, at the same time Telewizja Polska start Affiliation To State Media (Poland)?", "? | Affiliation To | United Social Democratic Party | entity"),
    ("Vitalie Pirlog Affiliation To which organisation, during Yuthasak Sasiprapha Affiliation To Pheu Thai Party, during Gyrodyne Company of America Affiliation To Defense / Security Business (Multi-National Corporations)?", "Vitalie Pirlog | Affiliation To | ? | entity"),
    ("While Sheik Ahmed Abdullah Al Ahmed Al Sabah Affiliation To Ministry of Communications, which organisation is Affiliation Toed Khairat El-Shater?", "Khairat El-Shater | Affiliation To | ? | entity"),
    ("When did Martin Gritton member of sports team Plymouth Argyle F.C. start?", "Martin Gritton | member of sports team | Plymouth Argyle F.C. | start"),
    ("Which organisation is member of sports teamed by Giuseppe Cardone after Andrzej Miłosz award received Righteous Among the Nations?", "Giuseppe Cardone | member of sports team | ? | entity"),
    ("Who award received Tony Award for Best Original Score from 2008-01-01 to 2008-01-01?", "? | award received | Tony Award for Best Original Score | entity"),
    ("Benny Fenton member of sports team which organisation, after Lord George Cavendish position held Member of the 13th Parliament of the United Kingdom, after Electoral Palatinate capital Heidelberg?", "Benny Fenton | member of sports team | ? | entity"),
]


def tl_sets(args):
    """Validation sets for the TimelineKGQA prompt check (100 per graph) and the test samples (1,000 per graph), seed 0;
    slot-type questions only (answer_type subject / object / timestamp_start / timestamp_end)."""
    import pandas as pd
    from tear.data.timelinekgqa import DEFAULT_DATADIR, FILES
    ex = {q for q, _ in TL_EXAMPLE_ROWS}
    text = "".join(f"Question: {q}\n{e}\n" for q, e in TL_EXAMPLE_ROWS)
    save({"text": text, "n": len(TL_EXAMPLE_ROWS)}, OUT / "tl_examples.json")
    for ds in ("icews", "cron"):
        q = pd.read_csv(DEFAULT_DATADIR / FILES[ds][1], dtype=str, keep_default_na=False)
        v = q[(q.split == "validation") & q.answer_type.isin(TL_SLOT_TYPES) & ~q.question.isin(ex)]
        rows = v.sort_values("id").to_dict("records")
        pick = random.Random(0).sample(rows, 100)
        save([{"key": str(r["id"]), "question": r["question"], "answer_type": r["answer_type"], "level": r["question_level"]}
              for r in pick], OUT / f"tlval_{ds}.json")
        tq = load(C / ds / "questions.json")
        keys = sorted(str(x["qid"]) for x in tq if x["answer_type"] in TL_SLOT_TYPES)
        sk = sorted(random.Random(0).sample(keys, TL_N), key=int)
        p = OUT / f"tl_sample_{ds}.json"
        if p.exists():
            assert load(p)["keys"] == sk
        else:
            save({"seed": 0, "population": "test questions with a slot answer type", "n_population": len(keys), "keys": sk}, p)
        print(ds, "val", len(pick), "test sample", len(sk), "of", len(keys))


def tl_dev_report(args):
    import pandas as pd
    rows = []
    for ds in ("icews", "cron"):
        name = f"tlval_{ds}"
        vs = load(OUT / f"{name}.json")
        P = load(C / ds / f"llmparse_{name}__{args.model}__{PV}.json")
        gold = {r["key"]: r["answer_type"] for r in vs}
        lab = {"subject": "subject", "object": "object", "start": "timestamp_start", "end": "timestamp_end"}
        ok = [P[k]["parsed"] is not None and lab[P[k]["parsed"]["answer"]] == gold[k] for k in gold]
        rows.append({"set": name, "n": len(gold), "valid_json": sum(P[k]["parsed"] is not None for k in gold) / len(gold),
                     "llm_slot_acc": sum(ok) / len(ok)})
        if args.verbose:
            for r in vs:
                k = r["key"]
                if P[k]["parsed"] is None or lab[P[k]["parsed"]["answer"]] != gold[k]:
                    print(f"[{ds}] {r['question']}\n   gold {gold[k]}  raw={P[k]['raw'].strip()[:120]}")
    df = pd.DataFrame(rows); df.to_csv(OUT / f"tl_dev_report__{args.model}__{PV}.csv", index=False)
    print(df.round(3).to_string(index=False))


# --------------------------------------------------------------------------------------------------- test evaluations
def _rule_fields_test(ds, keys):
    s = load(C / ds / "slots_rule_v2.json"); a = load(C / ds / "anchors.json")
    return {k: {"slot": s[k], "anchor": a.get(k)} for k in keys}


def hybrid_fields(R, L, kind="h1"):
    """Hybrids compared on dev (results/llm_parser/dev_log.md). h1: the rule parse where the rules resolve an anchor, the
    LLM parse otherwise. h2: the LLM slot and topic, with the rules' anchor phrase where the rules find one."""
    if kind == "h2":
        return {k: {"slot": L[k]["slot"], "anchor": L[k].get("anchor_h2")} for k in R}
    return {k: (R[k] if (R[k]["anchor"] or {}).get("status") == "resolved" else L[k]) for k in R}


def eval_mtq(args):
    """Registered test: the 439 valid paraphrases and their original wordings."""
    import numpy as np
    import pandas as pd
    model = args.model
    judge = {}
    import csv
    for r in csv.DictReader(open(ROOT / "results" / "paraphrase_judge.csv", encoding="utf-8")):
        judge[r["quid"]] = r["same_meaning"].strip().lower()
    H, top = {}, {}
    for wording, name in (("orig", "test_orig439"), ("para", "test_para439")):
        ds, items = question_set(name)
        keys = [k for k, _ in items]
        pool, qemb = subset_pool(ds, keys, "test")
        R = _rule_fields_test(ds, keys)
        L = load(C / ds / f"llmparse_{name}__{model}__{PV}_fields.json")
        Y1, Y2 = hybrid_fields(R, L, "h1"), hybrid_fields(R, L, "h2")
        saved = np.load(C / ds / "rerank" / f"kgx0_tear_window_date_dr_{TAG}_top30_ids.npy", mmap_mode="r")
        order = [str(x) for x in load(C / ds / "rerank" / "question_order.json")["question_ids"]]
        opos = {k: i for i, k in enumerate(order)}
        for lab, Fd in (("rule", R), ("llm", L), ("h1", Y1), ("h2", Y2)):
            sl, an = fields_to_dicts(Fd)
            lists = tear_gc_dr(pool, qemb, sl, an, ds)
            lst = lists["kgx0_tear_window_date_dr"]
            if lab == "rule":
                ref = np.stack([saved[opos[k]] for k in keys])
                nd = int((ref[:, 0] != lst[:, 0]).sum())
                if nd:
                    raise SystemExit(f"{wording}: rule fields do not reproduce the saved TEAR+GC+DR top-1 ({nd} rows)")
                print(f"{wording}: rule fields reproduce the saved TEAR+GC+DR top-1 ({len(keys)} questions)", flush=True)
            H[(wording, lab)] = _hits(lst, keys, pool, sl, ds)
            H[(wording, lab, "tear_window_date")] = _hits(lists["tear_window_date"], keys, pool, sl, ds)
            top[(wording, lab)] = lst[:, 0]
        H[("keys", wording)] = keys
    keys = H[("keys", "orig")]
    assert keys == H[("keys", "para")]
    same = np.array([judge.get(k) == "yes" for k in keys])
    rows, sig = [], []
    for sub, m in (("valid 439", np.ones(len(keys), bool)), ("judged same 322", same)):
        for lab in ("rule", "llm", "h1", "h2"):
            rows.append({"subset": sub, "n": int(m.sum()), "parser": lab, "orig": H[("orig", lab)][m].mean(),
                         "para": H[("para", lab)][m].mean(), "drop": H[("para", lab)][m].mean() - H[("orig", lab)][m].mean(),
                         "orig_tear_window_date": H[("orig", lab, "tear_window_date")][m].mean(),
                         "para_tear_window_date": H[("para", lab, "tear_window_date")][m].mean()})
        for w in ("para", "orig"):
            for lab in ("llm", "h1", "h2"):
                sig.append({"subset": sub, "comparison": f"{w}: {lab} - rule", **_sig(H[(w, "rule")][m], H[(w, lab)][m])})
        # difference in drops: (para - orig | LLM) - (para - orig | rule), paired over questions
        rng = np.random.default_rng(0)
        for lab in ("llm", "h1", "h2"):
            d = ((H[("para", lab)][m].astype(float) - H[("orig", lab)][m]) - (H[("para", "rule")][m].astype(float) - H[("orig", "rule")][m]))
            bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
            sig.append({"subset": sub, "comparison": f"drop: {lab} - rule", "diff": d.mean(), "ci_lo": np.percentile(bs, 2.5),
                        "ci_hi": np.percentile(bs, 97.5)})
    lost = H[("orig", "rule")] & ~H[("para", "rule")]
    rec = {"n_lost_by_rules": int(lost.sum()),
           "lost_recovered_llm": int((lost & H[("para", "llm")]).sum()),
           "lost_recovered_h1": int((lost & H[("para", "h1")]).sum()),
           "lost_recovered_h2": int((lost & H[("para", "h2")]).sum()),
           "orig_rule_right_llm_wrong": int((H[("orig", "rule")] & ~H[("orig", "llm")]).sum()),
           "orig_rule_wrong_llm_right": int((~H[("orig", "rule")] & H[("orig", "llm")]).sum()),
           "para_rule_right_llm_wrong": int((H[("para", "rule")] & ~H[("para", "llm")]).sum()),
           "para_rule_wrong_llm_right": int((~H[("para", "rule")] & H[("para", "llm")]).sum())}
    pd.DataFrame(rows).to_csv(OUT / f"test_mtq_summary__{model}__{PV}.csv", index=False)
    pd.DataFrame(sig).to_csv(OUT / f"test_mtq_significance__{model}__{PV}.csv", index=False)
    pd.DataFrame([rec]).to_csv(OUT / f"test_mtq_lost__{model}__{PV}.csv", index=False)
    per = pd.DataFrame({"quid": keys, "judged_same": same,
                        **{f"{w}_{lab}": H[(w, lab)] for w in ("orig", "para") for lab in ("rule", "llm", "h1", "h2")}})
    per.to_csv(OUT / f"test_mtq_rows__{model}__{PV}.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(pd.DataFrame(sig).round(4).to_string(index=False))
    print(rec)


def eval_tl(args):
    """Registered test: TimelineKGQA samples (1,000 slot questions per graph): slot accuracy and coverage@15."""
    import numpy as np
    import pandas as pd
    from tear.data.candidates import CandidatePool
    from tear.evaluation.coverage import answer_hit_features
    from tear.rerank.core import rerank
    from tear.rerank.features import build_features
    rows, sig = [], []
    for ds in ("icews", "cron"):
        name = f"tl_{ds}"
        keys = load(OUT / f"tl_sample_{ds}.json")["keys"]
        L = load(C / ds / f"llmparse_{name}__{args.model}__{PV}_fields.json")
        rule = load(C / ds / "slots_rule_v2.json"); orc = load(C / ds / "slots_oracle.json")
        pool = CandidatePool(ds, 1000)
        pos = {pool.key(q): i for i, q in enumerate(pool.qs)}
        idx = np.array([pos[k] for k in keys])
        pool.qs = [pool.qs[i] for i in idx]; pool.ids = pool.ids[idx]; pool.sims = pool.sims[idx]
        gold = {pool.key(q): q["answer_type"] for q in pool.qs}
        labsets = {"rule": {k: rule[k] for k in keys}, "llm": {k: L[k]["slot"] for k in keys}, "oracle": {k: orc[k] for k in keys}}

        def slot_ok(lab, k):
            g = gold[k]; s = lab.get("answer_slot")
            if g in ("subject", "object"):
                return s == g
            return s == "timestamp"

        def read_ok(lab, k):
            g = gold[k]; s = lab.get("answer_slot")
            if g in ("subject", "object"):
                return s == g
            return s == "timestamp" and bool(lab.get("time_end")) == (g == "timestamp_end")

        cov = {}
        for lab, S in labsets.items():
            F = build_features(pool, S, None, "full", "exact")
            F.update(answer_hit_features(pool))
            if lab == "rule":
                perm0 = rerank("none", pool.sims, F)
                cov["none"] = np.take_along_axis(F["hit"], perm0[:, :15], axis=1).any(1)
                defined = F["cov_defined"].copy()
            perm = rerank("tear", pool.sims, F)
            cov[f"tear_{lab}"] = np.take_along_axis(F["hit"], perm[:, :15], axis=1).any(1)
            rows.append({"graph": ds, "labels": lab, "n": len(keys),
                         "slot_acc": float(np.mean([slot_ok(S[k], k) for k in keys])),
                         "slot_and_end_acc": float(np.mean([read_ok(S[k], k) for k in keys])),
                         "topic_eq_oracle": float(np.mean([(S[k].get("topic_entity") or None) == (orc[k].get("topic_entity") or None) for k in keys])),
                         "coverage15_tear": float(cov[f"tear_{lab}"][defined].mean())})
        rows.append({"graph": ds, "labels": "none (no reranking)", "n": len(keys), "coverage15_tear": float(cov["none"][defined].mean())})
        for a, b in (("tear_rule", "tear_llm"), ("none", "tear_llm"), ("none", "tear_rule"), ("tear_oracle", "tear_llm")):
            sig.append({"graph": ds, "comparison": f"{b} - {a}", "n": int(defined.sum()), **_sig(cov[a][defined], cov[b][defined])})
    pd.DataFrame(rows).to_csv(OUT / f"test_tl_summary__{args.model}__{PV}.csv", index=False)
    pd.DataFrame(sig).to_csv(OUT / f"test_tl_significance__{args.model}__{PV}.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(pd.DataFrame(sig).round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step")
    ap.add_argument("--set", default=None)
    ap.add_argument("--model", default="q7")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "tl_examples.json").exists():
        TL_EXAMPLES.update(load(OUT / "tl_examples.json"))
    if args.step == "sets":
        make_sets()
    elif args.step == "gen_dev_para":
        gen_dev_para()
    elif args.step == "parse":
        run_parse(args.set, args.model, args.batch, args.limit)
    else:
        globals()[args.step](args)


if __name__ == "__main__":
    main()
