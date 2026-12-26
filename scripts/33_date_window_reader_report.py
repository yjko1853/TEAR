"""Stated-period extension, reader side (pre-registered post-hoc extension: results/prereg_date_window.md).

Reader Hit@1 on the MultiTQ 6,000-question sample for Hard window + date and TEAR+window + date next to the settings
already read (none, distance penalty, hard window, ATC, TR, TEAR, TEAR+window, the fine-tuned retriever's released lists).
Only the questions whose top-15 list changed were read for the extension (logs/run_date_window_reader.sh); every other
question's prediction is the copied prediction of the unextended setting, so the extension and its counterpart differ
only on the questions the rule touches. Scoring and statistics are those of scripts/27_hardwindow_reader_report.py and
scripts/28_tr_promote_report.py (exact Hit@1 of the first answer; reader+date cuts time answers chosen by the gold
answer type to the granularity the question asks; direct = LLM-free top-1 fact; McNemar with continuity correction and
paired bootstrap with 10,000 draws, generator seeded 0 per comparison; test_weighted = the sample's per-type values
weighted by the type shares of the 54,584 test questions). While the run is incomplete, every number is on the
questions that all compared settings have answered (n is reported).

  .venv/bin/python -I scripts/33_date_window_reader_report.py
      -> results/date_window/date_window_reader_{summary,significance}.csv, date_window_reader.md
"""
import collections
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.evaluation.hits import score_reader_record  # noqa: E402
from tear.reader.parse import parse_list  # noqa: E402
from tear.temporal import explicit_period  # noqa: E402
from tear.text import normalize  # noqa: E402

TAG, MODEL = 'rule_v2_ground_exact_anydate', 'Qwen2.5-7B-Instruct-4bit'
OUT = ROOT / 'results' / 'date_window'
SOURCES = {'none': 'results/qwen_ground', 'timer4': 'results/qwen_ground', 'hardwindow': 'results/qwen_ground',
           'atc': 'results/qwen_ground', 'tr': 'results/qwen_ground', 'tear': 'results/qwen_ground',
           'tear_window': 'results/qwen_ground', 'hardwindow_date': 'results/qwen_ground_date',
           'tear_window_date': 'results/qwen_ground_date'}
SETTINGS = list(SOURCES) + ['timer4_public']
PAIRS = [('hardwindow', 'hardwindow_date'), ('tear_window', 'tear_window_date'), ('none', 'hardwindow_date'),
         ('none', 'tear_window_date'), ('timer4', 'tear_window_date'), ('hardwindow_date', 'tear_window_date'),
         ('timer4_public', 'tear_window_date'), ('timer4_public', 'hardwindow_date'), ('none', 'hardwindow'),
         ('hardwindow', 'tear_window')]
METRICS = ('reader', 'reader_date', 'direct', 'any_match')
MULTI = ('equal_multi', 'after_first', 'before_last')


def gran(q):
    ql = q.lower()
    return 4 if re.search(r'\byear\b', ql) else (7 if re.search(r'\bmonth\b', ql) else 10)


def cut_date(p, q):
    m = re.search(r'(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?', p)
    if not m:
        return p
    s = m.group(1) + ('-' + m.group(2) if m.group(2) else '') + ('-' + m.group(3) if m.group(3) else '')
    g = gran(q)
    return s[:g] if len(s) >= g else p


def ok(pred, q):
    return any(normalize(pred) == normalize(a) for a in q['answers'])


def sig(a, b):
    """b - a (a = baseline): mean difference, 95% bootstrap interval, McNemar p (continuity corrected), gains, losses."""
    a = np.asarray(a, bool); b = np.asarray(b, bool); rng = np.random.default_rng(0)
    b01 = int((~a & b).sum()); b10 = int((a & ~b).sum())
    p = math.erfc(math.sqrt(((abs(b01 - b10) - 1) ** 2 / max(1, b01 + b10)) / 2)) if b01 + b10 else 1.0
    d = b.astype(float) - a.astype(float); bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, b01, b10


def load():
    D = ROOT / 'cache' / 'multitq_orig'
    Q = {str(q['quid']): q for q in json.load(open(D / 'questions.json'))}
    S = json.load(open(D / 'slots_rule_v2.json'))
    order = [str(x) for x in json.load(open(D / 'rerank' / 'question_order.json'))['question_ids']]
    sample = [str(x) for x in json.load(open(D / 'sample_6000.json'))['quids']]
    random.Random(2026).shuffle(sample)
    preds = {}
    for s in SETTINGS:
        p = (ROOT / SOURCES[s] / f'{s}_{TAG}__{MODEL}__k15__p-v3.jsonl') if s != 'timer4_public' else \
            ROOT / 'results/qwen_ground' / f'timer4_public__{MODEL}__k15__p-v3.jsonl'
        preds[s] = {json.loads(l)['quid']: json.loads(l) for l in open(p)} if p.exists() else {}
    return D, Q, S, order, sample, preds


def main():
    D, Q, S, order, sample, preds = load()
    pos = {k: i for i, k in enumerate(order)}
    F = np.load(D / 'facts.npz'); V = json.load(open(D / 'vocab.json')); E, T = V['entities'], V['timestamps']
    settings = [s for s in SETTINGS if preds[s]]
    need = [s for s in settings if s in ('hardwindow_date', 'tear_window_date', 'hardwindow', 'tear_window')]
    keys = [k for k in sample if all(k in preds[s] for s in need)]
    tops = {s: np.load(D / 'rerank' / f'{s}_{TAG}_top30_ids.npy', mmap_mode='r') for s in settings if s != 'timer4_public'}
    rows = []
    for s in settings:
        for k in keys:
            if k not in preds[s]:
                continue
            q = Q[k]; lst = parse_list(preds[s][k]['prediction']); first = lst[0] if lst else ''
            fd = cut_date(first, q['question']) if q['answer_type'] == 'time' else first
            if s != 'timer4_public':
                sl = S[k]['answer_slot']; fid = int(tops[s][pos[k], 0])
                a = (T[int(F['t_id'][fid])][:gran(q['question'])] if sl == 'timestamp'
                     else (E[int(F['o_id'][fid])] if sl == 'object' else E[int(F['s_id'][fid])]))
                direct = ok(a, q)
            else:
                direct = np.nan
            rows.append({'setting': s, 'quid': k, 'qtype': q['qtype'], 'answer_type': q['answer_type'],
                         'stated': explicit_period(q['question']) is not None,
                         'reader': ok(first, q), 'reader_date': ok(fd, q), 'direct': direct,
                         'any_match': bool(score_reader_record(preds[s][k])['hit_any_lenient'])})
    df = pd.DataFrame(rows)
    if 'hardwindow_date' in settings:   # the questions whose list the rule changed (either extension)
        ch = {k for k in keys if not (np.array_equal(tops['hardwindow'][pos[k], :15], tops['hardwindow_date'][pos[k], :15])
                                      and np.array_equal(tops['tear_window'][pos[k], :15], tops['tear_window_date'][pos[k], :15]))}
    else:
        ch = {k for k in keys if not np.array_equal(tops['tear_window'][pos[k], :15], tops['tear_window_date'][pos[k], :15])}
    df['changed'] = df.quid.isin(ch)
    share = collections.Counter(q['qtype'] for q in Q.values()); N = sum(share.values())
    summ, sigs = [], []
    qtypes = sorted(share)
    for col in METRICS:
        for s in settings:
            sub = df[df.setting == s]
            if col == 'direct' and s == 'timer4_public':
                continue
            g = sub.groupby('qtype')[col].mean()
            summ.append({'metric': col, 'setting': s, 'n': len(sub), 'of': len(sample), 'hit1': sub[col].mean(),
                         'test_weighted': sum(g[t] * share[t] for t in g.index) / N if len(g) == len(share) else np.nan,
                         'entity': sub[sub.answer_type == 'entity'][col].mean(), 'time': sub[sub.answer_type == 'time'][col].mean(),
                         'multiple': sub[sub.qtype.isin(MULTI)][col].mean(),
                         'stated_period': sub[sub.stated][col].mean(), 'changed_list': sub[sub.changed][col].mean(),
                         **{f'qt_{t}': g.get(t, np.nan) for t in qtypes}})
        for base, s in PAIRS:
            if base not in settings or s not in settings or (col == 'direct' and 'timer4_public' in (base, s)):
                continue
            groups = [('all', None)] + [(t, ('qtype', t)) for t in qtypes] + [('stated period', ('stated', True)),
                                                                              ('changed list', ('changed', True))]
            for name, spec in groups:
                a = df[df.setting == base]; b = df[df.setting == s]
                if spec is not None:
                    a = a[a[spec[0]] == spec[1]]; b = b[b[spec[0]] == spec[1]]
                a = a.set_index('quid')[col]; b = b.set_index('quid')[col]
                idx = a.index.intersection(b.index)
                if len(idx) == 0:
                    continue
                a, b = a.loc[idx], b.loc[idx]
                d, lo, hi, p, g_, l_ = sig(a.values, b.values)
                sigs.append({'metric': col, 'baseline': base, 'setting': s, 'group': name, 'n': len(idx),
                             'base_hit1': a.mean(), 'var_hit1': b.mean(), 'diff': d, 'ci_low': lo, 'ci_high': hi,
                             'mcnemar_p': p, 'gains': g_, 'losses': l_})
    SM, SG = pd.DataFrame(summ), pd.DataFrame(sigs)
    OUT.mkdir(parents=True, exist_ok=True)
    SM.to_csv(OUT / 'date_window_reader_summary.csv', index=False)
    SG.to_csv(OUT / 'date_window_reader_significance.csv', index=False)
    fmt = lambda t: t.to_markdown(index=False, floatfmt='.4f')
    sg = SG.copy(); sg['mcnemar_p'] = sg.mcnemar_p.map(lambda v: f'{v:.2e}')
    lines = ['# Stated-period extension: reader', '',
             'Generated by `scripts/33_date_window_reader_report.py` (pre-registration: `results/prereg_date_window.md`; '
             'post-hoc extension). Qwen2.5-7B-Instruct-4bit, prompt v3, 48 tokens, k = 15, exact Hit@1 of the first answer; '
             f'n = questions answered by every compared setting so far ({len(keys)} of {len(sample)}); '
             f'{int(df[df.setting == settings[0]].stated.sum())} of them state a period, '
             f'{len(ch)} have a changed top-15 list.', '',
             '## Summary', '', fmt(SM[SM.metric.isin(['reader_date', 'reader', 'any_match', 'direct'])]), '',
             '## Paired differences (setting minus baseline)', '', fmt(sg), '']
    (OUT / 'date_window_reader.md').write_text('\n'.join(lines))
    print('\n'.join(lines[:12]))
    print(SM[SM.metric == 'reader_date'][['setting', 'n', 'hit1', 'test_weighted', 'stated_period', 'changed_list']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
