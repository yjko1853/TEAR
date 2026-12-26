"""Stated-period extension ('in 2014', 'on 22 February 2010'), retrieval side (pre-registered post-hoc extension:
results/prereg_date_window.md): LLM-free Hit@1 and coverage@15 of Hard window + date and TEAR+window + date next to the
main-setting rerankers, for the MultiTQ pool (all-mpnet), the second retriever's pool (bge) and the generated ICEWS18
questions; paired statistics of each extension against its unextended counterpart; the attribution on `equal` entity
questions (the window with and without ATC, with and without the stated period); coverage of the extension on the
`equal` type next to the fine-tuned retriever's released list.

Scoring is that of scripts/06_llmfree_eval.py (exact Hit@1 of the answer read off the top-1 fact); coverage@15 is that
of scripts/05_rerank.py (a gold answer contained in a fact element of the top 15, TEAR's `match` rule), recomputed here
per question so that it can be cut by the questions the rule touches. Statistics are those of scripts/27/28 (McNemar with
continuity correction, paired bootstrap with 10,000 draws, generator seeded 0 per comparison).

  .venv/bin/python -I scripts/32_date_window_report.py   (after logs/run_date_window.sh)
      -> results/date_window/date_window_{llmfree,coverage,pairs,attribution}.csv, date_window_report.md
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tear.data.candidates import CandidatePool  # noqa: E402
from tear.evaluation.coverage import AnswerMasks  # noqa: E402
from tear.evaluation.hits import llmfree_rows  # noqa: E402
from tear.temporal import explicit_period  # noqa: E402

TAG = 'rule_v2_ground_exact_anydate'
OUT = ROOT / 'results' / 'date_window'
SETTINGS = ['none', 'hardwindow', 'hardwindow_date', 'atc', 'tear_window', 'tear_window_date']
PAIRS = [('hardwindow', 'hardwindow_date'), ('tear_window', 'tear_window_date'), ('none', 'hardwindow_date'),
         ('none', 'tear_window_date'), ('hardwindow_date', 'tear_window_date'), ('timer4', 'hardwindow_date'),
         ('timer4', 'tear_window_date')]
HIT_ONLY = ['timer4']          # distance penalty: only its LLM-free hits (for the paired difference of Table 3)
DATASETS = [('multitq_orig', 'MultiTQ (all-mpnet-base-v2)'), ('multitq_bge', 'MultiTQ (bge-base-en-v1.5)'),
            ('icews18', 'ICEWS18 generated')]


def sig(a, b):
    """b - a: mean difference, 95% bootstrap interval, McNemar p (continuity corrected), gains, losses."""
    a = np.asarray(a, bool); b = np.asarray(b, bool); rng = np.random.default_rng(0)
    b01 = int((~a & b).sum()); b10 = int((a & ~b).sum())
    p = math.erfc(math.sqrt(((abs(b01 - b10) - 1) ** 2 / max(1, b01 + b10)) / 2)) if b01 + b10 else 1.0
    d = b.astype(float) - a.astype(float); bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, b01, b10


def per_question(ds):
    """Per question: LLM-free exact hit and coverage@15 for each setting, plus qtype / answer type / stated period."""
    pool = CandidatePool(ds, 1000)
    D = ROOT / 'cache' / ds
    Q = {str(q['quid']): q for q in pool.qs}
    S = json.load(open(D / 'slots_rule_v2.json'))
    order = [str(x) for x in json.load(open(D / 'rerank' / 'question_order.json'))['question_ids']]
    F = np.load(D / 'facts.npz'); V = json.load(open(D / 'vocab.json'))
    sm = AnswerMasks(pool.ents, pool.rels, pool.tss); sizes = (pool.E, pool.R, len(pool.tss))
    base = pd.DataFrame({'quid': order, 'qtype': [Q[k]['qtype'] for k in order],
                         'answer_type': [Q[k]['answer_type'] for k in order],
                         'time_level': [Q[k]['time_level'] for k in order],
                         'stated': [explicit_period(Q[k]['question']) is not None for k in order]})
    qpos = {k: i for i, k in enumerate(order)}
    assert [pool.key(q) for q in pool.qs] == order
    res = {}
    for s in SETTINGS + HIT_ONLY:
        top = np.load(D / 'rerank' / f'{s}_{TAG}_top30_ids.npy')
        rows = llmfree_rows(top[:, 0], order, Q, S, F, V['entities'], V['timestamps'], s)
        hit = np.array([r[4] for r in rows], bool)
        cov = np.zeros(len(order), bool); defined = np.zeros(len(order), bool)
        if s in HIT_ONLY:
            res[s] = (hit, cov, defined)
            continue
        for i, k in enumerate(order):
            answers, ok = pool.answers(pool.qs[i])
            defined[i] = ok
            if ok:
                em, rm, tm = sm.union(answers, sizes)
                c = top[i, :15]
                cov[i] = bool((em[pool.s[c]] | em[pool.o[c]] | rm[pool.r[c]] | tm[pool.ts_start[c]] | tm[pool.ts_end[c]]).any())
        res[s] = (hit, cov, defined)
    return base, res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ll_rows, cov_rows, pair_rows, attr_rows = [], [], [], []
    for ds, label in DATASETS:
        base, res = per_question(ds)
        n = len(base)
        eq_ent = ((base.qtype == 'equal') & (base.answer_type == 'entity')).values
        groups = [('all', np.ones(n, bool))] + [(t, (base.qtype == t).values) for t in sorted(base.qtype.unique())] + \
                 [('entity', (base.answer_type == 'entity').values), ('time', (base.answer_type == 'time').values),
                  ('stated period', base.stated.values), ('no stated period', ~base.stated.values),
                  ('equal, entity answer', eq_ent)]
        for s in SETTINGS:
            hit, cov, defined = res[s]
            for g, m in groups:
                cov_rows.append({'dataset': ds, 'pool': label, 'setting': s, 'group': g, 'n': int(m.sum()),
                                 'llmfree_hit1': hit[m].mean(), 'coverage15': cov[m & defined].mean()})
        for b, v in PAIRS:
            for g, m in groups:
                d, lo, hi, p, gn, ls = sig(res[b][0][m], res[v][0][m])
                pair_rows.append({'dataset': ds, 'pool': label, 'metric': 'llmfree_hit1', 'baseline': b, 'setting': v,
                                  'group': g, 'n': int(m.sum()), 'base': res[b][0][m].mean(), 'var': res[v][0][m].mean(),
                                  'diff': d, 'ci_low': lo, 'ci_high': hi, 'mcnemar_p': p, 'gains': gn, 'losses': ls})
        # attribution on equal entity questions: what ATC (+ TR, no effect on these) adds to the window
        for g, m in [('equal, entity answer', eq_ent)] + [(f'equal, entity answer, {L}', eq_ent & (base.time_level == L).values)
                                                          for L in ('day', 'month', 'year')]:
            if not m.any():
                continue
            attr_rows.append({'dataset': ds, 'group': g, 'n': int(m.sum()),
                              **{f'{s}_hit1': res[s][0][m].mean() for s in SETTINGS},
                              **{f'{s}_cov15': res[s][1][m & res[s][2]].mean() for s in SETTINGS},
                              'atc_share_without_date': res['tear_window'][0][m].mean() - res['hardwindow'][0][m].mean(),
                              'atc_share_with_date': res['tear_window_date'][0][m].mean() - res['hardwindow_date'][0][m].mean()})
    CV, PR, AT = pd.DataFrame(cov_rows), pd.DataFrame(pair_rows), pd.DataFrame(attr_rows)
    CV.to_csv(OUT / 'date_window_coverage.csv', index=False)
    CV[['dataset', 'pool', 'setting', 'group', 'n', 'llmfree_hit1']].to_csv(OUT / 'date_window_llmfree.csv', index=False)
    PR.to_csv(OUT / 'date_window_pairs.csv', index=False)
    AT.to_csv(OUT / 'date_window_attribution.csv', index=False)
    ft = pd.read_csv(ROOT / 'results' / 'multitq_orig_timer4_public_top15.csv')
    ft = ft[(ft.group_type == 'qtype') | (ft.group_type == 'overall')][['group', 'n', 'coverage@15']]
    fmt = lambda df: df.to_markdown(index=False, floatfmt='.4f')
    lines = ['# Stated-period extension: retrieval side', '',
             'Generated by `scripts/32_date_window_report.py` (pre-registration: `results/prereg_date_window.md`; post-hoc '
             'extension, main-setting numbers unchanged). Tag `' + TAG + '`.', '']
    for ds, label in DATASETS:
        lines += [f'## {label}: LLM-free Hit@1 and coverage@15 by group', '',
                  fmt(CV[(CV.dataset == ds) & CV.group.isin(['all', 'equal', 'equal_multi', 'stated period',
                                                            'no stated period', 'equal, entity answer'])]
                      .drop(columns=['dataset', 'pool'])), '']
        pr = PR[(PR.dataset == ds) & PR.group.isin(['all', 'equal', 'equal_multi', 'stated period', 'no stated period'])].copy()
        pr['mcnemar_p'] = pr.mcnemar_p.map(lambda v: f'{v:.1e}')
        lines += [f'### paired differences ({label})', '', fmt(pr.drop(columns=['dataset', 'pool', 'metric'])), '']
    lines += ['## Attribution on `equal` questions with an entity answer', '', fmt(AT), '',
              '## Fine-tuned retriever (TimeR4 released top-15), coverage@15 by type', '', fmt(ft), '']
    (OUT / 'date_window_report.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
