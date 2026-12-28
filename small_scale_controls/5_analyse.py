#!/usr/bin/env python3
"""Small-scale controls: all numbers for the paper, from out/runs/*/run.json. Writes analysis/stats6.json and prints a summary.
Arms: ref = FL + KAN; pos = FL + SL + KAN (KMNetV2-FSL); new, perm = SL with a new output layer, with permuted columns; pos5 = pos over the
seeds of new; k16 = SL from the third dataset; inf = SL from a target-informed source; prox, scaf = FedProx, SCAFFOLD; mlp, mlps = MLP head without and
with SL; dense, denses = dense head without and with SL; cent = centralised, dense head; dn121, vgg = backbones; old_* = first batch, in which the splines started at random.
Differences are paired by seed: mean, lower and upper limit of the 95% t interval. at_minimum: runs that stopped after four rounds."""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy import stats
HERE = Path(__file__).resolve().parent; RUNS = HERE / 'out' / 'runs'; OUT = HERE / 'analysis'; OUT.mkdir(exist_ok=True)
EARLY = {'crc': 8, 'pcam': 6, 'k16': 8}
R = {}
for f in sorted(RUNS.glob('*/run.json')):
    d = json.loads(f.read_text()); c = d['config']; h = [x['test_acc'] for x in d['history']]
    d['acc'] = 100 * d['test_acc']; d['r1'] = 100 * h[1] if h[1] is not None else np.nan
    d['curve'] = [100 * v if v is not None else np.nan for v in h[:EARLY[c['ds']] + 1]]
    d['early'] = float(np.mean(d['curve'][1:])) if len(d['curve']) > EARLY[c['ds']] else np.nan
    cm = np.array(d['confusion'], float)
    d['recall'] = (100 * np.diag(cm) / cm.sum(1)).tolist()
    R[(d['id'].rsplit('__s', 1)[0], d['seed'])] = d


def arm(ds, head='kan0', sl='none', algo='fedavg', a='a0.5', own=False, src=None, bb=None):
    """runs of one arm by seed; own: the clients change with the seed"""
    q = {}
    for s in range(10):
        k = f"{ds}__{bb + '-' if bb else ''}{head}__sl-{sl}{'-from-' + src if src else ''}__{algo}__{a}-p{42 + s if own else 42}"
        if (k, s) in R:
            q[s] = R[(k, s)]
    return q


def ci(d):
    d = np.asarray([x for x in d], float); n = len(d)
    if n < 2:
        return [float(d.mean()) if n else None, None, None, n]
    h = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return [float(d.mean()), float(d.mean() - h), float(d.mean() + h), n]


def reach(d, L):
    for h in d['history'][1:]:
        if h['test_acc'] is not None and 100 * h['test_acc'] >= L:
            return h['round']
    return np.nan


M = {'rounds': lambda d: d['rounds'], 'acc': lambda d: d['acc'], 'r1': lambda d: d['r1'], 'early': lambda d: d['early'],
     'payload': lambda d: d['rounds'] * 4 * d['bytes_per_client_round'] / 1e6}   # four clients, MB


def desc(q):
    o = dict(n=len(q), seeds=sorted(q))
    for m, f in M.items():
        v = [f(d) for d in q.values()]
        o[m] = [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else None] if v else None
    if q:
        o['at_minimum'] = sum(d['rounds'] == 4 for d in q.values())       # runs that stopped after four rounds, the earliest that a patience of three allows
        o['mb'] = next(iter(q.values()))['bytes_per_client_round'] / 1e6
        o['params'] = next(iter(q.values()))['parameters']; o['head_params'] = next(iter(q.values()))['head_parameters']
    return o


def diff(a, b):
    s = sorted(set(a) & set(b)); o = dict(n=len(s), seeds=s)
    for m, f in M.items():
        o[m] = ci([f(a[i]) - f(b[i]) for i in s])
    o['fewer'] = int(sum(a[i]['rounds'] < b[i]['rounds'] for i in s)); o['more'] = int(sum(a[i]['rounds'] > b[i]['rounds'] for i in s))
    if s:
        w = [np.log(M['rounds'](a[i]) / M['rounds'](b[i])) for i in s]; q = ci(w); o['rounds_ratio'] = [float(np.exp(v)) if v is not None else None for v in q[:3]]
        den = sum(M['payload'](b[i]) for i in s)                         # zero for centralised training
        o['payload_saved'] = 1 - float(sum(M['payload'](a[i]) for i in s) / den) if den else None
        o['rounds_saved'] = 1 - float(sum(M['rounds'](a[i]) for i in s) / sum(M['rounds'](b[i]) for i in s))
        n = min(len(a[i]['curve']) for i in s) if s else 0
        o['per_round'] = [ci([a[i]['curve'][r] - b[i]['curve'][r] for i in s]) for r in range(1, n)]
    return o


res = dict(n_runs=len(R))
for ds in ('pcam', 'crc'):
    A = dict(ref=arm(ds), pos=arm(ds, sl='positional'), new=arm(ds, sl='newhead'), perm=arm(ds, sl='permuted'), inf=arm(ds, sl='informed'),
             k16=arm(ds, sl='positional', src='k16'), prox=arm(ds, algo='fedprox-mu0.01'), scaf=arm(ds, algo='scaffold'), one=arm(ds, algo='fedavg-oneadam'),
             mlp=arm(ds, 'mlp572'), mlps=arm(ds, 'mlp572', 'positional'), dense=arm(ds, 'dense1024'), denses=arm(ds, 'dense1024', 'positional'),
             cent=arm(ds, 'dense1024', algo='central3'), dn121=arm(ds, 'dense1024', bb='densenet121'), vgg=arm(ds, 'dense1024', bb='vgg19'),
             old_ref=arm(ds, 'kan'), old_pos=arm(ds, 'kan', 'positional'), old_new=arm(ds, 'kan', 'newhead'), old_perm=arm(ds, 'kan', 'permuted'))
    A['pos5'] = {s: A['pos'][s] for s in A['new'] if s in A['pos']}          # KMNetV2-FSL over the seeds of the arm with a new output layer
    D = {k: desc(q) for k, q in A.items()}
    P = dict(pos_ref=('pos', 'ref'), pos5_ref=('pos5', 'ref'), new_ref=('new', 'ref'), perm_ref=('perm', 'ref'), inf_ref=('inf', 'ref'), k16_ref=('k16', 'ref'), prox_ref=('prox', 'ref'),
             scaf_ref=('scaf', 'ref'), one_ref=('one', 'ref'), new_pos=('new', 'pos'), perm_pos=('perm', 'pos'), inf_pos=('inf', 'pos'), k16_pos=('k16', 'pos'),
             mlp_ref=('mlp', 'ref'), mlps_pos=('mlps', 'pos'), denses_dense=('denses', 'dense'), pos_denses=('pos', 'denses'), ref_dense=('ref', 'dense'),
             dense_cent=('dense', 'cent'), cent_dense=('cent', 'dense'), pos_dense=('pos', 'dense'), k16_new=('k16', 'new'), inf_k16=('inf', 'k16'), denses_cent=('denses', 'cent'), pos_cent=('pos', 'cent'), mlps_mlp=('mlps', 'mlp'), old=('ref', 'old_ref'), old_sl=('old_pos', 'old_ref'),
             dn121_dense=('dn121', 'dense'), vgg_dense=('vgg', 'dense'))
    Q = {k: diff(A[a], A[b]) for k, (a, b) in P.items()}
    acc = np.mean([d['acc'] for d in A['ref'].values()]) if A['ref'] else np.nan
    L = .95 * acc
    rc = {k: {s: reach(d, L) for s, d in A[k].items()} for k in ('ref', 'pos', 'dense', 'denses')}
    H = {}
    for a, own in (('a0.1', True), ('a0.5', False), ('a1.0', True), ('iid', True), ('hospital', False)):
        x, y = arm(ds, a=a, own=own), arm(ds, sl='positional', a=a, own=own)
        H[a] = dict(ref=desc(x), pos=desc(y), diff=diff(y, x))
    # effect of the warm start averaged over the heads and allocations that a seed has, seeds as units
    pairs = {}
    for x, y in [(A['ref'], A['pos']), (A['dense'], A['denses']), (A['mlp'], A['mlps'])] + [(arm(ds, a=a, own=True), arm(ds, sl='positional', a=a, own=True)) for a in ('a0.1', 'a1.0', 'iid')]:
        for s in set(x) & set(y):
            pairs.setdefault(s, []).append([M[m](y[s]) - M[m](x[s]) for m in M])
    full = {s: np.mean(v, 0) for s, v in pairs.items()}
    pooled = {m: ci([v[i] for v in full.values()]) for i, m in enumerate(M)} if full else {}
    pooled['pairs'] = sum(map(len, pairs.values()))
    res[ds] = dict(arms=D, diff=Q, level95=float(L), reach={k: [float(np.nanmean(list(v.values()))) if v and not np.all(np.isnan(list(v.values()))) else None, int(np.isnan(list(v.values())).sum())] for k, v in rc.items()},
                   reach_diff=ci([rc['pos'][s] - rc['ref'][s] for s in sorted(set(rc['pos']) & set(rc['ref'])) if not np.isnan(rc['pos'][s] + rc['ref'][s])]),
                   reach_diff_dense=ci([rc['denses'][s] - rc['dense'][s] for s in sorted(set(rc['denses']) & set(rc['dense'])) if not np.isnan(rc['denses'][s] + rc['dense'][s])]),
                   hetero=H, pooled=pooled)
    if ds == 'pcam':
        S = {}
        for k in ('cent', 'dense', 'denses', 'ref', 'pos'):
            q = A[k]
            S[k] = dict(sens=[float(np.mean([d['recall'][1] for d in q.values()])), float(np.std([d['recall'][1] for d in q.values()], ddof=1))] if len(q) > 1 else None,
                        spec=[float(np.mean([d['recall'][0] for d in q.values()])), float(np.std([d['recall'][0] for d in q.values()], ddof=1))] if len(q) > 1 else None, n=len(q))
        for k, a, b in (('pos_cent', 'pos', 'cent'), ('pos_ref', 'pos', 'ref'), ('denses_dense', 'denses', 'dense'), ('dense_cent', 'dense', 'cent')):
            s = sorted(set(A[a]) & set(A[b])); S[k] = dict(sens=ci([A[a][i]['recall'][1] - A[b][i]['recall'][1] for i in s]), spec=ci([A[a][i]['recall'][0] - A[b][i]['recall'][0] for i in s]))
        res['pcam']['sensitivity'] = S
res['k16'] = dict(arms=dict(ref=desc(arm('k16')), from_crc=desc(arm('k16', sl='positional', src='crc')), from_pcam=desc(arm('k16', sl='positional', src='pcam'))),
                  diff=dict(from_crc=diff(arm('k16', sl='positional', src='crc'), arm('k16')), from_pcam=diff(arm('k16', sl='positional', src='pcam'), arm('k16'))))
# parts of the head on CRC, seeds 0 to 2; the spline-only head is from the first batch (its coefficients started at random)
few = lambda q: {s: d for s, d in q.items() if s < 3}
H3 = {k: few(arm('crc', h)) for k, h in (('dense', 'dense1024'), ('proj', 'proj'), ('proj_ln', 'proj_ln'), ('mlp', 'mlp572'), ('spline', 'spline'), ('kan', 'kan0'))}
res['crc']['heads'] = {k: dict(desc(q), diff=diff(q, H3['kan'])) for k, q in H3.items() if q}
# first batch: batch normalisation (reference with random splines, CRC, seeds 0 to 2) and the choice of mu for FedProx (seed 0)
def raw(i, s): return R.get((i, s))
B = {b: [raw(f'crc__kan__sl-none__fedavg__a0.5-p42{x}', s) for s in range(3)] for b, x in (('0.9', ''), ('0.999', '__bn0.999'), ('fixed', '__bnfixed'))}
res['crc']['batchnorm'] = {b: [d['acc'] for d in v if d] for b, v in B.items()}
res['crc']['prox_mu'] = {m: [raw(f'crc__kan__sl-none__fedprox-mu{m}__a0.5-p42', 0)[q] for q in ('best_val_acc', 'rounds')] for m in ('0.01', '0.1', '1.0') if raw(f'crc__kan__sl-none__fedprox-mu{m}__a0.5-p42', 0)}
# largest and smallest number of steps per client and round, for the text on the set-up
st_ = [3 * int(np.ceil(c['train'] / 32)) for d in arm('crc').values() for c in d['clients']]
res['crc']['steps_per_client_round'] = [float(np.mean(st_)), min(st_), max(st_)] if st_ else None
# variation of the number of rounds of the reference with the dense head
for ds in ('pcam', 'crc'):
    v = [d['rounds'] for d in arm(ds, 'dense1024').values()]
    if len(v) > 1:
        res[ds]['cv_rounds_dense'] = float(np.std(v, ddof=1) / np.mean(v)); res[ds]['rounds_dense'] = v
# PCam: slides as units (the official partitions share no slide): test slides resampled 10,000 times, alone and together with the seeds
def pcam_test():
    """label and slide of every test patch: from the images or, in the supplementary file, from the list images.csv"""
    f, g = HERE / 'data' / 'pcam.npz', HERE / 'images.csv'
    if f.exists():
        z = np.load(f, allow_pickle=False); q = np.flatnonzero(z['part'] == 'test'); return z['y'][q], z['groups'][q]
    if g.exists():
        r = [x for x in csv.DictReader(open(g, newline='')) if (x['dataset'], x['part']) == ('pcam', 'test')]; return np.array([int(x['label']) for x in r]), np.array([x['slide'] for x in r])


T_ = pcam_test()
if T_:
    yt, wsi = T_
    slides, gi = np.unique(wsi, return_inverse=True); G, size = len(slides), np.bincount(gi)
    right = lambda d: np.bincount(gi, (np.load(RUNS / d['id'] / 'test_probs.npz')['p'].argmax(1) == yt).astype(float), G)
    rng, N = np.random.default_rng(0), 10000
    W = rng.multinomial(G, np.ones(G) / G, size=N); den = W @ size; pc = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    res['pcam']['slides'] = dict(n_slides=G, n_without_metastasis=int((np.bincount(gi, yt) == 0).sum()))
    for name, x, y in (('sl_kan', arm('pcam'), arm('pcam', sl='positional')), ('sl_dense', arm('pcam', 'dense1024'), arm('pcam', 'dense1024', 'positional'))):
        s = sorted(set(x) & set(y))
        if len(s) < 2: continue
        d = np.array([right(y[i]) - right(x[i]) for i in s]); draw = rng.integers(0, len(s), (N, len(s)))
        tum = np.bincount(gi, yt) > 0; per = 100 * (d / size).mean(0)                                     # mean gain on slides with and without metastasis
        res['pcam']['slides'][name] = dict(n=len(s), gain_with_metastasis=float(per[tum].mean()), gain_without_metastasis=float(per[~tum].mean()), patches=[100 * d.sum() / size.sum() / len(s), pc(100 * (W @ d.mean(0)) / den), pc([100 * (W[i] @ d[draw[i]].mean(0)) / den[i] for i in range(N)])],
                                           slides=[100 * (d / size).mean(), pc(100 * (W @ (d / size).mean(0)) / G), pc([100 * (W[i] @ (d / size)[draw[i]].mean(0)) / G for i in range(N)])])
    f = HERE / 'out' / 'extras' / 'same_slides.npz'
    if f.exists():                                       # by how much a patch-level split would overstate the accuracy
        z = np.load(f); x = {i: d for i, d in arm('pcam').items() if d['id'] in z.files}
        if len(x) > 1:
            same = {i: 100 * (z[d['id']].argmax(1) == z['y']).mean() for i, d in x.items()}
            res['pcam']['slides']['training_slides_minus_test_slides'] = dict(training=float(np.mean(list(same.values()))), test=float(np.mean([d['acc'] for d in x.values()])), diff=ci([same[i] - x[i]['acc'] for i in x]))
(OUT / 'stats6.json').write_text(json.dumps(res, indent=1))
f1 = lambda q: '   -   ' if q is None or q[0] is None else (f'{q[0]:6.1f} ({q[1]:4.1f})' if q[1] is not None else f'{q[0]:6.1f}       ')
f2 = lambda q: '      -       ' if q is None or q[0] is None else (f'{q[0]:+5.1f} [{q[1]:+5.1f},{q[2]:+5.1f}]' if q[1] is not None else f'{q[0]:+5.1f}             ')
print('runs', len(R))
for ds in ('pcam', 'crc'):
    print('\n==', ds, 'arms: n | rounds | accuracy | round 1 | early')
    for k, d in res[ds]['arms'].items():
        if d['n']: print(f"  {k:9s} {d['n']:2d} {f1(d['rounds'])} {f1(d['acc'])} {f1(d['r1'])} {f1(d['early'])}")
    print('   differences: n | rounds | accuracy | round 1 | early | fewer/more')
    for k, d in res[ds]['diff'].items():
        if d['n']: print(f"  {k:12s} {d['n']:2d} {f2(d['rounds'])} {f2(d['acc'])} {f2(d['r1'])} {f2(d['early'])}  {d['fewer']}/{d['more']}")
    print('   heterogeneity'); [print(f"    {a:5s} n={h['diff']['n']} ref {f1(h['ref']['rounds'])} {f1(h['ref']['acc'])}  diff {f2(h['diff']['rounds'])} {f2(h['diff']['acc'])} {f2(h['diff']['r1'])}") for a, h in res[ds]['hetero'].items() if h['diff']['n']]
    print('   warm start over all pairs', {m: f2(v) if isinstance(v, list) else v for m, v in res[ds]['pooled'].items()})
    print('   first round at 95% of the reference', res[ds]['reach'], f2(res[ds]['reach_diff']), f2(res[ds]['reach_diff_dense']), 'cv of rounds, dense', res[ds].get('cv_rounds_dense'))
print('\nsensitivity', res['pcam'].get('sensitivity'))
print('\nPCam, slides as units: estimate, slides resampled, slides and seeds resampled')
for k, v in res['pcam'].get('slides', {}).items(): print('  ', k, v)
f = HERE / 'out' / 'extras' / 'membership.json'
if f.exists():
    m = json.loads(f.read_text()); print('\nmembership inference: mean area under the ROC curve over seeds, 95% interval, seeds')
    for ds in ('crc', 'pcam'):
        for k, head, sl in (('ref', 'kan0', 'none'), ('pos', 'kan0', 'positional'), ('dense', 'dense1024', 'none'), ('denses', 'dense1024', 'positional')):
            v = [m[d['id']]['auc'] for d in arm(ds, head, sl).values() if d['id'] in m]
            if v: print(f"  {ds:5s} {k:7s}", ' '.join('-' if q is None else f'{q:.3f}' for q in ci(v)[:3]), len(v))
