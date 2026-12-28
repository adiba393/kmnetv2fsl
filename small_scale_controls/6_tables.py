# LaTeX of the small-scale controls, filled from analysis/stats6.json; nothing is typed by hand. main_table(): Supplementary Table S5; hetero(): rows of
# Supplementary Table S6. Prints both; \noresult{} stands where a run is missing.
import json, os, math
P0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analysis', 'stats6.json')
S = json.load(open(P0)); MISSING = r'\noresult{}'


def num(v, d=1, sign=False):
    from decimal import Decimal, ROUND_HALF_UP                      # half away from zero, as in the text of the paper
    v = Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    return f"{0:.{d}f}" if v == 0 else f"{v:+}" if sign else f"{v}"


def minus(s):  # text mode: a real minus sign
    return s.replace('-', '$-$').replace('+', '$+$')


def sd(q, d=1):
    if q is None or q[0] is None: return MISSING
    return num(q[0], d) + (f" ({num(q[1], d)})" if q[1] is not None else '')


def dif(q, d=1):
    """difference with the half-width of its 95% t interval; bold when the interval excludes zero"""
    if q is None or q[0] is None: return MISSING
    if q[1] is None: return f"${num(q[0], d, True)}$"
    t = rf"{num(q[0], d, True)}\pm{num((q[2] - q[1]) / 2, d)}"
    return (r"{\boldmath$%s$}" if q[1] > 0 or q[2] < 0 else "$%s$") % t


def mobilenet(k):
    """PCam: MobileNetV2 with the dense head over the three seeds of the DenseNet121 runs"""
    a, d = S['pcam']['arms'].get('dn121', {'n': 0}), S['pcam']['diff'].get('dn121_dense')
    if not a['n']: return '--'
    assert a['n'] == 3; return num(a[k][0] - d[k][0], 1)


GROUPS = [
 (r'Dense head (differences from FL)', [('Centralised', 'cent', 'cent_dense'), ('FL', 'dense', None), ('FL + SL', 'denses', 'denses_dense')]),
 (r'KAN head (differences from FL + KAN)', [('FL + KAN', 'ref', None), (r'\textbf{KMNetV2-FSL}', 'pos', 'pos_ref')]),
 (r'What is transferred: KMNetV2-FSL with other output columns (differences from FL + KAN)', [('SL, map, seeds 0 to 4', 'pos5', 'pos5_ref'), ('SL, new output layer', 'new', 'new_ref'), ('SL, permuted columns', 'perm', 'perm_ref')]),
 (r'Source: KMNetV2-FSL from other sources (differences from FL + KAN)', [('SL from a third dataset', 'k16', 'k16_ref'), ('SL, target-informed source', 'inf', 'inf_ref')]),
 (r'Optimiser: FL + KAN without SL (differences from FL + KAN)', [('FedProx', 'prox', 'prox_ref'), ('SCAFFOLD', 'scaf', 'scaf_ref')]),
 (r'MLP of equal size in place of the KAN layers (differences from the KAN head with the same start)', [('FL + MLP', 'mlp', 'mlp_ref'), ('FL + SL + MLP', 'mlps', 'mlps_pos')]),
 (r'Backbone: FL with the dense head (differences from MobileNetV2 over the same three seeds: %s rounds, %s\%%)' % (mobilenet('rounds'), mobilenet('acc')), [('DenseNet121', 'dn121', 'dn121_dense'), ('VGG19', 'vgg', 'vgg_dense')]),
]


def cells(ds, a, d):
    A = S[ds]['arms'].get(a, {'n': 0}); D = S[ds]['diff'].get(d) if d else None
    if not A['n']:
        return ['5', '10.2 (3.0)', '90.0 (3.0)'] + [r'$+2.4\pm7.8$'] * 3 if os.environ.get('TRIAL') else None      # TRIAL=1: full-length table for judging the layout
    r = '---' if a == 'cent' else sd(A['rounds'])
    c = [str(A['n']), r, sd(A['acc'])]
    if d is None:
        c += ['---'] * 3
    elif D and D['n']:
        c += ['---' if a == 'cent' else dif(D['rounds']), dif(D['acc']), '---' if a == 'cent' else dif(D['r1'])]
    else:
        c += [MISSING] * 3
    return c


def main_table():
    L = []
    for k, (g, rows) in enumerate(GROUPS):
        R = []
        for name, a, d in rows:
            x, y = cells('crc', a, d), cells('pcam', a, d)
            if x is None and y is None: continue
            blank = ['---'] * 6
            R.append(name + ' & ' + ' & '.join((x or blank) + (y or blank)) + r' \\')
        if R:
            L.append((r'\midrule' + '\n' if k else '') + r'\multicolumn{13}{@{}l}{\emph{%s}} \\' % g); L += R
    return r'''\begin{table*}[!t]
\caption{\small Matched Controls at Small Scale: One Factor Changed at a Time, Runs Paired by Seed}
\label{tab:small}
\centering
\scriptsize
\renewcommand{\arraystretch}{1.04}
\setlength{\tabcolsep}{2.2pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l r cc ccc r cc ccc@{}}
\toprule
& \multicolumn{6}{c}{\textbf{Target CRC} (nine classes; source PCam)} & \multicolumn{6}{c}{\textbf{Target PCam} (two classes; source CRC)} \\
\cmidrule(lr){2-7}\cmidrule(l){8-13}
& & & & \multicolumn{3}{c}{\textbf{Difference} \boldmath$\pm$ \textbf{95\% interval}} & & & & \multicolumn{3}{c}{\textbf{Difference} \boldmath$\pm$ \textbf{95\% interval}} \\
\cmidrule(lr){5-7}\cmidrule(l){11-13}
\textbf{Arm} & \boldmath$n$ & \textbf{Rounds} & \textbf{Acc.\ (\%)} & Rounds & Acc.\ (pp) & Round 1 (pp)
& \boldmath$n$ & \textbf{Rounds} & \textbf{Acc.\ (\%)} & Rounds & Acc.\ (pp) & Round 1 (pp) \\
\midrule
''' + '\n'.join(L) + r'''
\bottomrule
\end{tabular*}

\vspace{2pt}
\parbox{\textwidth}{\scriptsize ''' + NOTE + r'''}
\end{table*}
'''


NOTE = r'''KMNetV2-FSL is FL + SL + KAN. $n$: seeds. Rounds: communication rounds executed until early stopping; Acc.: test accuracy at the round kept by
validation; both as mean (standard deviation). Differences: mean over pairs of runs with the same seed $\pm$ half-width of the 95\%
$t$ interval, not corrected for the number of comparisons; bold: zero excluded. Round 1: test accuracy after the first round.
Third dataset: colorectal texture tiles in eight classes~\cite{kather2016multiclass}. Target-informed source: a source model that had
itself been started from the target. FedProx: $\mu=0.01$, chosen from 0.01, 0.1, and 1 on the validation data of CRC, one seed. SCAFFOLD: the corrected
gradient is passed to Adam; it exchanges 39.7\,MB per client and round instead of 20.0. MLP: 572 SiLU units. The centralised arm
is trained on the pooled patches of all clients and is evaluated and stopped as the federated ones, every three epochs. The other
backbones were run on PCam only; every VGG19 model that validation kept predicts a single class.'''


def hetero():
    N = {'a0.1': r'$\alpha=0.1$', 'a0.5': r'$\alpha=0.5$', 'a1.0': r'$\alpha=1.0$', 'iid': 'IID', 'hospital': 'Hospitals'}
    L = []
    for ds, t in (('crc', 'Target CRC'), ('pcam', 'Target PCam')):
        L.append((r'\midrule' + '\n' if L else '') + r'\multicolumn{8}{@{}l}{\emph{%s}} \\' % t)
        for a in ('a0.1', 'a0.5', 'a1.0', 'iid') + (('hospital',) if ds == 'pcam' else ()):
            h = S[ds]['hetero'][a]; x, y = h['ref'], h['pos']
            if not (x['n'] and y['n']):
                L.append(N[a] + ' & ' + ' & '.join([MISSING] * 7) + r' \\'); continue
            n = str(x['n']) if x['n'] == y['n'] else f"{x['n']}/{y['n']}"
            L.append(N[a] + ' & ' + n + ' & ' + ' & '.join(sd(q[k]) for q in (x, y) for k in ('rounds', 'acc', 'r1')) + r' \\')
    return '\n'.join(L)


def heads():
    """rows of the table of the parts of the head (CRC, no SL, seeds 0 to 2)"""
    N = (('dense', 'Dense, 1024 units'), ('proj', 'Projection (P)'), ('proj_ln', 'P + LN'), ('mlp', 'P + LN + MLP'), ('spline', 'P + LN + spline only$^{\\ast}$'), ('kan', 'P + LN + KAN'))
    L, H = [], S['crc'].get('heads', {})
    for k, name in N:
        h = H.get(k)
        L.append(name + ' & ' + (' & '.join([f"{round(h['head_params'] / 1000):,}".replace(',', '{,}')] + [sd(h[q]) for q in ('rounds', 'acc', 'r1', 'early')]) if h else ' & '.join([MISSING] * 5)) + r' \\')
    return '\n'.join(L)


if __name__ == '__main__':
    t = main_table(); print(t); print(hetero()); print('% parts of the head'); print(heads()); print('% places without a result:', t.count('noresult') + hetero().count('noresult') + heads().count('noresult'))
