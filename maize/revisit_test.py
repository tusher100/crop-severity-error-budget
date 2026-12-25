"""Paper 6, maize: how many plots must be scored again after 7-14 days to learn the field's disease trend?
Rule fixed before running: captured = share of the best-case gain (as is -> true field change) on plots NOT revisited; enough = smallest n with
captured >= 80% and lower 95% bound (bootstrap of field-days) >= 50%, and better than giving every plot the later mean of the revisited plots.
Usage: python revisit_test.py <path to a clone of github.com/GageLab/uav4slb>"""
import sys, glob, numpy as np, pandas as pd
R = sys.argv[1]; K = ['year', 'field', 'date']; NS = (3, 5, 10, 20, 50); C = ['asis', 'expert_shift', 'ai_shift', 'no_photo_mean', 'calibrate', 'true_shift']
d = pd.read_csv(f'{R}/data/labels/full_dataset.csv'); mods = []
for c in ('date', 'flight_date'): d[c] = pd.to_datetime(d[c], format='%m/%d/%y')
d['uid'] = d.year.astype(str) + d.field + '_' + d['plot'].astype(str)
for f in sorted(glob.glob(f'{R}/experiments/*/predictions/')):
    k = f.split('/')[-3].replace('_cv0', ''); q = pd.concat([pd.read_csv(x) for x in sorted(glob.glob(f + 'fold_*_test_predictions.csv'))]).drop_duplicates('image_filename')
    d[k] = d.image_filename.map(q.set_index('image_filename').predicted); mods.append(k)
b = d.assign(a=d.signed_days_diff.abs()).sort_values('a').drop_duplicates(['uid', 'date']); rg = np.random.default_rng(0); rows = []
for h in (7, 10, 14):
    m = b.merge(b[['uid', 'date', 'score'] + mods].rename(columns={'date': 'd2', 'score': 'fut', **{k: k + '_2' for k in mods}}), on='uid'); g = (m.d2 - m.date).dt.days
    m = m[(g - h).abs() <= 1].assign(o=(g - h).abs()).sort_values('o').drop_duplicates(['uid', 'date']); m = m[m.groupby(K).score.transform('size') >= 60]
    for k in mods:
        for key, q in m.groupby(K):
            a, a2, s, f = q[k].values, q[k + '_2'].values, q.score.values, q.fut.values; N = len(q)
            for n in NS:
                acc = np.zeros(6)
                for _ in range(200):
                    i = rg.permutation(N); r, o = i[:n], i[n:]
                    acc += [((p - f[o])**2).mean() for p in (a[o], a[o] + (f - s)[r].mean(), a[o] + (a2 - a)[r].mean(), np.full(len(o), f[r].mean()), a[o] + f[r].mean() - a[r].mean(), a[o] + (f - s).mean())]
                rows.append((h, k, N, n, *(acc / 200)))
T = pd.DataFrame(rows, columns=['h', 'model', 'N', 'n', *C])
for (h, k, n), q in T.groupby(['h', 'model', 'n']):
    if k != 'eva02_base' and not (h == 7 and n == 10): continue
    v, w, r = q[C].values, q.N.values, np.random.default_rng(1); f = lambda ix: np.sqrt(np.average(v[ix], axis=0, weights=w[ix])); p = f(np.arange(len(q))); B = np.array([f(r.integers(0, len(q), len(q))) for _ in range(2000)])
    cap = lambda z, j: 100 * (z[..., 0] - z[..., j]) / (z[..., 0] - z[..., 5]); print(h, k, f'n={n}', dict(zip(C, p.round(2))), {C[j]: (round(cap(p, j)), *np.percentile(cap(B, j), [2.5, 97.5]).round()) for j in (1, 2, 4)})
