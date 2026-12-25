"""How much of the maize result rests on two field-days (C7B and C10, 10-11 July 2025)? Error budget by field-day and by year, the interval of
"change minus network", and the split, expert comparison, revisit test and other-years forecast with and without these two field-days
(Tables 8 and 10, Sections 3.2 to 3.4).
Usage: python maize/two_field_days.py <path to uav4slb>
"""
import sys, glob, numpy as np, pandas as pd
R = sys.argv[1].rstrip('/') + '/'; K = ['year', 'field', 'date']
d = pd.read_csv(R + 'data/labels/full_dataset.csv')
for c in ('date', 'flight_date'): d[c] = pd.to_datetime(d[c], format='%m/%d/%y')
d['uid'] = d.year.astype(str) + d.field + '_' + d['plot'].astype(str)
r = pd.read_csv(R + 'data/labels/long_format_ratings.csv').groupby(['plot', 'rater']).score.mean().unstack().dropna()
rc = r - r.mean(); NV = (rc.sub(rc.mean(axis=1), axis=0)**2).values.sum() / ((len(r) - 1) * 4)   # variance of one rater, offsets removed
q = pd.concat([pd.read_csv(x) for x in sorted(glob.glob(R + 'experiments/eva02_base*/predictions/fold_*_test_predictions.csv'))]).drop_duplicates('image_filename')
d['p'] = d.image_filename.map(q.set_index('image_filename').predicted)
b = d.assign(a=d.signed_days_diff.abs()).sort_values('a').drop_duplicates(['uid', 'date']); sc = b[['uid', 'date', 'score', 'p']].rename(columns={'date': 'd2', 'score': 'fut', 'p': 'p2'})
print('rater variance %.3f' % NV)

def pair(h):
    m = b.merge(sc, on='uid'); g = (m.d2 - m.date).dt.days
    m = m[(g - h).abs() <= 1].assign(o=(g - h).abs()).sort_values('o').drop_duplicates(['uid', 'date'])
    return m[m.groupby(K).score.transform('size') >= 20]

ci = lambda v: tuple(float(x) for x in np.nanpercentile(v, [2.5, 97.5]).round(2))
def budget(m, name, n=5000):
    c, e, t = m.fut - m.score, m.p - m.score, m.p - m.fut; g = [m[k] for k in K]
    s = pd.DataFrame(dict(n=1, c2=c**2, e2=e**2, cc=(c - c.groupby(g).transform('mean'))**2, ec=(e - e.groupby(g).transform('mean'))**2, t2=t**2, tc=(t - t.groupby(g).transform('mean'))**2)).groupby(g).sum().values
    def f(z):
        N = z[..., 0].sum(-1); G = z.shape[-2]; k = N / (N - G); S = [z[..., j].sum(-1) for j in range(7)]
        chg, net = S[1] / N - 2 * NV, S[2] / N - NV; pc, pn = S[3] / N * k - 2 * NV, S[4] / N * k - NV
        return dict(change=chg, network=net, change_minus_network=chg - net, plot_change=pc, plot_network=pn, plot_change_minus_network=pc - pn, rmse_no_update=(S[5] / N)**.5, rmse_shared_known=(S[6] / N)**.5, expert_cut=100 * (1 - (S[3] / S[6])**.5), shared_pct=100 * (1 - pc / chg))
    p = f(s); B = f(s[np.random.default_rng(0).integers(0, len(s), (n, len(s)))])
    print(f'\n{name}: pairs {len(m)}, plots {m.uid.nunique()}, field-days {len(s)}, mean change {c.mean():.2f}'); [print(f'  {k:26s}{p[k]:7.2f} {ci(B[k])}') for k in p]; print('  share of samples with change > network %.4f' % (B['change_minus_network'] > 0).mean())

def forecast(m, name):   # mean change of the other years, all their field-days, no new visit
    s = m.groupby(K).apply(lambda q: (q.fut - q.score).mean(), include_groups=False).rename('shift').reset_index()
    s['guess'] = [s[s.year != y].groupby('year')['shift'].mean().mean() for y in s.year]; x = m.merge(s, on=K); f = lambda a: (a**2).mean()**.5
    c = x.fut - x.score; z = pd.DataFrame(dict(n=1., a=(x.p - x.fut)**2, f=(x.p + x.guess - x.fut)**2, best=(x.p + x['shift'] - x.fut)**2, left=(c - x.guess)**2)); rg = np.random.default_rng(0); up = []
    for _, i in x.groupby(K).indices.items():   # update from three revisited plots
        q = x.iloc[i]; a, s_, y = q.p.values, q.score.values, q.fut.values
        up.append(np.mean([((a[j[3:]] + (y - s_)[j[:3]].mean() - y[j[3:]])**2).mean() for j in (rg.permutation(len(q)) for _ in range(500))]) * len(q))
    v = np.c_[z.groupby([x[k] for k in K]).sum().values, up]; g = lambda ix: v[ix].sum(-2); q, B = g(np.arange(len(v))), g(np.random.default_rng(1).integers(0, len(v), (5000, len(v)))); rm = lambda w, j: (w[..., j] / w[..., 0])**.5
    print(f'  forecast, {name}: RMSE {rm(q, 2):.2f} {ci(rm(B, 2))} | forecast minus update from 3 plots {rm(q, 2) - rm(q, 5):.2f} {ci(rm(B, 2) - rm(B, 5))} | change left after the forecast {q[4] / q[0] - 2 * NV:.2f} {ci(B[:, 4] / B[:, 0] - 2 * NV)}')
    print(f'  forecast, {name}: no update {f(x.p - x.fut):.2f} | other-years change {f(x.p + x.guess - x.fut):.2f} | true shared change {f(x.p + x["shift"] - x.fut):.2f}')

C = ['asis', 'expert_shift', 'network_shift', 'no_photo_mean', 'true_shift']
def revisit(m, name, seed=0):
    m = m[m.groupby(K).score.transform('size') >= 60]; rg = np.random.default_rng(seed); rows = []
    for key, q in m.groupby(K):
        a, a2, s, f = q.p.values, q.p2.values, q.score.values, q.fut.values; N = len(q)
        for n in (3, 5, 10, 20):
            acc = np.zeros(5)
            for _ in range(200):
                i = rg.permutation(N); r_, o = i[:n], i[n:]
                acc += [((p - f[o])**2).mean() for p in (a[o], a[o] + (f - s)[r_].mean(), a[o] + (a2 - a)[r_].mean(), np.full(len(o), f[r_].mean()), a[o] + (f - s).mean())]
            rows.append((N, n, *(acc / 200)))
    T = pd.DataFrame(rows, columns=['N', 'n', *C])
    for n, q in T.groupby('n'):
        v, w, rb = q[C].values, q.N.values, np.random.default_rng(1); f = lambda ix: np.sqrt((v[ix] * w[ix][..., None]).sum(-2) / w[ix].sum(-1)[..., None])
        p = f(np.arange(len(q))); B = f(rb.integers(0, len(q), (5000, len(q)))); cap = lambda z, j: 100 * (z[..., 0] - z[..., j]) / (z[..., 0] - z[..., 4])
        print(f'  revisit, {name}, n={n}, field-days {len(q)}', dict(zip(C, p.round(2).tolist())), 'recovered expert', float(cap(p, 1).round()), ci(cap(B, 1)), 'network', float(cap(p, 2).round()), ci(cap(B, 2)), 'no-photo minus update', round(p[3] - p[1], 2), ci(B[:, 3] - B[:, 1]))

BIG = lambda m: (m.year == 2025) & (((m.field == 'C7B') & (m.date == '2025-07-10')) | ((m.field == 'C10') & (m.date == '2025-07-11')))
for h in (7, 10, 14):
    m = pair(h); print(f'\n######## {h} days')
    s = m.groupby(K).apply(lambda q: pd.Series(dict(n=len(q), change=((q.fut - q.score)**2).mean() - 2 * NV, network=((q.p - q.score)**2).mean() - NV, shift=(q.fut - q.score).mean())), include_groups=False); print(s.round(2).to_string())
    print('field-days with change > network:', int((s.change > s.network).sum()), 'of', len(s), '| equal weight per field-day: change %.2f network %.2f' % (s.change.mean(), s.network.mean()))
    parts = [('all', m)]
    if h == 7: parts += [('without the two field-days', m[~BIG(m)]), ('the two field-days', m[BIG(m)])] + [(str(y), z) for y, z in m.groupby('year')]
    elif h == 10:
        top = s.sort_values('change').index[-2:]; print('two largest:', list(top)); parts += [('without the two largest', m[~pd.MultiIndex.from_frame(m[K]).isin(top)])]
    for nm, z in parts:
        budget(z, nm)
        if nm in ('all', 'without the two field-days', 'without the two largest'): forecast(z, nm); revisit(z, nm)
