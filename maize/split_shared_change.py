"""Paper 6, second crop: maize leaf blight scored from drone photos (GageLab/uav4slb, commit 6a03b57).
Is the 7-14 day change in disease score shared by all plots of a field, or different in each plot, and how does it compare with AI-model error?
Data: git clone https://github.com/GageLab/uav4slb  (paper doi:10.1002/ppj2.70122). Predictions are leave-one-year-out.
Usage: python split_shared_change.py <path to uav4slb>"""
import sys, glob, numpy as np, pandas as pd
R = sys.argv[1]; K = ['year', 'field', 'date']
d = pd.read_csv(f'{R}/data/labels/full_dataset.csv')
for c in ('date', 'flight_date'): d[c] = pd.to_datetime(d[c], format='%m/%d/%y')
d['uid'] = d.year.astype(str) + d.field + '_' + d['plot'].astype(str)
sc = d.drop_duplicates(['uid', 'date'])[['uid', 'date', 'score']]
r = pd.read_csv(f'{R}/data/labels/long_format_ratings.csv').groupby(['plot', 'rater']).score.mean().unstack().dropna()
rc = r - r.mean(); noise = (rc.sub(rc.mean(axis=1), axis=0)**2).values.sum() / ((len(r) - 1) * 4)   # one rater, rater offsets removed
for f in sorted(glob.glob(f'{R}/experiments/*/predictions/')):
    q = pd.concat([pd.read_csv(x) for x in sorted(glob.glob(f + 'fold_*_test_predictions.csv'))])
    d[f.split('/')[-3].replace('_cv0', '')] = d.image_filename.map(q.drop_duplicates('image_filename').set_index('image_filename').predicted)
b = d.assign(a=d.signed_days_diff.abs()).sort_values('a').drop_duplicates(['uid', 'date'])
rms = lambda x: float((x**2).mean()**.5)
for h in (7, 10, 14):
    m = b.merge(sc.rename(columns={'date': 'd2', 'score': 'fut'}), on='uid'); g = (m.d2 - m.date).dt.days
    m = m[(g - h).abs() <= 1].assign(o=(g - h).abs()).sort_values('o').drop_duplicates(['uid', 'date']); m = m[m.groupby(K).score.transform('size') >= 20]
    N, G = len(m), m.groupby(K).ngroups; w = lambda x: ((x - x.groupby([m[i] for i in K]).transform('mean'))**2).sum() / (N - G)
    c, e = m.fut - m.score, m.eva02_base - m.score; s = c.groupby([m[i] for i in K]).transform('mean')
    t = m.assign(c=c).groupby(K).c.mean().reset_index(); o = m.year.map({y: t[t.year != y].groupby('year').c.mean().mean() for y in t.year.unique()})
    print(f'{h} days: n={N} field-days={G} noise={noise:.2f} | change all {(c**2).mean()-2*noise:.2f} plot-level {w(c)-2*noise:.2f} | model all {(e**2).mean()-noise:.2f} plot-level {w(e)-noise:.2f}')
    for nm, a in (('AI (EVA-02)', m.eva02_base), ('expert', m.score)): print(f'   RMSE vs later score, {nm}: as is {rms(a-m.fut):.2f}, + other years mean change {rms(a+o-m.fut):.2f}, + true field change {rms(a+s-m.fut):.2f}')
