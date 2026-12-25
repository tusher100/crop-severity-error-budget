"""Is the change shared by the field or only by plots scored together? Updates each scoring group with the change of another group (Section 3.3).
Usage: python maize/scoring_groups.py <path to uav4slb>
"""
import sys
R=sys.argv[1].rstrip('/')+'/'   # path to a clone of github.com/GageLab/uav4slb
import pandas as pd,numpy as np,glob,os,pathlib,time,json
K=['year','field','date']
d=pd.read_csv(R+'data/labels/full_dataset.csv')
for c in('date','flight_date'): d[c]=pd.to_datetime(d[c],format='%m/%d/%y')
d['uid']=d.year.astype(str)+d.field+'_'+d['plot'].astype(str);mods=[]
for f in sorted(glob.glob(R+'experiments/*/predictions/')):
    k=f.split('/')[-3].replace('_cv0','');q=pd.concat([pd.read_csv(x) for x in sorted(glob.glob(f+'fold_*_test_predictions.csv'))]).drop_duplicates('image_filename').set_index('image_filename').predicted
    d[k]=d.image_filename.map(q);mods.append(k)

s=d.drop_duplicates(['uid','date'])
s=s.sort_values(['uid','date']); st=s.groupby('uid').date.transform('size'); s2=s[st>=2].copy()
s2['set']=s2.groupby('uid').date.transform(lambda v:'|'.join(v.dt.strftime('%m%d')))

b=d.assign(a=d.signed_days_diff.abs()).sort_values('a').drop_duplicates(['uid','date']); sc=d.drop_duplicates(['uid','date'])[['uid','date','score']]
setm=s2.drop_duplicates('uid').set_index('uid')['set']
def pr(h):
    m=b.merge(sc.rename(columns={'date':'d2','score':'fut'}),on='uid');g=(m.d2-m.date).dt.days;m=m[(g-h).abs()<=1].assign(o=(g-h).abs()).sort_values('o').drop_duplicates(['uid','date']);m['set']=m.uid.map(setm);m['c']=m.fut-m.score;m['gap']=(m.d2-m.date).dt.days;return m[m.groupby(K).score.transform('size')>=20]
NV=.38
for h in(7,10,14):
    m=pr(h); 
    w=lambda col,keys:((m[col]-m.groupby(keys)[col].transform('mean'))**2).sum()/(len(m)-m.groupby(keys).ngroups)
    print(h,'days | change left after removing: season+field mean %.2f, field-day mean %.2f, field-day x scoring group %.2f | AI (EVA) centred the same way: %.2f %.2f'%(w('c',['year','field'])-2*NV,w('c',K)-2*NV,w('c',K+['set'])-2*NV,((lambda e:((e-e.groupby([m[i] for i in K]).transform('mean'))**2).sum()/(len(m)-m.groupby(K).ngroups))(m.eva02_base-m.score))-NV,((lambda e:((e-e.groupby([m[i] for i in K+['set']]).transform('mean'))**2).sum()/(len(m)-m.groupby(K+['set']).ngroups))(m.eva02_base-m.score))-NV))
    G=m.groupby(['year','field','date','set']).agg(n=('c','size'),shift=('c','mean'),lvl=('score','mean'),gap=('gap','mean')).reset_index(); G=G[G.n>=20]
    # update a group with the change of ANOTHER group of the same field whose window starts within 3 days
    rows=[]
    for i,g in G.iterrows():
        q=m[(m.year==g.year)&(m.field==g.field)&(m.date==g.date)&(m.set==g.set)]
        for j,o in G.iterrows():
            if i!=j and o.year==g.year and o.field==g.field and abs((o.date-g.date).days)<=3 and o.set!=g.set: rows.append((g.year,g.field,g.date.date(),o.date.date(),g.n,o.n,g['shift'],o['shift'],((q.eva02_base-q.fut)**2).mean(),((q.eva02_base+g['shift']-q.fut)**2).mean(),((q.eva02_base+o['shift']-q.fut)**2).mean()))
    R=pd.DataFrame(rows,columns='year field d_group d_other n n_other own other asis own_mse other_mse'.split())
    if len(R): R['w']=R.n/R.groupby(['year','field','d_group','n']).n.transform('size'); f=lambda c:np.sqrt(np.average(R[c],weights=R.w)); print('   pairs',len(R),'RMSE no update %.2f, own group change %.2f, other group change %.2f | SD of difference in shift %.2f'%(f('asis'),f('own_mse'),f('other_mse'),np.sqrt(np.mean((R.own-R.other)**2)/1)))
    if h==7: print(G.round(2).to_string())
