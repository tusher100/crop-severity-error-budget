"""Maize error budget: network error, rater noise and disease change with 95% intervals (bootstrap of field-days), expert against network,
and the gain from knowing the mean change of the other years (Fig. 12b, last column of Table 9, Sections 3.2 to 3.4).
The paper uses the values with rater offsets removed ("rater noise removed", 0.38).
Usage: python maize/error_budget_intervals.py <path to uav4slb>
"""
import sys
R=sys.argv[1].rstrip('/')+'/'   # path to a clone of github.com/GageLab/uav4slb
import pandas as pd,numpy as np,glob,json,os

d=pd.read_csv(R+'data/labels/full_dataset.csv')
for c in('date','flight_date'): d[c]=pd.to_datetime(d[c],format='%m/%d/%y')
d['uid']=d.year.astype(str)+d.field+'_'+d['plot'].astype(str)
sc=d.drop_duplicates(['uid','date'])[['uid','date','score']]
# rater noise: 5 raters, same plots, same day. with rater offsets kept (absolute) and removed (relative)
r=pd.read_csv(R+'data/labels/long_format_ratings.csv').groupby(['plot','rater']).score.mean().unstack().dropna()
noise_abs=r.var(axis=1,ddof=1).mean(); rc=r-r.mean(); noise_rel=(rc.sub(rc.mean(axis=1),axis=0)**2).values.sum()/((len(r)-1)*4)
print('raters: plots',len(r),'noise var abs %.2f rel %.2f'%(noise_abs,noise_rel),'RMSE between two raters %.2f'%np.sqrt(2*noise_abs))
P={}
for f in sorted(glob.glob(R+'experiments/*/predictions/')):
    k=f.split('/')[-3].replace('_cv0',''); q=pd.concat([pd.read_csv(x) for x in sorted(glob.glob(f+'fold_*_test_predictions.csv'))])
    P[k]=q.drop_duplicates('image_filename').set_index('image_filename').predicted
d=d.join(pd.DataFrame(P),on='image_filename'); mods=list(P); print({m:int(d[m].notna().sum()) for m in mods})
# future expert score h days (+-1) after today's expert score; nearest date, one image per plot-score date (closest flight)
b=d.assign(a=d.signed_days_diff.abs()).sort_values('a').drop_duplicates(['uid','date'])
def pair(h):
    m=b.merge(sc.rename(columns={'date':'d2','score':'fut'}),on='uid'); g=(m.d2-m.date).dt.days; m=m[(g-h).abs()<=1].assign(o=(g-h).abs()); return m.sort_values('o').drop_duplicates(['uid','date'])
def cl_boot(m,fn,n=2000):   # resample field x score-date blocks: weather and rater of a day are shared
    G=[g for _,g in m.groupby(['year','field','date'])]; rg=np.random.default_rng(0); return np.array([fn(pd.concat([G[i] for i in rg.integers(0,len(G),len(G))])) for _ in range(n)])
ci=lambda v:[round(float(x),2) for x in np.nanpercentile(v,[2.5,97.5])]
OUT={}
for h in(7,10,14):
    m=pair(h); 
    if len(m)<200: print(h,'too few',len(m)); continue
    print(f'\n== {h} days: n {len(m)}, plots {m.uid.nunique()}, field-days {m.groupby(["year","field","date"]).ngroups}, mean change {(m.fut-m.score).mean():.2f}')
    n_=noise_abs
    def parts(q,k='eva02_base'):
        mod=((q[k]-q.score)**2).mean(); gr=((q.fut-q.score)**2).mean(); tot=((q[k]-q.fut)**2).mean(); return np.array([mod-n_,gr-2*n_,n_,tot])
    p=parts(m); bt=cl_boot(m,parts,1000)
    for j,nm in enumerate(['model error (rater noise removed)','disease change (rater noise removed)','one rater noise','direct: AI today vs expert later']): print(f'  {nm:40s} MSE {p[j]:.2f} {ci(bt[:,j])}  RMSE {np.sqrt(max(p[j],0)):.2f}')
    print('  growth minus model MSE %.2f'%(p[1]-p[0]),ci(bt[:,1]-bt[:,0]))
    for k in mods:
        q=m.dropna(subset=[k]); f=lambda z:np.array([((z[k]-z.fut)**2).mean()**.5,((z.score-z.fut)**2).mean()**.5]); a=f(q); z=cl_boot(q,f,300); cut=100*(1-a[1]/a[0]); w=q.groupby(['year','field','date'])
        rm=np.average(w.apply(lambda g:np.corrcoef(g[k],g.fut)[0,1]),weights=w.size()); rs=np.average(w.apply(lambda g:np.corrcoef(g.score,g.fut)[0,1]),weights=w.size()); rn=np.average(w.apply(lambda g:np.corrcoef(g.score,g[k])[0,1]),weights=w.size())
        print(f'  {k:18s} RMSE now {((q[k]-q.score)**2).mean()**.5:.2f} | AI->later {a[0]:.2f}  expert->later {a[1]:.2f}  cut if expert used {cut:5.1f}% {ci(100*(1-z[:,1]/z[:,0]))} | within field-day r: AI-later {rm:.2f} expert-later {rs:.2f} AI-expert now {rn:.2f}')
m=pair(7); print('\nby field, 7 days:'); print(m.groupby(['year','field']).apply(lambda q:pd.Series(dict(n=len(q),model=((q.eva02_base-q.score)**2).mean()-noise_abs,growth=((q.fut-q.score)**2).mean()-2*noise_abs,mean_change=(q.fut-q.score).mean(),ai_later=((q.eva02_base-q.fut)**2).mean()**.5,expert_later=((q.score-q.fut)**2).mean()**.5))).round(2))


import warnings; warnings.filterwarnings('ignore')
K=['year','field','date']
def split(q,k,n1):
    g=q.groupby(K); e=q[k]-q.score; c=q.fut-q.score; t=q[k]-q.fut; N=len(q); G=g.ngroups; f=N/(N-G)
    w=lambda x:((x-x.groupby([q[i] for i in K]).transform('mean'))**2).mean()*f
    return np.array([(e**2).mean()-n1,w(e)-n1,(c**2).mean()-2*n1,w(c)-2*n1, w(t)**.5, w(c)**.5])
nm=['model, all','model, plot-level only','change, all','change, plot-level only','RMSE AI->later after shared shift removed','RMSE expert->later after shared shift removed']
rows=[]
for h in(7,10,14):
    m=pair(h); m=m[m.groupby(K).score.transform('size')>=20]
    print(f'\n== {h} days n {len(m)} field-days {m.groupby(K).ngroups}')
    for n1,l in((noise_rel,'rater noise removed'),(0,'no noise correction')):
        p=split(m,'eva02_base',n1); bt=cl_boot(m,lambda z:split(z.assign(date=z.date),'eva02_base',n1),500)
        print(' ',l); [print(f'    {nm[j]:48s}{p[j]:6.2f} {ci(bt[:,j])}') for j in range(6)]
        d_=bt[:,3]-bt[:,1]; print('    plot-level change minus plot-level model %.2f'%(p[3]-p[1]),ci(d_))
    print('  all models (noise removed): plot-level model error | cut in plot-level RMSE if expert used today')
    for k in mods:
        p=split(m,k,noise_rel); b2=cl_boot(m,lambda z:split(z,k,noise_rel),200); rows.append((h,k,p[1],p[3],100*(1-p[5]/p[4])))
        print(f'    {k:18s} model {p[1]:.2f}  change {p[3]:.2f}  cut {100*(1-p[5]/p[4]):5.1f}% {ci(100*(1-b2[:,5]/b2[:,4]))}')
    z=m.groupby(K).apply(lambda q:pd.Series(dict(n=len(q),shift=(q.fut-q.score).mean(),chg=(q.fut-q.score).var()-2*noise_rel,mod=(q.eva02_base-q.score).var()-noise_rel,bias=(q.eva02_base-q.score).mean())))
    print(z.round(2).to_string())


# can the shared shift be guessed beforehand? predict it for each field-day from the OTHER years' mean change (same horizon)
for h in(7,10,14):
    m=pair(h); m=m[m.groupby(K).score.transform('size')>=20]; s=m.groupby(K).apply(lambda q:pd.Series(dict(n=len(q),shift=(q.fut-q.score).mean()))).reset_index()
    s['guess']=[s[s.year!=y].groupby('year')['shift'].mean().mean() for y in s.year]
    x=m.merge(s,on=K); r=lambda a:((a)**2).mean()**.5
    print(h,'days: RMSE of later score | AI today %.2f | AI + other-years shift %.2f | AI + true shift %.2f | expert today %.2f | expert + other-years shift %.2f | expert + true shift %.2f'%(r(x.eva02_base-x.fut),r(x.eva02_base+x.guess-x.fut),r(x.eva02_base+x['shift']-x.fut),r(x.score-x.fut),r(x.score+x.guess-x.fut),r(x.score+x['shift']-x.fut)),'| miss of shift guess, MSE %.2f'%((x['shift']-x.guess)**2).mean())
