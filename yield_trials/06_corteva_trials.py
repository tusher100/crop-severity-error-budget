# %% [markdown]
# # Paper 6 - Notebook 06: does disease seen at spraying time predict the REAL benefit of spraying?
# Data: 168 fungicide trials in European wheat, 2014-2018 (Holst and Donner, Corteva Agriscience, CC BY 4.0, doi:10.5281/zenodo.6390211).
# Weather: NASA POWER daily. Benefit = measured yield of sprayed plots relative to unsprayed plots in the same trial.
# Pass mark, fixed before running: disease at spraying time cuts avoidable loss by 10% or more against the best rule that uses no disease information
# (95% CI above zero) in at least 2 of 3 break-even levels, with whole YEARS held out.
# %%
import os, json, time, warnings, urllib.request; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from concurrent.futures import ThreadPoolExecutor
OUT=os.environ.get('P6_OUT','/kaggle/working'); FAKE=os.environ.get('P6_FAKE6'); REP={}; t0=time.time()
def show(n,t): REP[n]=t; print('\n==',n,round(time.time()-t0),'s'); [print(k,v) for k,v in t.items()] if isinstance(t,dict) else print(t)
src=FAKE or 'https://zenodo.org/records/6390211/files/corteva-wheat-diseases.txt?download=1'
if not FAKE:
    rq=urllib.request.Request(src,headers={'User-Agent':'Mozilla/5.0 research'}); open(f'{OUT}/corteva.txt','wb').write(urllib.request.urlopen(rq,timeout=180).read()); src=f'{OUT}/corteva.txt'
d=pd.read_csv(src,sep='\t',dtype=str,keep_default_na=False)
for c in('Value','Daft','Latitude','Longitude','GsFrom','NumSprays'): d[c]=pd.to_numeric(d[c],errors='coerce')
d['Date']=pd.to_datetime(d.Date); d['year']=d.Field.str[:4].astype(int); d=d.dropna(subset=['Value']); print(d.shape,d.Field.nunique())
# %%
# yield gain per trial. Values are mixed units (weight per plot, t/ha, % of untreated): match treated to untreated values of similar size
def clusters(v):
    v=np.sort(v); cut=np.where(v[1:]>1.6*v[:-1])[0]+1; return [x for x in np.split(v,cut)]
Yl=[]
for f,a in d[d.EvaluationType.isin(['YIELD','YIELD_STD'])&(d.Value>0)].groupby('Field'):
    cand=[]
    for e,b in a.groupby('EvaluationType'):
        for ap,tr in b[b.Treatment=='Treated'].groupby('Applications'):
            un=b[b.Treatment=='Untreated'].Value.values
            if len(un)<2: continue
            cl=clusters(un); med=np.array([np.median(c) for c in cl]); k=np.abs(np.log(tr.Value.values[:,None]/med[None])).argmin(1)
            for i,c in enumerate(cl):
                t=tr.Value.values[k==i]; 
                if len(t)<2 or len(c)<2: continue
                r=t.mean()/c.mean()
                if .7<r<2.5: cand.append((f,ap,tr.NumSprays.mean(),abs(med[i]-100)<1e-6,e=='YIELD_STD',len(t),100*(r-1),med[i]))
    Yl+=cand
Yl=pd.DataFrame(Yl,columns='Field app sprays pct std n gain base'.split())
agree=Yl.groupby(['Field','app']).gain.agg(['min','max','count']); show('yield_unit_check',dict(trials=Yl.Field.nunique(),programmes_with_2plus_units=int((agree['count']>1).sum()),median_disagreement_points=round(float((agree['max']-agree['min'])[agree['count']>1].median()),2),share_disagree_over_5=round(float(((agree['max']-agree['min'])[agree['count']>1]>5).mean()),3)))
Yb=Yl.sort_values(['pct','std','n'],ascending=False).groupby(['Field','app']).first().reset_index()
Y=Yb.groupby('Field').apply(lambda a:pd.Series(dict(gain=np.average(a.gain,weights=a.n),sprays=np.average(a.sprays,weights=a.n)))) ; print(Y.describe().round(2))
# %%
# disease: septoria and all foliar diseases, percent of leaf, by leaf layer
P=d[(d.EvaluationType=='INFECT')&d.PestCode.isin(['SEPTTR','PUCCST','PUCCRT','ERYSGT','PYRNTR','PUCCSI','ERYSGR','DRECSP','PUCCRE'])&d.SamplingUnit.str.match(r'^LEAF [1-5]$')&d.Value.between(0,100)].copy(); P['leaf']=P.SamplingUnit.str[-1].astype(int)
lv=P.groupby(['Field','Treatment','Daft','leaf','PestCode']).Value.mean().reset_index()
def dis(a,leaves,pest=None):
    a=a[a.leaf.isin(leaves)]; a=a[a.PestCode==pest] if pest else a; return a.groupby(['leaf','PestCode']).Value.mean().groupby('leaf').sum().clip(upper=100).mean() if len(a) else np.nan
rows=[]
meta=d.groupby('Field').agg(Country=('Country','first'),lat=('Latitude','first'),lon=('Longitude','first'),year=('year','first')); st=(d.Date-pd.to_timedelta(d.Daft,unit='D')).groupby(d.Field).agg(lambda s:s.mode().iloc[0])
gs=d[d.Daft.between(-5,5)].groupby('Field').GsFrom.median()
for f,a in lv.groupby('Field'):
    un,tr=a[a.Treatment=='Untreated'],a[a.Treatment=='Treated']; e=un[un.Daft.between(-30,3)]; l=un[un.Daft.between(28,45)]; lt=tr[tr.Daft.between(28,45)]
    if len(e): e=e[e.Daft==e.Daft.max()]
    rows.append(dict(Field=f,s_all=dis(e,[1,2,3,4,5]),s_top=dis(e,[1,2,3]),s_sept=dis(e,[1,2,3,4,5],'SEPTTR'),late_un=dis(l,[1,2,3]),late_tr=dis(lt,[1,2,3])))
D=pd.DataFrame(rows).set_index('Field').join(meta).join(st.rename('spray_date')).join(gs.rename('gs')).join(Y); D['avoided']=D.late_un-D.late_tr; D['doy']=pd.to_datetime(D.spray_date).dt.dayofyear; D['s_top']=D.s_top.fillna(D.s_all)
show('coverage',dict(fields=len(D),yield_and_early=int((D.gain.notna()&D.s_all.notna()).sum()),avoided_and_early=int((D.avoided.notna()&D.s_all.notna()).sum()),all_three=int((D.gain.notna()&D.s_all.notna()&D.avoided.notna()).sum()),years=D[D.gain.notna()&D.s_all.notna()].year.value_counts().sort_index().to_dict(),gain_quantiles=[round(float(x),1) for x in D.gain.quantile([.05,.25,.5,.75,.95])],early_severity_quantiles=[round(float(x),2) for x in D.s_all.quantile([.05,.25,.5,.75,.95])],late_untreated_median=round(float(D.late_un.median()),1),late_treated_median=round(float(D.late_tr.median()),1)))
from scipy.stats import spearmanr
def rho(a,b):
    q=D[[a,b]].dropna(); r=spearmanr(q[a],q[b]); bt=np.random.default_rng(0).integers(0,len(q),(2000,len(q))); v=[spearmanr(q[a].values[i],q[b].values[i])[0] for i in bt[:800]]; return dict(n=len(q),rho=round(float(r[0]),2),ci=[round(float(x),2) for x in np.nanpercentile(v,[2.5,97.5])])
show('rank_correlations',{'disease at spraying vs yield gain':rho('s_all','gain'),'disease at spraying (septoria) vs yield gain':rho('s_sept','gain'),'disease at spraying vs disease avoided 4-6 weeks later':rho('s_all','avoided'),'LATER disease, unsprayed vs yield gain':rho('late_un','gain'),'disease avoided vs yield gain':rho('avoided','gain')})
q=D.dropna(subset=['late_un','late_tr','s_top']); gr=(q.late_un-q.s_top); ok=gr>5; show('does_spraying_stop_growth',dict(trials=int(ok.sum()),median_share_of_growth_stopped=round(float((1-(q.late_tr-q.s_top)/gr)[ok].median()),2),quartiles=[round(float(x),2) for x in (1-(q.late_tr-q.s_top)/gr)[ok].quantile([.25,.75])]))
# %%
# weather at each trial: 30 days before spraying, and 21 days after (upper bound, not known in advance)
def wx(f):
    r=D.loc[f]; s=pd.Timestamp(r.spray_date)
    if FAKE: g=np.random.default_rng(abs(hash(f))%999); return f,list(g.normal(size=10))
    a,b=(s-pd.Timedelta(days=30)).strftime('%Y%m%d'),(s+pd.Timedelta(days=21)).strftime('%Y%m%d'); url=f'https://power.larc.nasa.gov/api/temporal/daily/point?parameters=T2M,RH2M,PRECTOTCORR&community=AG&longitude={r.lon}&latitude={r.lat}&start={a}&end={b}&format=JSON'
    for k in range(4):
        try:
            p=json.load(urllib.request.urlopen(url,timeout=90))['properties']['parameter']; w=pd.DataFrame(p); w.index=pd.to_datetime(w.index); w=w.replace(-999,np.nan); o=[]
            for z in(w[:s],w[s+pd.Timedelta(days=1):]): o+=[z.T2M.mean(),z.RH2M.mean(),z.PRECTOTCORR.sum(),(z.PRECTOTCORR>1).sum(),((z.PRECTOTCORR>1)&(z.T2M>8)).sum()]
            return f,o
        except Exception as e: time.sleep(3*(k+1))
    return f,[np.nan]*10
need=[f for f in D.index if D.s_all[f]==D.s_all[f] and (D.gain[f]==D.gain[f] or D.avoided[f]==D.avoided[f])]
with ThreadPoolExecutor(4) as ex: W=pd.DataFrame(dict(ex.map(wx,need)),index=[p+c for p in('pre_','post_') for c in('t','rh','rain','wetdays','warmwet')]).T
D=D.join(W); print('weather ok',D.loc[need].pre_t.notna().mean()); D.to_csv(f'{OUT}/p6_trials.csv')
# %%
D['l_all']=np.log1p(D.s_all); D['l_top']=np.log1p(D.s_top); base=['doy','gs']; dz=['l_all','l_top']; loc=['lat','lon']; pre=[c for c in W if c.startswith('pre_')]; post=[c for c in W if c.startswith('post_')]
SETS={'date':base,'date+disease':base+dz,'date+place':base+loc,'date+past_weather':base+pre,'date+disease+place+past_weather':base+dz+loc+pre,'date+disease+next_weather*':base+dz+post}
def run(target,levels,hold):
    q=D.dropna(subset=[target,'s_all','pre_t']).copy(); q['gs']=q.gs.fillna(q.gs.median()); y=q[target].values; g=q[hold].values; pred={k:np.zeros(len(q)) for k in SETS}; mean=np.zeros(len(q))
    for h in np.unique(g):
        tr,te=g!=h,g==h; mean[te]=y[tr].mean()
        for k,c in SETS.items(): pred[k][te]=make_pipeline(StandardScaler(),RidgeCV(np.logspace(-1,4,20))).fit(q[c].values[tr],y[tr]).predict(q[c].values[te])
    o=dict(n=len(q),groups=len(np.unique(g))); v=((y-mean)**2).mean(); o['r2_vs_training_mean']={k:round(float(1-((y-p)**2).mean()/v),3) for k,p in pred.items()}
    bo=np.random.default_rng(1).integers(0,len(q),(4000,len(q)))
    for c in levels:
        orc=np.minimum(c,y); L={'always':c-orc,'never':y-orc}; base_=np.zeros(len(q)); sev=np.zeros(len(q))
        for h in np.unique(g):
            tr,te=g!=h,g==h; opts={'always':L['always'],'never':L['never'],'date':np.where(pred['date']>c,c,y)-orc}
            base_[te]=opts[min(('always','never'),key=lambda k:opts[k][tr].mean())][te]
            ths=[-1,*np.quantile(q.s_all.values[tr],np.linspace(.05,.95,19)),1e9]; r=[np.where(q.s_all.values>t,c,y)-orc for t in ths]; sev[te]=r[int(np.argmin([x[tr].mean() for x in r]))][te]
        L['best_no_info']=base_; L['severity_threshold']=sev
        for k,p in pred.items(): L[k]=np.where(p>c,c,y)-orc
        def cut(a,b): return [round(float(100*(1-a.mean()/b.mean())),1),*[round(float(x),1) for x in np.nanpercentile(100*(1-a[bo].mean(1)/b[bo].mean(1)),[2.5,97.5])]]
        o[f'level_{c}']={k:([round(float(x.mean()),2)]+cut(x,L['best_no_info'])) for k,x in L.items()}; o[f'share_worth_{c}']=round(float((y>c).mean()),2)
    return o
ma=run('gain',(3,6,10),'year'); show('YIELD_years_out [avoidable loss in % yield, cut% vs best no-info rule, CI]',ma)
show('YIELD_countries_out',run('gain',(3,6,10),'Country')); show('DISEASE_AVOIDED_years_out',run('avoided',(5,10,20),'year')); show('DISEASE_AVOIDED_countries_out',run('avoided',(5,10,20),'Country'))
ver={}
for k in('severity_threshold','date+disease','date+place','date+past_weather','date+disease+place+past_weather','date+disease+next_weather*'): ver[k]=int(sum(ma[f'level_{c}'][k][1]>=10 and ma[f'level_{c}'][k][2]>0 for c in(3,6,10)))
show('VERDICT levels passed of 3 (need 2)',ver)
fig,ax=plt.subplots(1,2,figsize=(10,4))
for a,(x,l) in zip(ax,(('s_all','Disease at spraying time (% leaf area)'),('late_un','Disease 4-6 weeks later, unsprayed (%)'))): a.scatter(D[x],D.gain,s=18,alpha=.7); a.axhline(0,lw=.7,c='grey'); a.set_xlabel(l); a.set_ylabel('Yield gain from spraying (%)')
plt.tight_layout(); plt.savefig(f'{OUT}/nb06_fig.png',dpi=130); json.dump(REP,open(f'{OUT}/nb06_report.json','w'),indent=1,default=str); print('P6REPORT06 done',round(time.time()-t0),'s')
