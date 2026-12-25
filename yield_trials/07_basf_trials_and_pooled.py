# %% [markdown]
# # Paper 6 - Notebook 07: confirmation on trials from a different company
# Fixed before seeing results. Primary data: BASF European wheat trials 2017-2019 (Holst, CC BY 4.0, doi:10.5281/zenodo.6521175), one spray, not used before.
# Same definitions as notebook 06. early = disease in unsprayed plots at spraying time (leaves 1-5); late = unsprayed plots 28-45 days later (leaves 1-3).
# Primary test: Spearman(late, yield gain) minus Spearman(early, yield gain) on the SAME trials; confirmed if the 95% CI is above zero.
# Secondary: same test on Corteva trials; both pooled; correlation by day; effect of measurement error; rule trained on Corteva, tested on BASF.
# Apple scab and grape mildew trials are left out because they hold no yield.
# %%
import os, json, time, warnings, urllib.request; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from concurrent.futures import ThreadPoolExecutor
OUT=os.environ.get('P6_OUT','/kaggle/working'); FAKE=os.environ.get('P6_FAKE6'); FAKEB=os.environ.get('P6_FAKEB'); REP={}; t0=time.time()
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
0 and show('rank_correlations',{'disease at spraying vs yield gain':rho('s_all','gain'),'disease at spraying (septoria) vs yield gain':rho('s_sept','gain'),'disease at spraying vs disease avoided 4-6 weeks later':rho('s_all','avoided'),'LATER disease, unsprayed vs yield gain':rho('late_un','gain'),'disease avoided vs yield gain':rho('avoided','gain')})
q=D.dropna(subset=['late_un','late_tr','s_top']); gr=(q.late_un-q.s_top); ok=gr>5; show('does_spraying_stop_growth',dict(trials=int(ok.sum()),median_share_of_growth_stopped=round(float((1-(q.late_tr-q.s_top)/gr)[ok].median()),2),quartiles=[round(float(x),2) for x in (1-(q.late_tr-q.s_top)/gr)[ok].quantile([.25,.75])]))
# %%
C_=D.copy(); C_['src']='Corteva'
if not FAKEB:
    rq=urllib.request.Request('https://zenodo.org/records/6521175/files/basf-wheat-diseases.txt?download=1',headers={'User-Agent':'Mozilla/5.0 research'}); open(f'{OUT}/basf.txt','wb').write(urllib.request.urlopen(rq,timeout=180).read())
b=pd.read_csv(FAKEB or f'{OUT}/basf.txt',sep='\t',dtype=str,keep_default_na=False)
for c in('Value','Daft','Latitude','Longitude'): b[c]=pd.to_numeric(b[c],errors='coerce')
b=b.dropna(subset=['Value','Daft']); b['leaf']=pd.to_numeric(b.PlantPart.str.extract(r'^LEAF, (\d)')[0],errors='coerce'); b['Treatment']=np.where(b.Treatment=='Untreated','Untreated','Treated')
yb=b[(b.Parameter=='ERTRNE')&(b.Method=='MCALCR')].groupby(['TrialId','Treatment']).Value.mean().unstack(); yb['gain']=100*(yb.Treated/yb.Untreated-1)
pest=['SEPTTR','PUCCST','PUCCRT','ERYSGT','PYRNTR','PUCCSI','ERYSGR','DRECSP','PUCCRE','ERYSGA']
bl=b[(b.Parameter=='INFECT')&(b.Clarifier!='CROP INJURY')&b.Organism.isin(pest)&b.leaf.between(1,5)&b.Value.between(0,100)].rename(columns={'TrialId':'Field','Organism':'PestCode'}).groupby(['Field','Treatment','Daft','leaf','PestCode']).Value.mean().reset_index()
def table(lv):
    r=[]
    for f,a in lv.groupby('Field'):
        un,tr=a[a.Treatment=='Untreated'],a[a.Treatment=='Treated']; e=un[un.Daft.between(-30,3)]; e=e[e.Daft==e.Daft.max()] if len(e) else e; l=un[un.Daft.between(28,45)]; t=tr[tr.Daft.between(28,45)]
        r.append(dict(Field=f,s_all=dis(e,[1,2,3,4,5]),late_un=dis(l,[1,2,3]),late_tr=dis(t,[1,2,3])))
    return pd.DataFrame(r).set_index('Field')
m=b.groupby('TrialId').agg(Country=('Country','first'),lat=('Latitude','first'),lon=('Longitude','first'),Date=('Date','min')); B_=table(bl).join(yb.gain).join(m); B_['src']='BASF'; B_['year']=B_.Date.str[:4].astype(int); B_['site']=B_.year.astype(str)+'_'+B_.lat.astype(str)+'_'+B_.lon.astype(str); C_['site']=C_.year.astype(str)+'_'+C_.lat.astype(str)+'_'+C_.lon.astype(str)
B_.to_csv(f'{OUT}/basf_trials.csv'); C_.to_csv(f'{OUT}/corteva_trials.csv')
show('BASF_coverage',dict(trials=len(B_),with_yield=int(B_.gain.notna().sum()),same_trials=int(B_[['s_all','late_un','gain']].notna().all(axis=1).sum()),sites=B_.site.nunique(),years=B_.year.value_counts().sort_index().to_dict(),gain_quantiles=[round(float(x),1) for x in B_.gain.quantile([.05,.25,.5,.75,.95])],early=[round(float(x),1) for x in B_.s_all.quantile([.05,.25,.5,.75,.95])],late=[round(float(x),1) for x in B_.late_un.quantile([.05,.25,.5,.75,.95])]))
# %%
sp=lambda a,b_:spearmanr(a,b_)[0]
def boot(qs,fn,n=5000):
    r=np.random.default_rng(0); o=[]
    G=[[g for _,g in q.groupby('site')] for q in qs]
    for _ in range(n): o.append(fn([pd.concat([g[i] for i in r.integers(0,len(g),len(g))]) for g in G]))
    return np.array(o)
def test(qs,name):
    qs=[q.dropna(subset=['s_all','late_un','gain']) for q in qs]; w=np.array([len(q)-3 for q in qs],float); w/=w.sum()
    fn=lambda Q:[sum(a*sp(q.s_all,q.gain) for a,q in zip(w,Q)),sum(a*sp(q.late_un,q.gain) for a,q in zip(w,Q)),sum(a*sp(q.s_all,q.late_un) for a,q in zip(w,Q))]
    p=fn(qs); bt=np.array(boot(qs,fn,2000)); dl=bt[:,1]-bt[:,0]; ci=lambda v:[round(float(x),2) for x in np.nanpercentile(v,[2.5,97.5])]
    show(name,dict(n=[len(q) for q in qs],early_vs_gain=[round(p[0],2),ci(bt[:,0])],late_vs_gain=[round(p[1],2),ci(bt[:,1])],early_vs_late=[round(p[2],2),ci(bt[:,2])],DIFFERENCE=[round(p[1]-p[0],2),ci(dl)],CONFIRMED=bool(np.nanpercentile(dl,2.5)>0)))
test([B_],'PRIMARY_BASF'); test([C_],'Corteva_same_trials'); test([B_,C_],'POOLED')
# %%
# how the link with yield gain changes with the day the unsprayed crop is scored
def curve(lv,gain):
    o={}
    for a,z in((-5,3),(7,14),(15,21),(22,28),(29,35),(36,45),(46,60)):
        q=lv[(lv.Treatment=='Untreated')&lv.Daft.between(a,z)]; x=pd.Series({f:dis(g,[1,2,3,4,5]) for f,g in q.groupby('Field')},dtype=float); j=pd.concat([x,gain],axis=1,keys=['x','g']).dropna()
        if len(j)<15: continue
        r=np.random.default_rng(0); v=[sp(j.x.values[i],j.g.values[i]) for i in r.integers(0,len(j),(1000,len(j)))]; o[f'{a}..{z}']=[len(j),round(float(sp(j.x,j.g)),2),*[round(float(x_),2) for x_ in np.nanpercentile(v,[2.5,97.5])]]
    return o
cb=curve(bl,B_.gain); cc=curve(lv,C_.gain); show('curve_BASF [n, rho, CI]',cb); show('curve_Corteva [n, rho, CI]',cc)
# %%
# would a more accurate severity model help? add measurement error to the disease seen at spraying time
def noise(q):
    q=q.dropna(subset=['s_all','gain']); r=np.random.default_rng(0); o={}
    for mae in(0,.7,2,5,10): o[f'error_{mae}_points']=round(float(np.mean([sp(np.clip(q.s_all+r.normal(0,mae*1.2533,len(q)),0,100) if mae else q.s_all,q.gain) for _ in range(500 if mae else 1)])),3)
    return o
show('measurement_error_BASF',noise(B_)); show('measurement_error_Corteva',noise(C_))
# %%
# external test: rules learned on Corteva, applied unchanged to BASF. Loss in % yield against knowing the real gain
q=B_.dropna(subset=['s_all','gain']); tr=C_.dropna(subset=['s_all','gain']); tab={}; bo=np.random.default_rng(1).integers(0,len(q),(4000,len(q)))
mdl=np.polyfit(np.log1p(tr.s_all),tr.gain,1); tab['r2_external']=round(float(1-((q.gain-np.polyval(mdl,np.log1p(q.s_all)))**2).sum()/((q.gain-q.gain.mean())**2).sum()),3)
for c in(3,6,10,15):
    L=lambda t,g:np.where(np.asarray(t),c,np.asarray(g))-np.minimum(c,np.asarray(g)); ths=[-1,*np.quantile(tr.s_all,np.linspace(.05,.95,19)),1e9]; th=ths[int(np.argmin([L(tr.s_all>t,tr.gain).mean() for t in ths]))]
    a,n=L(np.ones(len(q),bool),q.gain),L(np.zeros(len(q),bool),q.gain); s_=L(q.s_all>th,q.gain); p_=L(np.polyval(mdl,np.log1p(q.s_all))>c,q.gain); best=a if L(np.ones(len(tr),bool),tr.gain).mean()<=L(np.zeros(len(tr),bool),tr.gain).mean() else n
    cut=lambda x:[round(float(100*(1-x.mean()/best.mean())),1),*[round(float(v),1) for v in np.nanpercentile(100*(1-x[bo].mean(1)/best[bo].mean(1)),[2.5,97.5])]]
    tab[f'break_even_{c}']=dict(share_worth=round(float((q.gain>c).mean()),2),always=round(float(a.mean()),2),never=round(float(n.mean()),2),severity_rule=[round(float(s_.mean()),2),cut(s_)],model_rule=[round(float(p_.mean()),2),cut(p_)])
show('external_rule_test',tab)
fig,ax=plt.subplots(1,2,figsize=(10.5,4)); 
for o,l,k in((cb,'BASF','tab:blue'),(cc,'Corteva','tab:orange')):
    x=[np.mean([float(v) for v in i.split('..')]) for i in o]; y=np.array([v[1] for v in o.values()]); e=np.array([[v[1]-v[2],v[3]-v[1]] for v in o.values()]).T; ax[0].errorbar(x,y,yerr=e,marker='o',capsize=3,label=l,color=k)
ax[0].axhline(0,c='grey',lw=.7); ax[0].set_xlabel('Days after spraying time when the unsprayed crop is scored'); ax[0].set_ylabel('Rank correlation with yield gain'); ax[0].legend(frameon=False)
for q_,l,k in((B_,'BASF','tab:blue'),(C_,'Corteva','tab:orange')): ax[1].scatter(q_.s_all,q_.gain,s=16,alpha=.7,label=l,color=k)
ax[1].set_xlabel('Disease at spraying time (% leaf area)'); ax[1].set_ylabel('Yield gain from spraying (%)'); plt.tight_layout(); plt.savefig(f'{OUT}/nb07_fig.png',dpi=150)
json.dump(REP,open(f'{OUT}/nb07_report.json','w'),indent=1,default=str); print('P6REPORT07 done',round(time.time()-t0),'s')
