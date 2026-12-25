# %% [markdown]
# # Paper 6 - Notebook 04: what if we wait?
# Decide today from today's photos; score by how much the disease really grew 7 or 10 days later on leaves NOT photographed.
# Spraying is assumed to stop a share e of future growth and to cure nothing. Main analysis: plots without fungicide only.
# Data: ETH wheat leaf sequences (Anderegg, CC BY 4.0). CPU only. All splits by plot.
# %%
import subprocess, sys, os, json, time, warnings
warnings.filterwarnings('ignore')
try: import pyreadr
except ImportError: subprocess.run([sys.executable,'-m','pip','install','-q','pyreadr'],check=True); import pyreadr
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, urllib.request
from sklearn.ensemble import HistGradientBoostingRegressor as GB
from sklearn.model_selection import GroupKFold
OUT=os.environ.get('P6_OUT','/kaggle/working'); FAKE=os.environ.get('P6_FAKE')
BASE='https://libdrive.ethz.ch/public.php/dav/files/Agn94FpGxtKyLkd/'
def get(p):
    if FAKE: return os.path.join(FAKE,os.path.basename(p))
    f=os.path.join(OUT,os.path.basename(p))
    if not os.path.exists(f):
        for k in range(5):
            try:
                with urllib.request.urlopen(BASE+p,timeout=120) as r: b=r.read()
                open(f,'wb').write(b); break
            except Exception as e:
                print('retry',k,e); time.sleep(5*(k+1))
        else: raise RuntimeError('download failed '+p)
    return f
# data_leaf.rds is byte-identical in dataset_2023 and dataset_2024 and holds both years: use it once
d=list(pyreadr.read_r(get('processed/res/dataset_2023/data_leaf.rds')).values())[0]
des=pd.read_csv(get('meta/experimental_design.csv'))
# %%
REP={}; t0=time.time(); J=int(os.environ.get('P6_J',20)); C=45.; NM=4
d['leaf_nr']=d.leaf_nr.astype(int); d['plot_UID']=d.plot_UID.astype(str); d['date']=pd.to_datetime(d.date.astype(str))
d['year']=np.where(d.plot_UID.str.startswith('ESWW007'),2023,2024); d['layer']=(d.leaf_nr>10).astype(int)
d=d.drop_duplicates(['leaf_UID','timestamp']).dropna(subset=['placl']); d['placl']=d.placl.clip(0,1)
g=d.sort_values('timestamp').groupby(['plot_UID','layer','date','leaf_UID']).last().reset_index().merge(des[['plot_UID','trt']].drop_duplicates('plot_UID'),on='plot_UID',how='left')
g['day']=(g.date-g.groupby(['year','layer']).date.transform('min')).dt.days; lg=lambda x:np.log((x+.002)/(1-x+.002))
def pairs(h,sprayed=False):
    """units: plot, layer, day t with leaves seen at t and again h days later (+-1)"""
    q=g if sprayed else g[~g.trt.astype(str).str.contains('F0I|FI2')|g.trt.isin(['0F0I','0FI1'])]; out=[]
    for (p,l),a in q.groupby(['plot_UID','layer']):
        W=a.pivot_table(index='day',columns='leaf_UID',values='placl'); dd=W.index.values
        for t in dd:
            c=dd[abs(dd-t-h)<=1]; b=dd[(dd<t)&(dd>=t-4)]
            if len(c)==0: continue
            t2=c[np.argmin(abs(c-t-h))]; now=W.loc[t]; fut=W.loc[t2]; pre=W.loc[b[-1]] if len(b) else now*np.nan; ok=now.notna().values
            v=np.c_[now.values,fut.values,pre.values][ok]
            if len(v)>=8 and (~np.isnan(v[:,1])).sum()>=8: out.append((p,int(a.year.iloc[0]),int(t),v))
    return out
def rows(U,seed=0):
    r=np.random.default_rng(seed); X=[];S=[];G=[];P=[];D=[];Y=[]
    for p,y,t,v in U:
        for j in range(J):
            o=r.permutation(len(v)); a,b=v[o[:NM]],v[o[NM:]]; b=b[~np.isnan(b[:,1])]
            if len(b)<4: continue
            X.append(a[:,0]); S.append(b[:,0].mean()); G.append((b[:,1]-b[:,0]).mean()); P.append(p); D.append(t); Y.append(y)
    return tuple(map(np.array,(X,S,G,P,D,Y)))
mk=lambda:GB(max_depth=3,max_iter=80,learning_rate=.08,min_samples_leaf=100,random_state=0)
def feats(X,D):
    L=lg(X); return [np.c_[D]]+[np.c_[D,L[:,:n].mean(1),L[:,:n].std(1),X[:,:n].mean(1),X[:,:n].max(1)] for n in range(1,NM+1)]
W_=lambda P:1/pd.Series(P).map(pd.Series(P).value_counts()).values
def fit(F,T,w,folds): return [[mk().fit(f[tr],T[tr],sample_weight=w[tr]).predict(f) for f in F] for tr,_ in folds]
def evaluate(X,S,T,P,D,folds,F,w,SHg,SHs,Ss,c):
    """T = growth that spraying would prevent. treat if K*T > C. Regret against knowing the future."""
    K=C/Ss; orc=np.minimum(C,K*T); I=np.arange(len(X)); L=lg(X); reg=lambda t,n:np.where(t,C,K*T)-orc+c*n
    A={k:np.full(len(X),np.nan) for k in('always','never','calendar','snapshot','snapshot_tuned','best_fixed','conf_tuned','cost_aware','photos')}
    avg=lambda r,tr:np.average(r[tr],weights=w[tr])
    for (tr,te),sg,ss in zip(folds,SHg,SHs):
        tt=[K*q>C for q in sg]; R=[reg(tt[n],n) for n in range(NM+1)]
        A['always'][te]=reg(np.ones(len(X),bool),0)[te]; A['never'][te]=reg(np.zeros(len(X),bool),0)[te]; A['calendar'][te]=R[0][te]
        sn=[reg(ss[n]>Ss,n) for n in range(NM+1)]; A['snapshot'][te]=sn[int(np.argmin([avg(r,tr) for r in sn]))][te]
        st_=[reg(ss[n]>th,n) for n in range(NM+1) for th in np.r_[0,np.geomspace(.002,.5,25),2]]; A['snapshot_tuned'][te]=st_[int(np.argmin([avg(r,tr) for r in st_]))][te]
        A['best_fixed'][te]=R[int(np.argmin([avg(r,tr) for r in R]))][te]
        best=None
        for th in(.005,.01,.02,.05,.1):
            lo=np.log(th/(1-th))
            for z in(.25,.5,1,1.645,2.5):
                nn=np.full(len(X),NM)
                for n in range(NM-1,1,-1): nn=np.where(np.abs(L[:,:n].mean(1)-lo)>z*L[:,:n].std(1,ddof=1)/np.sqrt(n),n,nn)
                r=reg(np.stack(tt)[nn,I],nn); m=avg(r,tr)
                if best is None or m<best[0]: best=(m,r)
        A['conf_tuned'][te]=best[1][te]
        V=R[NM].copy(); nn=np.full(len(X),NM)
        for n in range(NM-1,-1,-1):
            y=V+orc-c*n; Q=mk().fit(F[n][tr],y[tr],sample_weight=w[tr]).predict(F[n]); st=np.minimum(C,K*sg[n])<=Q; V=np.where(st,R[n],V); nn=np.where(st,n,nn)
        A['cost_aware'][te]=V[te]; A['photos'][te]=nn[te]
    ok=~np.isnan(A['cost_aware']); M=pd.DataFrame({k:pd.Series(v[ok]).groupby(P[ok]).mean() for k,v in A.items()}); bo=np.random.default_rng(1).integers(0,len(M),(2000,len(M))); o={k:round(float(M[k].mean()),2) for k in M}
    for b in('calendar','snapshot_tuned','best_fixed','conf_tuned'): o['save_vs_'+b]=[round(float(x),1) for x in(100*(1-M.cost_aware.mean()/M[b].mean()),*np.percentile(100*(1-M.cost_aware.values[bo].mean(1)/M[b].values[bo].mean(1)),[2.5,97.5]))]
    return o
def show(name,tab): REP[name]=tab; print('\n==',name,round(time.time()-t0),'s'); [print(k,v) for k,v in tab.items()]
GRID=[(s,c) for s in(.02,.05,.1) for c in(.1,.5,1.)]
print(g.drop_duplicates('plot_UID').trt.value_counts().to_dict())
# %%
# A how much does disease grow, and can today's photos predict it?
def study(h,e,sprayed,name,season=False,seed=0):
    U=pairs(h,sprayed); X,S,G,P,D,Y=rows(U,seed); w=W_(P); F=feats(X,D); T=e*G
    folds=[(np.where(Y==a)[0],np.where(Y==b)[0]) for a,b in((2023,2024),(2024,2023))] if season else list(GroupKFold(5,shuffle=True,random_state=seed).split(X,groups=P))
    sg=fit(F,T,w,folds); ss=fit(F,S,w,folds); r2={}
    for n in range(NM+1):
        o=np.full(len(X),np.nan)
        for (tr,te),q in zip(folds,sg): o[te]=q[n][te]
        r2[n]=round(float(1-np.average((T-o)**2,weights=w)/np.average((T-np.average(T,weights=w))**2,weights=w)),3)
    info=dict(units=len(U),plots=len(set(P)),growth_quantiles=[round(float(x),4) for x in np.quantile(G,[.05,.25,.5,.75,.95])],corr_now_growth=round(float(np.corrcoef(S,G)[0,1]),3),r2_growth_by_photos=r2,share_worth_spraying={str(s):round(float(np.average(T>s,weights=w)),3) for s in(.02,.05,.1)}); show(name+'_info',info)
    show(name,{f'{s}_{c}':evaluate(X,S,T,P,D,folds,F,w,sg,ss,s,c) for s,c in GRID})
for sd in range(3): study(7,.8,False,f'h7_unsprayed_s{sd}',seed=sd)
# %%
study(10,.8,False,'h10_unsprayed')
study(7,.5,False,'h7_weak_spray')
study(7,.8,True,'h7_all_plots')
study(7,.8,False,'h7_season_transfer',season=True)
# %%
# B does re-photographing the SAME leaf a few days apart help predict growth, compared with more leaves today?
U=pairs(7); r=np.random.default_rng(5); Z=[]
for p,y,t,v in U:
    k=np.where(~np.isnan(v[:,2]))[0]
    if len(k)<8: continue
    for j in range(J):
        o=r.permutation(k); a,b=v[o[:4]],v[o[4:]]; b=b[~np.isnan(b[:,1])]
        if len(b)<4: continue
        l,q=lg(a[:,0]),lg(a[:,2]); Z.append((p,(b[:,1]-b[:,0]).mean(),t,l[:2].mean(),a[:2,0].mean(),l.mean(),a[:,0].mean(),(l[:2]-q[:2]).mean(),(a[:2,0]-a[:2,2]).mean()))
Z=pd.DataFrame(Z,columns='P G t l2 x2 l4 x4 dl dx'.split()); w=W_(Z.P.values); sets={'two_leaves_today':['t','l2','x2'],'four_leaves_today':['t','l4','x4'],'two_leaves_two_visits':['t','l2','x2','dl','dx'],'day_only':['t']}; E={}
for k,c in sets.items():
    o=np.zeros(len(Z))
    for tr,te in GroupKFold(5,shuffle=True,random_state=0).split(Z,groups=Z.P): o[te]=mk().fit(Z[c].values[tr],Z.G.values[tr],sample_weight=w[tr]).predict(Z[c].values[te])
    E[k]=pd.Series(np.abs(o-Z.G.values)).groupby(Z.P.values).mean()
E=pd.DataFrame(E); bo=np.random.default_rng(1).integers(0,len(E),(2000,len(E))); tab={k:round(float(E[k].mean()),4) for k in E}
for k in('four_leaves_today','two_leaves_two_visits'): tab['error_cut_%_'+k]=[round(float(x),1) for x in(100*(1-E[k].mean()/E.two_leaves_today.mean()),*np.percentile(100*(1-E[k].values[bo].mean(1)/E.two_leaves_today.values[bo].mean(1)),[2.5,97.5]))]
tab['rows']=len(Z);tab['plots']=len(E); show('revisit',tab)
json.dump(REP,open(f'{OUT}/nb04_report.json','w'),indent=1,default=str); print('P6REPORT04 done',round(time.time()-t0),'s')
