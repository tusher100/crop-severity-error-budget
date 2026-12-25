# %% [markdown]
# # Paper 6 - Notebook 02: stress tests
# 1 held-out truth, 2 season transfer, 3 epidemic window only, 4 ablations, 5 same leaf versus new leaf, 6 plot-level calibration.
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
REP={}; t0=time.time(); J=int(os.environ.get('P6_J',20)); C=45.
d['leaf_nr']=d.leaf_nr.astype(int); d['plot_UID']=d.plot_UID.astype(str); d['date']=d.date.astype(str)
d['year']=np.where(d.plot_UID.str.startswith('ESWW007'),2023,2024); d['layer']=(d.leaf_nr>10).astype(int)
d=d.drop_duplicates(['leaf_UID','timestamp']).dropna(subset=['placl']); d['placl']=d.placl.clip(0,1)
g=d.sort_values('timestamp').groupby(['plot_UID','layer','date','leaf_UID']).last().reset_index()
g['unit']=g.plot_UID+'_'+g.layer.astype(str)+'_'+g.date; g['n_leaf']=g.groupby('unit').leaf_UID.transform('count'); u=g[g.n_leaf>=8].copy()
u['daymean']=u.groupby(['year','layer','date']).placl.transform('mean'); print('units',u.unit.nunique(),'plots',u.plot_UID.nunique())
lg=lambda x:np.log((x+.002)/(1-x+.002))
def rows(u,heldout,seed=0):
    rng=np.random.default_rng(seed); X=[];T=[];P=[];Y=[]
    for _,a in u.groupby('unit'):
        v=a.placl.values; N=4 if heldout else 8
        for j in range(J):
            o=rng.permutation(len(v)); X.append(v[o[:N]]); T.append(v[o[N:]].mean() if heldout else v.mean()); P.append(a.plot_UID.iloc[0]); Y.append(a.year.iloc[0])
    return tuple(map(np.array,(X,T,P,Y)))
mk=lambda s=0:GB(max_depth=3,max_iter=80,learning_rate=.08,min_samples_leaf=200,random_state=s)
def feats(X,kind='full'):
    L=lg(X); return [np.c_[L[:,:n].mean(1),X[:,:n].mean(1)] if kind=='mean_only' else np.c_[L[:,:n].mean(1),L[:,:n].std(1),X[:,:n].mean(1),X[:,:n].max(1)] for n in range(1,X.shape[1]+1)]
def fit(X,T,P,folds,kind='full'):
    F=feats(X,kind); w=1/pd.Series(P).map(pd.Series(P).value_counts()).values
    return F,w,[[np.full(len(X),np.average(T[tr],weights=w[tr]))]+[mk().fit(f[tr],T[tr],sample_weight=w[tr]).predict(f).clip(0,1) for f in F] for tr,_ in folds]
def policy(X,T,P,folds,fitd,Ss,c,full=False):
    F,w,SH=fitd; N=X.shape[1]; K=C/Ss; lo=np.log(Ss/(1-Ss)); orc=np.minimum(C,K*T); L=lg(X); I=np.arange(len(X)); res={k:np.full(len(X),np.nan) for k in('best_fixed','conf_tuned','cost_aware','photos','shat')}
    reg=lambda t,n:np.where(t,C,K*T)-orc+c*n
    for (tr,te),sh in zip(folds,SH):
        tt=[K*s>C for s in sh]; R=[reg(tt[n],n) for n in range(N+1)]
        b=int(np.argmin([np.average(r[tr],weights=w[tr]) for r in R])); res['best_fixed'][te]=R[b][te]
        def conf(z):
            nn=np.full(len(X),N)
            for n in range(N-1,1,-1): nn=np.where(np.abs(L[:,:n].mean(1)-lo)>z*L[:,:n].std(1,ddof=1)/np.sqrt(n),n,nn)
            return reg(np.stack(tt[1:])[nn-1,I],nn)
        cs=[conf(z) for z in(.25,.5,1,1.645,2.5,4)]; res['conf_tuned'][te]=cs[int(np.argmin([np.average(x[tr],weights=w[tr]) for x in cs]))][te]
        V=R[N].copy(); nn=np.full(len(X),N)
        for n in range(N-1,-1,-1):
            y=V+orc-c*n; Q=np.full(len(X),np.average(y[tr],weights=w[tr])) if n==0 else mk().fit(F[n-1][tr],y[tr],sample_weight=w[tr]).predict(F[n-1])
            st=np.minimum(C,K*sh[n])<=Q; V=np.where(st,R[n],V); nn=np.where(st,n,nn)
        res['cost_aware'][te]=V[te]; res['photos'][te]=nn[te]; res['shat'][te]=np.stack(sh)[nn,I][te]
    return res
def summ(res,P,ok=None):
    ok=~np.isnan(res['cost_aware']); M=pd.DataFrame({k:pd.Series(v[ok]).groupby(P[ok]).mean() for k,v in res.items()}); bo=np.random.default_rng(1).integers(0,len(M),(2000,len(M))); o={k:round(float(M[k].mean()),3) for k in('best_fixed','conf_tuned','cost_aware','photos')}
    for b in('best_fixed','conf_tuned'): o['save_vs_'+b]=[round(float(x),1) for x in(100*(1-M.cost_aware.mean()/M[b].mean()),*np.percentile(100*(1-M.cost_aware.values[bo].mean(1)/M[b].values[bo].mean(1)),[2.5,97.5]))]
    return o
GRID=[(s,c) for s in(.02,.05,.1) for c in(.1,.5,1.)]
def show(name,tab): REP[name]=tab; print('\n==',name,round(time.time()-t0),'s'); [print(k,v) for k,v in tab.items()]
gk=lambda X,P,s=0:list(GroupKFold(5,shuffle=True,random_state=s).split(X,groups=P))
# %%
# 1 truth measured on leaves the policy never saw (up to 4 photos), three seeds
tab={}
for seed in range(3):
    X,T,P,Y=rows(u,True,seed); fo=gk(X,P,seed); f=fit(X,T,P,fo)
    for s,c in GRID: tab[f'{s}_{c}_s{seed}']=summ(policy(X,T,P,fo,f,s,c),P)
show('heldout_truth',tab)
# %%
# 2 train on one season, test on the other
X,T,P,Y=rows(u,True); tab={}
for a,b in((2023,2024),(2024,2023)):
    fo=[(np.where(Y==a)[0],np.where(Y==b)[0])]; f=fit(X,T,P,fo)
    for s,c in GRID: tab[f'{a}to{b}_{s}_{c}']=summ(policy(X,T,P,fo,f,s,c),P)
show('season_transfer',tab)
# %%
# 3 only days when the disease is present (day mean severity at least 1%)
uw=u[u.daymean>=.01]; print('window units',uw.unit.nunique(),'plots',uw.plot_UID.nunique()); X,T,P,Y=rows(uw,True); fo=gk(X,P); f=fit(X,T,P,fo)
show('epidemic_window',{f'{s}_{c}':summ(policy(X,T,P,fo,f,s,c),P) for s,c in GRID})
# %%
# 4 ablation: ignore the spread between leaves; and same leaves with the number of photos chosen on average
f2=fit(X,T,P,fo,'mean_only'); show('ablation_no_spread',{f'{s}_{c}':summ(policy(X,T,P,fo,f2,s,c),P) for s,c in GRID})
# %%
# 5 second photo of the SAME leaf (next visit within 2 days) versus a photo of ANOTHER leaf
z=u.sort_values(['leaf_UID','date']).copy(); z['dt']=pd.to_datetime(z.date); z['nx']=z.groupby('leaf_UID').placl.shift(-1); z['gap']=(z.groupby('leaf_UID').dt.shift(-1)-z.dt).dt.days
rng=np.random.default_rng(3); E=[]
for _,a in z.groupby('unit'):
    v=a.placl.values; nx=np.where(a.gap.values<=2,a.nx.values,np.nan); n=len(v); ly=lg(v)
    for i in range(n):
        if np.isnan(nx[i]): continue
        o=rng.permutation([q for q in range(n) if q!=i]); t=lg(v[o[1:]].mean()); E.append((a.plot_UID.iloc[0],t,ly[i],(ly[i]+lg(nx[i]))/2,(ly[i]+ly[o[0]])/2))
E=pd.DataFrame(E,columns=['P','t','one','same','new']); r=np.zeros((len(E),3))
from sklearn.linear_model import LinearRegression as LR
for tr,te in GroupKFold(5).split(E,groups=E.P):
    for j,c in enumerate(('one','same','new')): r[te,j]=np.abs(LR().fit(E[[c]].values[tr],E.t.values[tr]).predict(E[[c]].values[te])-E.t.values[te])
m=pd.DataFrame(r,columns=['one','same','new']).groupby(E.P.values).mean(); bo=np.random.default_rng(1).integers(0,len(m),(2000,len(m)))
show('retake',{'mean_abs_error_logit':m.mean().round(3).to_dict(),'error_cut_same_%':[round(float(x),1) for x in(100*(1-m.same.mean()/m.one.mean()),*np.percentile(100*(1-m.same.values[bo].mean(1)/m.one.values[bo].mean(1)),[2.5,97.5]))],'error_cut_new_%':[round(float(x),1) for x in(100*(1-m.new.mean()/m.one.mean()),*np.percentile(100*(1-m.new.values[bo].mean(1)/m.one.values[bo].mean(1)),[2.5,97.5]))],'n':len(E)})
# %%
# 6 control missed treatments at 10% of severe cases: calibrate by plot versus by photo set
X,T,P,Y=rows(u,True); fo=gk(X,P); f=fit(X,T,P,fo); tab={}; lam=np.r_[0,np.geomspace(1e-4,.5,120)]
for s in(.02,.05):
    for c in(.5,):
        res=policy(X,T,P,fo,f,s,c); sv=T>s; miss=(res['shat'][:,None]<=lam)&sv[:,None]; ps=np.unique(P[sv]); A=np.stack([miss[(P==p)&sv].mean(0) for p in ps]); W=np.array([((P==p)&sv).sum() for p in ps]); al=.1
        rng=np.random.default_rng(0); O={k:[] for k in('uncalibrated','by_photo_set','by_plot')}
        for ncal in(20,len(ps)//2):
            O={k:[] for k in O}; TR={k:[] for k in O}
            for _ in range(1000):
                o=rng.permutation(len(ps)); ca,te=o[:ncal],o[ncal:]
                i1=np.searchsorted(-(((A[ca]*W[ca,None]).sum(0)/W[ca].sum())<=al).astype(int),0)-1; i2=np.searchsorted(-(((A[ca].sum(0)+1)/(ncal+1))<=al).astype(int),0)-1
                for k,i in(('uncalibrated',None),('by_photo_set',max(i1,0)),('by_plot',max(i2,0))):
                    rk=A[te][:,i].mean() if i is not None else np.mean([(res['shat'][(P==ps[q])&sv]<=s).mean() for q in te[:0]]+[A[te][:,np.argmin(abs(lam-s))].mean()]); O[k].append(rk); TR[k].append(lam[i] if i is not None else s)
            tab[f'{s}_ncal{ncal}_of{len(ps)}']={k:dict(mean_missed=round(float(np.mean(v)),3),share_splits_over_10=round(float(np.mean(np.array(v)>al)),3),threshold=round(float(np.median(TR[k])),4),treat_rate=round(float((res['shat']>np.median(TR[k])).mean()),3)) for k,v in O.items()}
show('calibration',tab)
json.dump(REP,open(f'{OUT}/nb02_report.json','w'),indent=1,default=str); print('P6REPORT02 done',round(time.time()-t0),'s')
