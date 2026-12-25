# %% [markdown]
# # Paper 6 - Notebook 01: data audit and go/no-go
# Look again, treat or wait. Uses the published leaf measurements of the ETH wheat leaf sequences
# (Anderegg, ETH Zurich, CC BY 4.0, doi:10.3929/ethz-b-000739194). CPU only. Splits are always by plot.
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
print(d.shape); print(d.head(3).T); print(d[['plot_UID','leaf_UID','date','time']].describe(include='all'))
# %%
REP={}
d['leaf_nr']=d.leaf_nr.astype(int); d['plot_UID']=d.plot_UID.astype(str); d['date']=d.date.astype(str)
d['year']=np.where(d.plot_UID.str.startswith('ESWW007'),2023,2024); d['layer']=(d.leaf_nr>10).astype(int)
dup=d.duplicated(['leaf_UID','timestamp']).sum(); d=d.drop_duplicates(['leaf_UID','timestamp'])
d=d.dropna(subset=['placl']); d['placl']=d.placl.clip(0,1)
d=d.merge(des[['plot_UID','genotype_name','trt']].drop_duplicates('plot_UID'),on='plot_UID',how='left')
g=d.sort_values('timestamp').groupby(['plot_UID','layer','date','leaf_UID']).last().reset_index()
g['unit']=g.plot_UID+'_'+g.layer.astype(str)+'_'+g.date; g['n_leaf']=g.groupby('unit').leaf_UID.transform('count')
u=g[g.n_leaf>=8].copy(); S=u.groupby('unit').placl.mean()
REP['audit']=dict(rows=len(d),dups=int(dup),plots=d.plot_UID.nunique(),leaves=d.leaf_UID.nunique(),
  leaves_per_plot_min=int(d.groupby('plot_UID').leaf_UID.nunique().min()),snapshots_ge8=u.unit.nunique(),plots_used=u.plot_UID.nunique(),
  snapshots_all=g.unit.nunique(),placl_quantiles=[round(float(x),4) for x in d.placl.quantile([.05,.25,.5,.75,.95])],
  plot_sev_quantiles=[round(float(x),4) for x in S.quantile([.05,.25,.5,.75,.95])],
  share_plots_above={str(t):round(float((S>t).mean()),3) for t in(.02,.05,.1,.2)},treatments=d.drop_duplicates('plot_UID').trt.value_counts().to_dict())
print(json.dumps(REP['audit'],indent=1)); assert REP['audit']['plots_used']>=60, 'GATE 1 FAILED: fewer than 60 plots'
# %% [markdown]
# ## How much does another photo add? Same leaf again versus another leaf
# %%
lg=lambda x:np.log((x+.002)/(1-x+.002)); d['y']=lg(d.placl)
u['y']=lg(u.placl); u['r']=u.y-u.groupby('unit').y.transform('mean')
k=u.groupby('unit').y.agg(['mean','var','count']); w=k['var'].mean()
# remove the season trend so that the plot share is not just time
u['day']=pd.to_datetime(u.date).dt.dayofyear; day=u.drop_duplicates('unit').set_index('unit').loc[k.index]
trend=k['mean'].groupby([day.year,day.layer,day.date]).transform('mean'); between=max((k['mean']-trend).var()-w/k['count'].mean(),0)
s=u.sort_values(['leaf_UID','date']); s['r2']=s.groupby('leaf_UID').r.shift(-1); s['gap']=(pd.to_datetime(s.groupby('leaf_UID').date.shift(-1))-pd.to_datetime(s.date)).dt.days
q=s[(s.gap<=2)].dropna(subset=['r2']); same=float(np.corrcoef(q.r,q.r2)[0,1])
REP['variance']=dict(between_plot=round(float(between),3),within_plot=round(float(w),3),icc_same_day=round(float(between/(between+w)),3),
  same_leaf_corr_1to2_days=round(same,3),n_eff_of_5_same_leaf=round(5/(1+4*same),2)); print(REP['variance'])
# %% [markdown]
# ## Go/no-go: does a cost-aware stopping rule beat the best fixed number of leaves?
# %%
rng=np.random.default_rng(0); N=8; J=int(os.environ.get('P6_J',20)); X=[];T=[];P=[];U=[]; ys=[]
for name,a in u.groupby('unit'):
    v=a.placl.values; m=v.mean()
    for j in range(J):
        X.append(v[rng.permutation(len(v))[:N]]); T.append(m); P.append(a.plot_UID.iloc[0]); U.append(name)
X=np.array(X);T=np.array(T);P=np.array(P);U=np.array(U); L=lg(X); print('rows',X.shape)
F=[np.c_[L[:,:n].mean(1),L[:,:n].std(1),X[:,:n].mean(1),X[:,:n].max(1)] for n in range(1,N+1)]
mk=lambda:GB(max_depth=3,max_iter=80,learning_rate=.08,min_samples_leaf=200,random_state=0)
wt=1/pd.Series(P).map(pd.Series(P).value_counts()).values; folds=list(GroupKFold(5).split(X,groups=P))
shat=[]  # predicted plot severity after n photos: per fold, for every row
for tr,te in folds:
    shat.append([np.full(len(X),np.average(T[tr],weights=wt[tr]))]+[mk().fit(F[n],T,sample_weight=np.where(np.isin(np.arange(len(X)),tr),wt,0)).predict(F[n]).clip(0,1) if False else mk().fit(F[n][tr],T[tr],sample_weight=wt[tr]).predict(F[n]).clip(0,1) for n in range(N)])
def run(C,Ss,c):
    K=C/Ss; orc=np.minimum(C,K*T); r={}; reg=lambda treat,n:np.where(treat,C,K*T)-orc+c*n
    A={k:np.zeros(len(X)) for k in['always','never','best_fixed','conf90_iid','conf_tuned','cost_aware']}; nph={k:np.zeros(len(X)) for k in A}; ws={k:np.zeros(len(X)) for k in A}
    fx=np.zeros((N+1,len(X)))
    lo=np.log(Ss/(1-Ss))
    for (tr,te),sh in zip(folds,shat):
        treat=[K*s>C for s in sh]; R=[reg(treat[n],n) for n in range(N+1)]
        for n in range(N+1): fx[n,te]=R[n][te]
        b=int(np.argmin([np.average(R[n][tr],weights=wt[tr]) for n in range(N+1)]))
        def put(k,rr,tt,nn): A[k][te]=rr[te];nph[k][te]=nn[te];ws[k][te]=(tt!=(T>Ss))[te]
        put('best_fixed',R[b],treat[b],np.full(len(X),b))
        put('always',reg(np.ones(len(X),bool),0),np.ones(len(X),bool),np.zeros(len(X))); put('never',reg(np.zeros(len(X),bool),0),np.zeros(len(X),bool),np.zeros(len(X)))
        def conf(z):
            nn=np.full(len(X),N)
            for n in range(N-1,1,-1):
                m,sd=F[n-1][:,0],L[:,:n].std(1,ddof=1); nn=np.where(np.abs(m-lo)>z*sd/np.sqrt(n),n,nn)
            tt=np.stack(treat[1:])[nn-1,np.arange(len(X))]; return reg(tt,nn),tt,nn
        put('conf90_iid',*conf(1.645)); zs=[.25,.5,1,1.645,2.5,4]; z=zs[int(np.argmin([np.average(conf(z)[0][tr],weights=wt[tr]) for z in zs]))]; put('conf_tuned',*conf(z))
        V=R[N].copy();tt=treat[N].copy();nn=np.full(len(X),N)  # backward induction, fitted on training plots only
        for n in range(N-1,-1,-1):
            stopc=np.minimum(C,K*sh[n])
            y=V+orc-c*n          # future cost from here if we continue
            Q=np.full(len(X),np.average(y[tr],weights=wt[tr])) if n==0 else mk().fit(F[n-1][tr],y[tr],sample_weight=wt[tr]).predict(F[n-1])
            st=stopc<=Q; V=np.where(st,R[n],V); tt=np.where(st,treat[n],tt); nn=np.where(st,n,nn)
        put('cost_aware',V,tt,nn)
    pp=lambda a:pd.Series(a).groupby(P).mean(); tab=pd.DataFrame({'regret':{k:pp(v).mean() for k,v in A.items()},'photos':{k:pp(v).mean() for k,v in nph.items()},'wrong':{k:pp(v).mean() for k,v in ws.items()}})
    M=pd.DataFrame({k:pp(v) for k,v in A.items()}); bo=np.random.default_rng(1).integers(0,len(M),(2000,len(M))); ci={}
    for bname in['best_fixed','conf_tuned']:
        a,b_=M.cost_aware.values[bo].mean(1),M[bname].values[bo].mean(1); ci[bname]=[round(float(x),1) for x in[100*(1-M.cost_aware.mean()/M[bname].mean()),*np.percentile(100*(1-a/b_),[2.5,97.5])]]
    return tab,ci,[pp(f).mean() for f in fx]
rows=[]
for Ss in(.05,.1,.2):
    for c in(.1,.5,1.):
        t,ci,fx=run(45.,Ss,c); print(f'\nbreak-even severity {Ss:.0%}, photo cost GBP {c}'); print(t.round(3).to_string()); print('fixed 0..8 regret',np.round(fx,2)); print('saving % [95% CI by plot]',ci)
        rows.append(dict(Ss=Ss,c=c,**{f'{k}_{m}':t.loc[k,m] for k in t.index for m in t.columns},save_fixed=ci['best_fixed'],save_conf=ci['conf_tuned']))
res=pd.DataFrame(rows); res.to_csv(f'{OUT}/nb01_results.csv',index=False)
ok=[(r['save_fixed'][0]>=10 and r['save_fixed'][1]>0) for r in rows]
REP['gate']=dict(gate1_plots=REP['audit']['plots_used']>=60,scenarios_pass=int(sum(ok)),of=len(ok),savings=[[r['Ss'],r['c'],r['save_fixed'],r['save_conf']] for r in rows])
json.dump(REP,open(f'{OUT}/nb01_report.json','w'),indent=1,default=str); u.to_csv(f'{OUT}/p6_units.csv',index=False)
fig,ax=plt.subplots(1,3,figsize=(13,3.8),sharey=False)
for a,Ss in zip(ax,(.05,.1,.2)):
    z=res[res.Ss==Ss]; i=np.arange(len(z))
    for j,(k,l) in enumerate([('best_fixed','best fixed number'),('conf_tuned','tuned confidence rule'),('cost_aware','cost-aware')]): a.bar(i+(j-1)*.27,z[k+'_regret'],.25,label=l)
    a.set_xticks(i);a.set_xticklabels([f'{c}' for c in z.c]);a.set_title(f'Break-even severity {Ss:.0%}');a.set_xlabel('Cost per photo (GBP)')
ax[0].set_ylabel('Avoidable cost (GBP/ha)');ax[0].legend(frameon=False,fontsize=8);plt.tight_layout();plt.savefig(f'{OUT}/nb01_fig.png',dpi=130)
print('P6REPORT',json.dumps(REP,default=str))
