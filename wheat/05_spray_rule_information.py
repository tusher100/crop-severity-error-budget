# %% [markdown]
# # Paper 6 - Notebook 05: which information predicts disease growth?
# Compares day of season, photos, cultivar, past weather and (as an upper bound) the real weather of the next days.
# Pass mark, fixed before running: a source is useful if it cuts avoidable cost by 10% or more over day + 4 photos, 95% CI above zero,
# in at least 2 of 3 break-even levels with plots held out, AND is not worse when a whole season is held out.
# Data: ETH wheat leaf sequences (Anderegg, CC BY 4.0). CPU only.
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
            if len(v)>=8 and (~np.isnan(v[:,1])).sum()>=8: out.append((p,int(a.year.iloc[0]),int(t),v,a.date[a.day==t].iloc[0]))
    return out
def rows(U,seed=0):
    r=np.random.default_rng(seed); X=[];S=[];G=[];P=[];D=[];Y=[];DT=[]
    for p,y,t,v,dt_ in U:
        for j in range(J):
            o=r.permutation(len(v)); a,b=v[o[:NM]],v[o[NM:]]; b=b[~np.isnan(b[:,1])]
            if len(b)<4: continue
            X.append(a[:,0]); S.append(b[:,0].mean()); G.append((b[:,1]-b[:,0]).mean()); P.append(p); D.append(t); Y.append(y); DT.append(dt_)
    return tuple(map(np.array,(X,S,G,P,D,Y,DT)))
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
if FAKE:
    ts=pd.date_range('2023-05-01','2024-07-20',freq='h'); wx=pd.DataFrame(dict(timestamp=[str(q).replace(' 00:00:00','') for q in ts],mean_tmp=15+5*np.sin(np.arange(len(ts))/200),mean_rh=75+15*np.cos(np.arange(len(ts))/90)))
else: wx=pd.read_csv(get('meta/weather_covariates.csv'))
wx['timestamp']=pd.to_datetime(wx.timestamp.astype(str),format='ISO8601'); wx=wx.set_index('timestamp').sort_index(); print('weather missing',wx.isna().mean().round(3).to_dict())
gen=des.drop_duplicates('plot_UID').set_index('plot_UID').genotype_name.astype(str).to_dict()
def wfeat(dt,a,b):
    q=wx.loc[dt+pd.Timedelta(days=a):dt+pd.Timedelta(days=b)]; return [q.mean_tmp.mean(),q.mean_rh.mean(),(q.mean_rh>90).mean(),((q.mean_rh>90)&(q.mean_tmp>10)).mean()]
def show(name,tab): REP[name]=tab; print('\n==',name,round(time.time()-t0),'s'); [print(k,v) for k,v in tab.items()]
SETS={'day':'d','photos1':'d1','photos4':'d4','cultivar':'dc','past_weather':'dp','photos4+cultivar':'d4c','photos4+past':'d4p','photos4+cultivar+past':'d4cp','photos4+next_weather*':'d4n','all*':'d4cpn'}
def study(name,h=7,e=.8,sprayed=False,mode='plot',model='ridge'):
    X,S,G,P,D,Y,DT=rows(pairs(h,sprayed)); T=e*G; L=lg(X); w=1/pd.Series(P).map(pd.Series(P).value_counts()).values; cv=np.array([gen.get(p,'?') for p in P])
    ud=pd.unique(DT); pw={q:wfeat(pd.Timestamp(q),-7,0)+wfeat(pd.Timestamp(q),-21,-7) for q in ud}; nw={q:wfeat(pd.Timestamp(q),0,h) for q in ud}
    B={'d':np.c_[D,D**2/10.],'1':np.c_[L[:,:1],X[:,:1]],'4':np.c_[L.mean(1),X.mean(1),L.std(1),X.max(1)],'p':np.array([pw[q] for q in DT]),'n':np.array([nw[q] for q in DT])}
    if mode=='season': folds=[(np.where(Y!=y)[0],np.where(Y==y)[0]) for y in(2023,2024)]
    elif mode=='dates': gd=[f'{y}_{t//4}' for y,t in zip(Y,D)]; print('date blocks',len(set(gd))); folds=list(GroupKFold(min(5,len(set(gd)))).split(X,groups=gd))
    else: folds=list(GroupKFold(5,shuffle=True,random_state=0).split(X,groups=P))
    pred={k:np.zeros(len(X)) for k in SETS}
    for tr,te in folds:
        dm=RidgeCV(np.logspace(-2,3,12)).fit(B['d'][tr],T[tr],sample_weight=w[tr]); r=T-dm.predict(B['d'])
        def enc(ix,loo):   # shrunken cultivar effect from training plots only; own plot left out for training rows
            pr=pd.DataFrame(dict(c=cv[tr],p=P[tr],r=r[tr])).groupby(['c','p']).r.mean().reset_index(); o=np.zeros(len(ix)); ca={}
            for i,q in enumerate(ix):
                key=(cv[q],P[q] if loo else None)
                if key not in ca: z=pr[(pr.c==key[0])&(pr.p!=key[1])].r; ca[key]=z.sum()/(len(z)+2)
                o[i]=ca[key]
            return o
        c=np.zeros((len(X),1)); c[tr,0]=enc(tr,True); c[te,0]=enc(te,False)
        for k,f in SETS.items():
            M=np.hstack([c if q=='c' else B[q] for q in f]); m=make_pipeline(StandardScaler(),RidgeCV(np.logspace(-1,5,20))) if model=='ridge' else GB(max_depth=3,max_iter=60,learning_rate=.08,min_samples_leaf=150,random_state=0)
            m.fit(M[tr],T[tr],**({'ridgecv__sample_weight':w[tr]} if model=='ridge' else {'sample_weight':w[tr]})); pred[k][te]=m.predict(M[te])
    tab={}; bo=np.random.default_rng(1).integers(0,len(set(P)),(2000,len(set(P)))); v=np.average((T-np.average(T,weights=w))**2,weights=w)
    for k in SETS: tab['r2_'+k]=round(float(1-np.average((T-pred[k])**2,weights=w)/v),3)
    for Ss in(.02,.05,.1):
        K=C/Ss; orc=np.minimum(C,K*T); R=pd.DataFrame({k:pd.Series(np.where(K*pred[k]>C,C,K*T)-orc).groupby(P).mean() for k in SETS}); o={}
        for k in SETS:
            b=R['photos4']; q=100*(1-R[k].values[bo].mean(1)/b.values[bo].mean(1)); o[k]=[round(float(R[k].mean()),2),*[round(float(x),1) for x in(100*(1-R[k].mean()/b.mean()),*np.percentile(q,[2.5,97.5]))]]
        o['always']=round(float(pd.Series(C-orc).groupby(P).mean().mean()),2); o['never']=round(float(pd.Series(K*T-orc).groupby(P).mean().mean()),2); tab[f'cost_{Ss} [avoidable, cut% vs photos4, CI]']=o
    tab['units_plots']=[len(X)//J,len(set(P))]; show(name,tab); return tab
main=study('main_plots_out'); sea=study('season_out',mode='season'); study('dates_out',mode='dates')
gb=study('gb_plots_out',model='gb'); study('gb_season_out',mode='season',model='gb'); study('h10_plots_out',h=10); study('h10_season_out',h=10,mode='season'); study('all_plots_out',sprayed=True); study('all_plots_season_out',sprayed=True,mode='season')
# %%
keys=[k for k in main if k.startswith('cost')]; ver={}
for k in SETS:
    if k in('day','photos1','photos4'): continue
    n=sum(main[q][k][1]>=10 and main[q][k][2]>0 for q in keys); m=sum(sea[q][k][1]<0 for q in keys); ver[k]=dict(levels_passed=int(n),levels_worse_when_season_held_out=int(m),PASS=bool(n>=2 and m==0))
show('VERDICT',ver); json.dump(REP,open(f'{OUT}/nb05_report.json','w'),indent=1,default=str); print('P6REPORT05 done',round(time.time()-t0),'s')
