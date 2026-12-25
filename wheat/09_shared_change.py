# %% [markdown]
# # Paper 6 - Notebook 09: is disease growth shared by all plots, or different in each plot?
# Follows a maize result: there, nearly all 7-day change was shared by every plot of the field. Same split here for wheat.
# Fixed before running: 7 days +-1; growth = shared shift of a date + plot-level rest (sampling noise of leaves removed); compared with AI-model error. Shared shift is given as known, so this is the best case for a calendar. Second version: shift guessed from the other season.
# %%
import glob, os, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT=os.environ.get('P6_OUT','/kaggle/working'); IN=os.environ.get('P6_IN','/kaggle/input'); REP={}
f=glob.glob(f'{IN}/**/p6_photo_predictions.csv',recursive=True); print(f); d=pd.read_csv(f[0]); d=d.dropna(subset=['pred','placl']); d['y']=100*d.placl; d['p']=100*d.pred; d['date']=pd.to_datetime(d.date.astype(str))
def show(n,t): REP[n]=t; print('\n==',n); [print(k,v) for k,v in t.items()]
show('data',dict(photos=len(d),plots=d.plot_UID.nunique(),plot_days=d.unit.nunique(),leaf_model_mae=round(float((d.p-d.y).abs().mean()),2)))
# %%
# one row per plot-day; all parts are mean squared errors in (percentage points)^2 for the plot average
def parts(q,h=7):
    R=[]; q=q.assign(e=q.p-q.y)
    for (pl,l),a in q.groupby(['plot_UID','layer']):
        Y=a.pivot_table(index='date',columns='leaf_UID',values='y'); E=a.pivot_table(index='date',columns='leaf_UID',values='e'); dd=Y.index
        for t in dd:
            y,e=Y.loc[t].dropna(),E.loc[t].dropna(); n=len(y)
            if n<8: continue
            r=dict(plot=pl,sev=y.mean(),n=n,vs=y.var(ddof=1),ve=e.var(ddof=1),b2=e.mean()**2-e.var(ddof=1)/n,cov=np.cov(y,e)[0,1],g=np.nan,g2=np.nan,gv=np.nan,date=t,em=e.mean(),ev=e.var(ddof=1)/n)
            c=[u for u in dd if abs((u-t).days-h)<=1]
            if c:
                z=(Y.loc[min(c,key=lambda u:abs((u-t).days-h))]-Y.loc[t]).dropna()
                if len(z)>=8: r['g']=z.mean(); r['gv']=z.var(ddof=1)/len(z); r['g2']=z.mean()**2-z.var(ddof=1)/len(z)
            R.append(r)
    return pd.DataFrame(R)
Q=parts(d).reset_index(drop=True); Q['year']=Q.date.dt.year; G=Q.dropna(subset=['g']).copy(); G=G[G.groupby('date').g.transform('size')>=4].reset_index(drop=True)
def split(q):
    N=len(q); D=q.date.nunique(); w=lambda c:((q[c]-q.groupby('date')[c].transform('mean'))**2).sum()/max(N-D,1)
    my=q.groupby('year').g.mean(); o=q.year.map(lambda y:my.drop(y).mean() if len(my)>1 else np.nan)
    tot=(q.g**2-q.gv).mean(); pl=w('g')-q.gv.mean(); mod=(q.em**2-q.ev).mean(); mp=w('em')-q.ev.mean()
    r=dict(growth_all=tot,growth_plot_level=pl,growth_after_other_season_mean=((q.g-o)**2-q.gv).mean(),share_shared=100*(1-pl/tot),model_all=mod,model_plot_level=mp,leaf_model_var=q.ve.mean(),leaf_sampling_var=q.vs.mean())
    for k in(1,4,8):
        for nm,t in(('known_shift',pl),('no_shift_info',tot)):
            s_=q.vs.mean()/k; m_=max(q.ve.mean()/k+max(mp if nm=='known_shift' else mod,0)+2*q['cov'].mean()/k,-s_); T=s_+m_+max(t,0); r[f'{nm}_{k}ph_rmse']=T**.5; r[f'{nm}_{k}ph_growth_share']=100*max(t,0)/T; r[f'{nm}_{k}ph_cut_if_model_perfect']=100*(1-((s_+max(t,0))/T)**.5)
    return r
def bt(q,by,n=500):
    g=[x for _,x in q.groupby(by)]; r=np.random.default_rng(0); o=[]
    for _ in range(n):
        z=pd.concat([g[i] for i in r.integers(0,len(g),len(g))],ignore_index=True)
        try: o.append(split(z))
        except Exception: pass
    return pd.DataFrame(o)
def run(q,name):
    p=split(q); a,b=bt(q,'plot'),bt(q,'date'); show(name,dict(rows=len(q),plots=q['plot'].nunique(),dates=q.date.nunique(),**{k:dict(v=round(float(v),2),ci_plot=[round(float(x),2) for x in np.nanpercentile(a[k],[2.5,97.5])],ci_date=[round(float(x),2) for x in np.nanpercentile(b[k],[2.5,97.5])]) for k,v in p.items()}))
run(G,'SPLIT_all')
for y,q in G.groupby('year'): run(q.reset_index(drop=True),f'SPLIT_{y}')
run(G[G.sev>1].reset_index(drop=True),'SPLIT_severity_over_1')
print(G.groupby('date').agg(n=('g','size'),shift=('g','mean'),sd=('g','std'),sev=('sev','mean')).round(2).to_string())
G.to_csv(f'{OUT}/p6_growth_split.csv',index=False); json.dump(REP,open(f'{OUT}/nb09_report.json','w'),indent=1,default=str); print('P6REPORT09 done')
