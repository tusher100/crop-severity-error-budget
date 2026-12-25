# %% [markdown]
# # Paper 6 - Notebook 08: error budget of image-based disease severity
# How much of the error comes from (1) the AI model, (2) photographing only a few leaves, (3) disease growth after the photo?
# Input: predictions from notebook 03 (network never trained on the plot it predicts). Estimation only, no pass or fail. Intervals: bootstrap by plot.
# Data: ETH wheat leaf sequences (Anderegg, CC BY 4.0).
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
            r=dict(plot=pl,sev=y.mean(),n=n,vs=y.var(ddof=1),ve=e.var(ddof=1),b2=e.mean()**2-e.var(ddof=1)/n,cov=np.cov(y,e)[0,1],g=np.nan,g2=np.nan)
            c=[u for u in dd if abs((u-t).days-h)<=1]
            if c:
                z=(Y.loc[min(c,key=lambda u:abs((u-t).days-h))]-Y.loc[t]).dropna()
                if len(z)>=8: r['g']=z.mean(); r['g2']=z.mean()**2-z.var(ddof=1)/len(z)
            R.append(r)
    return pd.DataFrame(R)
def budget(Q,k,time=True):
    m=lambda s:s.groupby(Q['pid']).mean().mean()
    model=max(m(Q.ve)/k+m(Q.b2),0); samp=m(Q.vs)/k; cross=2*m(Q['cov'])/k; tm=m(Q.g2.dropna()) if time else 0.; tot=model+samp+cross+tm
    return dict(model=model,sampling=samp,model_x_sampling=cross,time=tm,total=tot,rmse=tot**.5,rmse_perfect_model=(samp+tm)**.5)
def boot(Q,fn,n=1000):
    G=[g for _,g in Q.groupby('plot')]; r=np.random.default_rng(0); o=[]
    for _ in range(n): o.append(fn(pd.concat([G[i].assign(pid=j) for j,i in enumerate(r.integers(0,len(G),len(G)))],ignore_index=True)))
    return pd.DataFrame(o)
def table(Q,name):
    if Q["plot"].nunique()<10: print("skipped, too few plots:",name); return {}
    Q=Q.reset_index(drop=True); Q["pid"]=Q["plot"]; tab={}
    for time in(False,True):
        for k in(1,2,4,8):
            def fn(q): 
                b=budget(q,k,time); return dict(rmse=b['rmse'],rmse_perfect_model=b['rmse_perfect_model'],cut_if_model_perfect=100*(1-b['rmse_perfect_model']/b['rmse']),share_model=100*b['model']/b['total'],share_sampling=100*b['sampling']/b['total'],share_time=100*b['time']/b['total'],share_model_x_sampling=100*b['model_x_sampling']/b['total'])
            p=fn(Q); bt=boot(Q,fn,400); tab[f"{'7 days ahead' if time else 'today'}, {k} photo(s)"]={c:[round(float(v),1),*[round(float(x),1) for x in np.nanpercentile(bt[c],[2.5,97.5])]] for c,v in p.items()}
    show(name,tab); return tab
Q=parts(d).reset_index(drop=True); print(len(Q),Q['plot'].nunique()); full=table(Q,'ERROR_BUDGET_all'); show('growth_7_days_points',dict(n=int(Q.g.notna().sum()),mean=round(float(Q.g.mean()),2),rms=round(float(Q.g2.mean()**.5),2)))
table(Q[Q.sev.between(1,5)],'ERROR_BUDGET_severity_1_to_5'); table(Q[Q.sev>5],'ERROR_BUDGET_severity_over_5')
for y in(2023,2024): table(Q[Q['plot'].str.startswith('ESWW007' if y==2023 else 'ESWW009')],f'ERROR_BUDGET_{y}')
# %%
# how good is good enough? model error (independent between leaves) at which the model adds 10% to the error of the plot average
Qb=Q.assign(pid=Q['plot']); vs=Qb.vs.groupby(Qb.pid).mean().mean(); g2=Qb.g2.dropna().groupby(Qb.pid).mean().mean(); tab={}
for k in(1,2,4,8):
    for nm,t in(('today',0.),('7 days ahead',g2)): tab[f'{nm}, {k} photo(s)']=dict(leaf_rmse_allowed=round(float((.21*(vs/k+t)*k)**.5),1))
tab['our_model_leaf_rmse']=round(float((((d.p-d.y)**2).groupby(d.plot_UID).mean().mean())**.5),2); show('good_enough_model_error_points',tab)
lab=['1','2','4','8']; fig,ax=plt.subplots(1,2,figsize=(10,4),sharey=True)
for a,nm in zip(ax,('today','7 days ahead')):
    bt=np.zeros(4)
    for c,l,col in(('share_sampling','few leaves','tab:blue'),('share_time','disease growth','tab:orange'),('share_model','AI model','tab:red')):
        v=np.array([full[f'{nm}, {k} photo(s)'][c][0] for k in(1,2,4,8)]); a.bar(lab,v,bottom=bt,label=l,color=col); bt+=v
    a.set_title(f'Plot severity {nm}'); a.set_xlabel('Leaves photographed')
ax[0].set_ylabel('Share of squared error (%)'); ax[0].legend(frameon=False); plt.tight_layout(); plt.savefig(f'{OUT}/nb08_fig.png',dpi=150)
Q.to_csv(f'{OUT}/p6_error_parts.csv',index=False); json.dump(REP,open(f'{OUT}/nb08_report.json','w'),indent=1,default=str); print('P6REPORT08 done')
