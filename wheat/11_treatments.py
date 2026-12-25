# %% [markdown]
# # Paper 6 - Notebook 11: is the plot-to-plot growth in wheat caused by the treatments?
# The wheat trial mixes treatments (fungicide, inoculation), leaf layers and cultivars. Notebook 09 did not separate them.
# Fixed before running: remove the mean of (1) date, (2) date x leaf layer, (3) date x layer x treatment, (4) the same plus cultivar, and see how much plot-level growth is left, compared with AI-model error and leaf sampling. Repeat inside each treatment alone. If growth left in (3) is no longer larger than the model error of one photo, the wheat claim must be withdrawn.
# Revisit test inside the same date x layer x treatment group: exploratory, no pass mark.
# %%
import glob, os, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT=os.environ.get('P6_OUT','/kaggle/working'); IN=os.environ.get('P6_IN','/kaggle/input'); REP={}
f=glob.glob(f'{IN}/**/p6_photo_predictions.csv',recursive=True); print(f); d=pd.read_csv(f[0]); d=d.dropna(subset=['pred','placl']); d['y']=100*d.placl; d['p']=100*d.pred; d['date']=pd.to_datetime(d.date.astype(str))
def show(n,t): REP[n]=t; print('\n==',n); [print(k,v) for k,v in t.items()]
show('data',dict(photos=len(d),plots=d.plot_UID.nunique(),plot_days=d.unit.nunique(),leaf_model_mae=round(float((d.p-d.y).abs().mean()),2)))
import urllib.request
f2=f'{OUT}/experimental_design.csv'
if os.environ.get('P6_DES'): f2=os.environ['P6_DES']
else: urllib.request.urlretrieve('https://libdrive.ethz.ch/public.php/dav/files/Agn94FpGxtKyLkd/meta/experimental_design.csv',f2)
des=pd.read_csv(f2).drop_duplicates('plot_UID').astype({'plot_UID':str}); print(des.columns.tolist()); print(des.trt.value_counts().to_dict())
d['plot_UID']=d.plot_UID.astype(str); d=d.merge(des[['plot_UID','trt','genotype_name']],on='plot_UID',how='left'); print('no treatment label:',d.trt.isna().mean())
# %%
# one row per plot-day; all parts are mean squared errors in (percentage points)^2 for the plot average
def parts(q,h=7):
    R=[]; q=q.assign(e=q.p-q.y)
    for (pl,l),a in q.groupby(['plot_UID','layer']):
        Y=a.pivot_table(index='date',columns='leaf_UID',values='y'); E=a.pivot_table(index='date',columns='leaf_UID',values='e'); dd=Y.index
        for t in dd:
            y,e=Y.loc[t].dropna(),E.loc[t].dropna(); n=len(y)
            if n<8: continue
            r=dict(plot=pl,layer=l,trt=a.trt.iloc[0],gen=a.genotype_name.iloc[0],sev=y.mean(),n=n,vs=y.var(ddof=1),ve=e.var(ddof=1),b2=e.mean()**2-e.var(ddof=1)/n,cov=np.cov(y,e)[0,1],g=np.nan,g2=np.nan,gv=np.nan,date=t,em=e.mean(),ev=e.var(ddof=1)/n)
            c=[u for u in dd if abs((u-t).days-h)<=1]
            if c:
                z=(Y.loc[min(c,key=lambda u:abs((u-t).days-h))]-Y.loc[t]).dropna()
                if len(z)>=8: r['g']=z.mean(); r['gv']=z.var(ddof=1)/len(z); r['g2']=z.mean()**2-z.var(ddof=1)/len(z)
            R.append(r)
    return pd.DataFrame(R)
Q=parts(d).reset_index(drop=True); G0=Q.dropna(subset=['g','trt']).reset_index(drop=True)
print(G0.groupby('trt').agg(rows=('g','size'),plots=('plot','nunique'),dates=('date','nunique'),cultivars=('gen','nunique'),sev=('sev','mean'),growth=('g','mean'),growth_sd=('g','std')).round(2).to_string())
S={'1_date':['date'],'2_date_layer':['date','layer'],'3_date_layer_trt':['date','layer','trt'],'4_plus_cultivar':['date','layer','trt']}
def left(q,cell,col,noise,cult):
    key=q[cell].astype(str).agg('|'.join,axis=1); X=pd.get_dummies(key).to_numpy(float)
    if cult: X=np.hstack([X,pd.get_dummies(q.gen.astype(str)).to_numpy(float)[:,1:]])
    y=q[col].to_numpy(float); b,_,rk,_=np.linalg.lstsq(X,y,rcond=None); r=y-X@b; return (r**2).sum()/max(len(y)-rk,1)-q[noise].mean()
def split(q,steps=S):
    r=dict(growth_all=(q.g**2-q.gv).mean(),model_one_photo=q.ve.mean()+(q.em**2-q.ev).mean(),sampling_one_photo=q.vs.mean())
    for n,c in steps.items():
        k=q.groupby(c).g.transform('size'); z=q[k>=3]
        if len(z)<30: continue
        cu=n.startswith('4'); a=left(z,c,'g','gv',cu); m=z.ve.mean()+max(left(z,c,'em','ev',cu),0); v=z.vs.mean(); r[n+'_growth_left']=a; r[n+'_minus_model']=a-m; r[n+'_growth_share_1ph']=100*max(a,0)/(max(a,0)+max(v+m+2*z['cov'].mean(),0)); r[n+'_rows']=len(z)
    return r
def ci(q,steps=S,n=300):
    P=[x for _,x in q.groupby('plot')]; r=np.random.default_rng(0); B=pd.DataFrame([split(pd.concat([P[i] for i in r.integers(0,len(P),len(P))],ignore_index=True),steps) for _ in range(n)]); p=split(q,steps)
    return {k:[round(float(v),2),*[round(float(x),2) for x in np.nanpercentile(B[k],[2.5,97.5])]] for k,v in p.items()}
show('ALL',ci(G0))
for y in sorted(G0.date.dt.year.unique()): show(f'SEASON_{y}',ci(G0[G0.date.dt.year==y].reset_index(drop=True)))
for t,q in G0.groupby('trt'):
    if q['plot'].nunique()>=10: show('TRT_'+str(t),ci(q.reset_index(drop=True),{k:v for k,v in S.items() if k[0]=='2'}))
# %%
# revisit inside the same group
def units(k=4):
    U={}
    for (pl,l),a in d.dropna(subset=['trt']).groupby(['plot_UID','layer']):
        Y=a.pivot_table(index='date',columns='leaf_UID',values='y'); P=a.pivot_table(index='date',columns='leaf_UID',values='p')
        for t in Y.index:
            c=[u for u in Y.index if abs((u-t).days-7)<=1]
            if not c: continue
            u=min(c,key=lambda u:abs((u-t).days-7)); ok=(Y.loc[t].notna()&Y.loc[u].notna()).values
            if ok.sum()>=8: U.setdefault((t,l,a.trt.iloc[0]),[]).append((P.loc[t].values[ok],P.loc[u].values[ok],Y.loc[t].values[ok],Y.loc[u].values[ok]))
    return {g:L for g,L in U.items() if len(L)>=5}
U=units(); rg=np.random.default_rng(0); C=['asis','add','no_photo','true']; rows=[]
for g,L in U.items():
    N=len(L); tr=np.mean([x[3].mean()-x[2].mean() for x in L]); acc={n:np.zeros(4) for n in(1,2,3)}
    for _ in range(300):
        A=[];A2=[];T=[]
        for p1,p2,y1,y2 in L: o=rg.permutation(len(y1)); A.append(p1[o[:4]].mean()); A2.append(p2[rg.permutation(len(y1))[:4]].mean()); T.append(y2[o[4:]].mean())
        A,A2,T=map(np.array,(A,A2,T)); ix=rg.permutation(N)
        for n in acc: r,o=ix[:n],ix[n:]; acc[n]+=[((q-T[o])**2).mean() for q in(A[o],np.clip(A[o]+(A2-A)[r].mean(),0,100),np.full(len(o),A2[r].mean()),np.clip(A[o]+tr,0,100))]
    rows+=[(g[0],N,n,*(acc[n]/300)) for n in acc]
T=pd.DataFrame(rows,columns=['date','N','n',*C]); tab={'groups':len(U),'plots_per_group':round(float(T.drop_duplicates(['date','N']).N.mean()),1)}
for n,q in T.groupby('n'):
    D=[x for _,x in q.groupby('date')]; f=lambda z:np.sqrt(np.average(z[C],axis=0,weights=z.N)); p=f(q); r=np.random.default_rng(1); B=np.array([f(pd.concat([D[i] for i in r.integers(0,len(D),len(D))])) for _ in range(500)]); cap=lambda z:100*(z[...,0]-z[...,1])/(z[...,0]-z[...,3]); tab[f'n={n}']=dict(rmse=dict(zip(C,p.round(2).tolist())),captured=[round(float(cap(p)),1),*[round(float(x),1) for x in np.nanpercentile(cap(B),[2.5,97.5])]])
show('REVISIT_within_group',tab)
json.dump(REP,open(f'{OUT}/nb11_report.json','w'),indent=1,default=str); print('P6REPORT11 done')
