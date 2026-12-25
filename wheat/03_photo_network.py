# %% [markdown]
# # Paper 6 - Notebook 03: decisions from real leaf photos
# A MobileNetV3 reads severity from small preview photos (about 0.06 MB each); the policy then uses only these predictions.
# Truth is the published severity of OTHER leaves in the plot. Each network excludes its test plots and its policy-training plots.
# Previews show coloured rings on the reference marks; they do not show disease labels.
# Data: ETH wheat leaf sequences (Anderegg, CC BY 4.0).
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
import torch, torch.nn as nn, cv2, torchvision
from concurrent.futures import ThreadPoolExecutor
DEV='cuda' if torch.cuda.is_available() else 'cpu'; print(DEV,torch.__version__,torch.cuda.get_device_name(0) if DEV=='cuda' else '')
H,Wd=(128,896) if not FAKE else (32,96); EP=int(os.environ.get('P6_EP',14)); ph=u.reset_index(drop=True).copy()
def load(i):
    r=ph.iloc[i]
    if FAKE: return np.clip(np.random.default_rng(i).normal(60,20,(H,Wd,3))+150*r.placl,0,255).astype('uint8')
    p='processed/reg/%s/preview/%s'%(r.leaf_UID,str(r.file_id).replace('.txt','.JPG'))
    for k in range(5):
        try:
            with urllib.request.urlopen(BASE+p,timeout=60) as q: im=cv2.imdecode(np.frombuffer(q.read(),np.uint8),1)
            return cv2.resize(im[...,::-1],(Wd,H),interpolation=cv2.INTER_AREA)
        except Exception as e:
            if '404' in str(e): return None
            time.sleep(2*(k+1))
    return None
t1=time.time(); IM=np.zeros((len(ph),H,Wd,3),'uint8'); has=np.zeros(len(ph),bool)
with ThreadPoolExecutor(8) as ex:
    for i,im in enumerate(ex.map(load,range(len(ph)))):
        if im is not None: IM[i]=im; has[i]=True
        if i%2000==0: print(i,round(time.time()-t1),'s ok',has[:i+1].mean())
print('photos',has.sum(),'of',len(ph),round(time.time()-t1),'s'); assert has.mean()>.9
# %%
fold=np.zeros(len(ph),int)
for k,(_,te) in enumerate(GroupKFold(5,shuffle=True,random_state=0).split(ph,groups=ph.plot_UID)): fold[te]=k
y=lg(ph.placl.values).astype('float32'); mu,sd=y.mean(),y.std(); Yt=torch.tensor((y-mu)/sd)
mean=torch.tensor([.485,.456,.406],device=DEV)[:,None,None]; std=torch.tensor([.229,.224,.225],device=DEV)[:,None,None]
def batch(ix,aug):
    x=torch.from_numpy(IM[ix]).to(DEV,non_blocking=True).permute(0,3,1,2).float()/255
    if aug:
        if np.random.rand()<.5: x=x.flip(3)
        if np.random.rand()<.5: x=x.flip(2)
        b=len(x); x=(x*(1+.3*(torch.rand(b,1,1,1,device=DEV)*2-1))*(1+.1*(torch.rand(b,3,1,1,device=DEV)*2-1))+.1*(torch.rand(b,1,1,1,device=DEV)*2-1)).clamp(0,1)
    return (x-mean)/std
PR=np.full((5,len(ph)),np.nan)
for k in range(5):
    torch.manual_seed(k); np.random.seed(k); tr=np.where(has&(fold!=k)&(fold!=(k+1)%5))[0]; te=np.where(has&((fold==k)|(fold==(k+1)%5)))[0]
    m=torchvision.models.mobilenet_v3_large(weights=None if FAKE else 'IMAGENET1K_V2'); m.classifier[3]=nn.Linear(1280,1); m=m.to(DEV); BS=64
    op=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=.02); sc=torch.optim.lr_scheduler.OneCycleLR(op,1e-3,total_steps=EP*(len(tr)//BS)); gs=torch.amp.GradScaler(enabled=DEV=='cuda'); t1=time.time()
    for e in range(EP):
        m.train(); o=np.random.permutation(tr); tot=0
        for b in range(len(tr)//BS):
            ix=np.sort(o[b*BS:(b+1)*BS])
            with torch.autocast(DEV,enabled=DEV=='cuda'): l=nn.functional.smooth_l1_loss(m(batch(ix,True))[:,0],Yt[ix].to(DEV))
            op.zero_grad(); gs.scale(l).backward(); gs.step(op); gs.update(); sc.step(); tot+=l.item()
    m.eval()
    with torch.no_grad():
        for b in range(0,len(te),128): ix=te[b:b+128]; PR[k,ix]=m(batch(ix,False))[:,0].float().cpu().numpy()*sd+mu
    q=te[fold[te]==k]; print('fold',k,'train',len(tr),'loss %.3f'%(tot/(len(tr)//BS)),'corr(logit) %.3f'%np.corrcoef(PR[k,q],y[q])[0,1],'MAE severity %.4f'%np.abs(1/(1+np.exp(-PR[k,q]))-.002-ph.placl.values[q]).mean(),round(time.time()-t1),'s')
    torch.save({a:b.half().cpu() if b.is_floating_point() else b.cpu() for a,b in m.state_dict().items()},f'{OUT}/mnv3_fold{k}.pt')
inv=lambda z:np.clip(1.004/(1+np.exp(-z))-.002,0,1); oof=np.array([PR[fold[i],i] for i in range(len(ph))]); ph['pred']=inv(oof); ph['fold']=fold; ph.drop(columns=['y'],errors='ignore').to_csv(f'{OUT}/p6_photo_predictions.csv',index=False)
q=has; REP['photo_model']=dict(params_M=round(sum(p.numel() for p in m.parameters())/1e6,2),photos=int(q.sum()),corr_logit=round(float(np.corrcoef(oof[q],y[q])[0,1]),3),mae=round(float(np.abs(ph.pred[q]-ph.placl[q]).mean()),4),bias=round(float((ph.pred[q]-ph.placl[q]).mean()),4),mae_if_mean=round(float(np.abs(ph.placl[q]-ph.placl[q].mean()).mean()),4),by_year={int(a):round(float(np.corrcoef(oof[q&(ph.year==a)],y[q&(ph.year==a)])[0,1]),3) for a in(2023,2024)}); print(REP['photo_model'])
# %%
# decisions: photos -> predicted severity -> policy; truth = published severity of leaves NOT photographed
def rows3(col_by_fold,seed=0):
    rng=np.random.default_rng(seed); X=[];R=[];T=[];P=[];FO=[]
    for _,a in ph[has].groupby('unit'):
        if len(a)<8: continue
        ix=a.index.values; v=a.placl.values
        for j in range(J):
            o=rng.permutation(len(v)); X.append(col_by_fold[:,ix[o[:4]]]); R.append(v[o[:4]]); T.append(v[o[4:]].mean()); P.append(a.plot_UID.iloc[0]); FO.append(fold[ix[0]])
    return tuple(map(np.array,(X,R,T,P,FO)))
XX,RR,T,P,FO=rows3(inv(PR)); print('rows',XX.shape)
def nested(use):
    parts=[]
    for k in range(5):
        tr,te=np.where(FO==(k+1)%5)[0],np.where(FO==k)[0]; ok=np.r_[tr,te]; X=(XX[ok,k] if use=='photo' else RR[ok]); fo=[(np.arange(len(tr)),np.arange(len(tr),len(ok)))]; parts.append((X,T[ok],P[ok],fo,fit(X,T[ok],P[ok],fo)))
    return parts
def score(parts,s,c):
    rs=[(policy(X,t,p,fo,f,s,c),p) for X,t,p,fo,f in parts]; return summ({k:np.concatenate([r[k] for r,_ in rs]) for k in rs[0][0]},np.concatenate([p for _,p in rs]))
np_photo,np_ref=nested('photo'),nested('ref')
show('photo_nested',{f'{s}_{c}':score(np_photo,s,c) for s,c in GRID}); show('reference_nested',{f'{s}_{c}':score(np_ref,s,c) for s,c in GRID})
XO=np.stack([XX[i,FO[i]] for i in range(len(XX))]); fo=[(np.where(FO!=k)[0],np.where(FO==k)[0]) for k in range(5)]; fp=fit(XO,T,P,fo)
show('photo_oof_more_training_plots',{f'{s}_{c}':summ(policy(XO,T,P,fo,fp,s,c),P) for s,c in GRID})
# %%
# control missed treatments at 10% of severe cases, from photos. Separates two effects: how risk is averaged, and the small-sample correction
tab={}; lam=np.r_[0,np.geomspace(1e-4,.5,120)]
for s in(.02,.05):
    res=policy(XO,T,P,fo,fp,s,.5); sv=T>s; miss=(res['shat'][:,None]<=lam)&sv[:,None]; ps=np.unique(P[sv]); A=np.stack([miss[(P==p)&sv].mean(0) for p in ps]); W=np.array([((P==p)&sv).sum() for p in ps]); rng=np.random.default_rng(0)
    for ncal in(20,len(ps)//2):
        O={k:[] for k in('pooled_photo_sets','plot_mean_no_correction','plot_mean_corrected')}; TR={k:[] for k in O}; PO={k:[] for k in O}
        for _ in range(1000):
            o=rng.permutation(len(ps)); ca,te=o[:ncal],o[ncal:]; rk=dict(pooled_photo_sets=(A[ca]*W[ca,None]).sum(0)/W[ca].sum(),plot_mean_no_correction=A[ca].mean(0),plot_mean_corrected=(A[ca].sum(0)+1)/(ncal+1))
            for k,v in rk.items():
                g_=np.where(v<=.1)[0]; i=g_[-1] if len(g_) else 0; O[k].append(A[te][:,i].mean()); PO[k].append((A[te][:,i]*W[te]).sum()/W[te].sum()); TR[k].append(lam[i])
        tab[f'{s}_ncal{ncal}_of{len(ps)}']={k:dict(missed_plot_mean=round(float(np.mean(O[k])),3),missed_pooled=round(float(np.mean(PO[k])),3),splits_over_10=round(float(np.mean(np.array(O[k])>.1)),3),treat_rate=round(float(np.mean([(res['shat']>t).mean() for t in TR[k][:200]])),3)) for k in O}
show('photo_calibration',tab)
json.dump(REP,open(f'{OUT}/nb03_report.json','w'),indent=1,default=str); print('P6REPORT03 done',round(time.time()-t0),'s')
