# %% [markdown]
# # Paper 6 - Notebook 10: other networks, and how many plots to revisit (wheat)
# Fixed before running.
# A. Four more networks, same folds and training recipe as notebook 03, no tuning: MobileNetV3-Small, MobileNetV3-Small at half resolution, ResNet-50, ConvNeXt-Tiny. Question: does the error budget depend on the network?
# B. Revisit test, same rule as maize: photograph n plots again after 7 days (4 photos each) and give their average change to all other plots. captured = share of the best-case gain. Enough = smallest n with captured >= 80% and lower 95% bound >= 50%, and better than the no-photo baseline (later mean of the revisited plots for everybody).
# Truth = later severity of leaves that were not photographed. Primary: additive shift. Secondary: ratio shift.
# Data: ETH wheat leaf sequences (Anderegg, CC BY 4.0).
# %%
import glob, os, sys, json, time, subprocess, urllib.request, numpy as np, pandas as pd, cv2
from concurrent.futures import ThreadPoolExecutor
OUT=os.environ.get('P6_OUT','/kaggle/working'); IN=os.environ.get('P6_IN','/kaggle/input'); FAKE=os.environ.get('P6_FAKE'); TMP=os.environ.get('P6_TMP','/tmp'); REP={}
BASE='https://libdrive.ethz.ch/public.php/dav/files/Agn94FpGxtKyLkd/'
ph=pd.read_csv(glob.glob(f'{IN}/**/p6_photo_predictions.csv',recursive=True)[0]); print(ph.shape,list(ph.columns)); print(ph.head(2).T)
H,W=(128,896) if not FAKE else (32,96)
def load(i):
    r=ph.iloc[i]
    if FAKE: return np.clip(np.random.default_rng(i).normal(60,5,(H,W,3))+150*r.placl,0,255).astype('uint8')
    p='processed/reg/%s/preview/%s'%(r.leaf_UID,str(r.file_id).replace('.txt','.JPG'))
    for k in range(5):
        try:
            with urllib.request.urlopen(BASE+p,timeout=60) as q: im=cv2.imdecode(np.frombuffer(q.read(),np.uint8),1)
            return cv2.resize(im[...,::-1],(W,H),interpolation=cv2.INTER_AREA)
        except Exception as e:
            if '404' in str(e): return None
            time.sleep(2*(k+1))
    return None
t1=time.time(); IM=np.lib.format.open_memmap(f'{TMP}/im.npy','w+','uint8',(len(ph),H,W,3)); has=np.zeros(len(ph),bool)
with ThreadPoolExecutor(8) as ex:
    for i,im in enumerate(ex.map(load,range(len(ph)))):
        if im is not None: IM[i]=im; has[i]=True
        if i%2000==0: print(i,round(time.time()-t1),'s ok',has[:i+1].mean(),flush=True)
IM.flush(); del IM; has&=ph.pred.notna().values; print('photos',has.sum(),'of',len(ph)); assert has.mean()>.9
np.savez(f'{TMP}/meta.npz',has=has,fold=ph.fold.values,placl=ph.placl.values)
# %%
open(f'{TMP}/train.py','w').write("""
import sys,time,os,numpy as np,torch,torch.nn as nn,torchvision.models as tv
TMP,OUT,FAKE,EP=sys.argv[1],sys.argv[2],sys.argv[3]=='1',int(sys.argv[4])
z=np.load(TMP+'/meta.npz'); has,fold,pl=z['has'],z['fold'],z['placl']; IM=np.array(np.load(TMP+'/im.npy',mmap_mode='r')); DEV='cuda' if torch.cuda.is_available() else 'cpu'
y=np.log((pl+.002)/(1-pl+.002)).astype('float32'); mu,sd=y.mean(),y.std(); Yt=torch.tensor((y-mu)/sd)
mean=torch.tensor([.485,.456,.406],device=DEV)[:,None,None]; std=torch.tensor([.229,.224,.225],device=DEV)[:,None,None]
def net(n):
    w=None if FAKE else 'DEFAULT'
    if n.startswith('mnv3s'): m=tv.mobilenet_v3_small(weights=w); m.classifier[3]=nn.Linear(1024,1); return m,1e-3
    if n=='resnet50': m=tv.resnet50(weights=w); m.fc=nn.Linear(2048,1); return m,5e-4
    if n=='convnext_tiny': m=tv.convnext_tiny(weights=w); m.classifier[2]=nn.Linear(768,1); return m,2e-4
def batch(ix,aug,half):
    x=torch.from_numpy(IM[ix]).to(DEV).permute(0,3,1,2).float()/255
    if half: x=nn.functional.avg_pool2d(x,2)
    if aug:
        if np.random.rand()<.5: x=x.flip(3)
        if np.random.rand()<.5: x=x.flip(2)
        b=len(x); x=(x*(1+.3*(torch.rand(b,1,1,1,device=DEV)*2-1))*(1+.1*(torch.rand(b,3,1,1,device=DEV)*2-1))+.1*(torch.rand(b,1,1,1,device=DEV)*2-1)).clamp(0,1)
    return (x-mean)/std
for n in sys.argv[5:]:
    half=n.endswith('half'); pred=np.full(len(pl),np.nan)
    for k in range(5):
        torch.manual_seed(k); np.random.seed(k); tr=np.where(has&(fold!=k)&(fold!=(k+1)%5))[0]; te=np.where(has&(fold==k))[0]; m,lr=net(n); m=m.to(DEV); BS=64; st=len(tr)//BS; t=time.time()
        op=torch.optim.AdamW(m.parameters(),lr,weight_decay=.02); sc=torch.optim.lr_scheduler.OneCycleLR(op,lr,total_steps=EP*st); gs=torch.amp.GradScaler(enabled=DEV=='cuda')
        for e in range(EP):
            m.train(); o=np.random.permutation(tr); tot=0
            for b in range(st):
                ix=np.sort(o[b*BS:(b+1)*BS])
                with torch.autocast(DEV,enabled=DEV=='cuda'): l=nn.functional.smooth_l1_loss(m(batch(ix,True,half))[:,0],Yt[ix].to(DEV))
                op.zero_grad(); gs.scale(l).backward(); gs.step(op); gs.update(); sc.step(); tot+=l.item()
        m.eval()
        with torch.no_grad():
            for b in range(0,len(te),128): ix=te[b:b+128]; pred[ix]=m(batch(ix,False,half))[:,0].float().cpu().numpy()*sd+mu
        print(n,'fold',k,'loss %.3f'%(tot/st),'corr %.3f'%np.corrcoef(pred[te],y[te])[0,1],round(time.time()-t),'s',flush=True)
    np.savez(OUT+'/pred_'+n+'.npz',pred=np.clip(1.004/(1+np.exp(-pred))-.002,0,1),params=sum(p.numel() for p in m.parameters())/1e6)
""")
jobs=[['mnv3s','mnv3s_half','resnet50'],['convnext_tiny']]; EP=os.environ.get('P6_EP','14')
PS=[subprocess.Popen([sys.executable,f'{TMP}/train.py',TMP,OUT,'1' if FAKE else '0',EP,*j],env={**os.environ,'CUDA_VISIBLE_DEVICES':str(i)},stdout=open(f'{TMP}/log{i}.txt','w'),stderr=subprocess.STDOUT) for i,j in enumerate(jobs)]
rc=[p.wait() for p in PS]; [print(open(f'{TMP}/log{i}.txt').read()[-4000:]) for i in range(2)]; assert rc==[0,0],rc
# %%
def show(n,t): REP[n]=t; print('\n==',n); [print(k,v) for k,v in t.items()]
ph['mnv3_large']=ph.pred; PM={'mnv3_large':4.2}
for f in sorted(glob.glob(f'{OUT}/pred_*.npz')): k=os.path.basename(f)[5:-4]; z=np.load(f); ph[k]=z['pred']; PM[k]=round(float(z['params']),1)
NET=list(PM); d=ph[has].reset_index(drop=True); d['y']=100*d.placl; d['date']=pd.to_datetime(d.date.astype(str)); d[NET]*=100
d.drop(columns=['pred']).to_csv(f'{OUT}/p6_all_networks.csv',index=False)
show('leaf_accuracy',{k:dict(params_M=PM[k],mae=round(float((d[k]-d.y).abs().mean()),2),rmse=round(float(((d[k]-d.y)**2).mean()**.5),2),bias=round(float((d[k]-d.y).mean()),2),corr=round(float(np.corrcoef(d[k],d.y)[0,1]),3)) for k in NET})
def parts(q,h=7):
    R=[]
    for (pl,l),a in q.groupby(['plot_UID','layer']):
        Y=a.pivot_table(index='date',columns='leaf_UID',values='y'); E=a.assign(e=a.p-a.y).pivot_table(index='date',columns='leaf_UID',values='e'); dd=Y.index
        for t in dd:
            y,e=Y.loc[t].dropna(),E.loc[t].dropna(); n=len(y)
            if n<8: continue
            r=dict(plot=pl,date=t,vs=y.var(ddof=1),ve=e.var(ddof=1),em=e.mean(),ev=e.var(ddof=1)/n,cov=np.cov(y,e)[0,1],g=np.nan,gv=np.nan); c=[u for u in dd if abs((u-t).days-h)<=1]
            if c:
                z=(Y.loc[min(c,key=lambda u:abs((u-t).days-h))]-Y.loc[t]).dropna()
                if len(z)>=8: r['g']=z.mean(); r['gv']=z.var(ddof=1)/len(z)
            R.append(r)
    return pd.DataFrame(R)
def today(Q):
    P=Q.groupby('pid')[['vs','ve','b2','cov']].mean().mean(); o={}
    for k in(1,4):
        s=P.vs/k; T=s+max(P.ve/k+max(P.b2,0)+2*P['cov']/k,-s); o[f'today_{k}ph_rmse']=T**.5; o[f'today_{k}ph_cut_if_perfect']=100*(1-(s/T)**.5)
    return o
def week(q):
    w=lambda c:((q[c]-q.groupby('date')[c].transform('mean'))**2).sum()/max(len(q)-q.date.nunique(),1); tot=(q.g**2-q.gv).mean(); pl=max(w('g')-q.gv.mean(),0); mod=max((q.em**2-q.ev).mean(),0); mp=max(w('em')-q.ev.mean(),0); o={}
    for nm,t,b in(('week',tot,mod),('week_trend_known',pl,mp)):
        for k in(1,4):
            s=q.vs.mean()/k; T=s+max(q.ve.mean()/k+b+2*q['cov'].mean()/k,-s)+t; o[f'{nm}_{k}ph_rmse']=T**.5; o[f'{nm}_{k}ph_growth_share']=100*t/T; o[f'{nm}_{k}ph_cut_if_perfect']=100*(1-((s+t)/T)**.5)
    return o
def ci(Q,fn,n=400):
    G=[x for _,x in Q.groupby('plot')]; r=np.random.default_rng(0); B=pd.DataFrame([fn(pd.concat([G[i].assign(pid=j) for j,i in enumerate(r.integers(0,len(G),len(G)))],ignore_index=True)) for _ in range(n)]); p=fn(Q.assign(pid=Q['plot']))
    return {k:[round(float(v),1),*[round(float(x),1) for x in np.nanpercentile(B[k],[2.5,97.5])]] for k,v in p.items()}
for k in NET:
    Q=parts(d.assign(p=d[k])).reset_index(drop=True); Q['b2']=Q.em**2-Q.ev; G=Q.dropna(subset=['g']); G=G[G.groupby('date').g.transform('size')>=4].reset_index(drop=True); show('BUDGET_'+k,{**ci(Q,today),**ci(G,week)})
# %%
# B. revisit test
NS=(1,2,3,5); C=['asis','add_shift','no_photo_mean','ratio_shift','true_shift']
def revisit(k,R=200,kph=4):
    rg=np.random.default_rng(0); U={}
    for (pl,l),a in d.assign(p=d[k]).groupby(['plot_UID','layer']):
        Y=a.pivot_table(index='date',columns='leaf_UID',values='y'); P=a.pivot_table(index='date',columns='leaf_UID',values='p')
        for t in Y.index:
            c=[u for u in Y.index if abs((u-t).days-7)<=1]
            if not c: continue
            u=min(c,key=lambda u:abs((u-t).days-7)); ok=(Y.loc[t].notna()&Y.loc[u].notna()).values
            if ok.sum()>=8: U.setdefault(t,[]).append((P.loc[t].values[ok],P.loc[u].values[ok],Y.loc[t].values[ok],Y.loc[u].values[ok]))
    rows=[]
    for t,L in U.items():
        N=len(L)
        if N<8: continue
        tr=np.mean([x[3].mean()-x[2].mean() for x in L]); acc={n:np.zeros(5) for n in NS}
        for _ in range(R):
            A=[];A2=[];T=[]
            for p1,p2,y1,y2 in L: o=rg.permutation(len(y1)); o2=rg.permutation(len(y1)); A.append(p1[o[:kph]].mean()); A2.append(p2[o2[:kph]].mean()); T.append(y2[o[kph:]].mean())
            A,A2,T=map(np.array,(A,A2,T)); ix=rg.permutation(N)
            for n in NS:
                r,o=ix[:n],ix[n:]; rt=(A2[r].mean()+.5)/(A[r].mean()+.5)
                acc[n]+=[((q-T[o])**2).mean() for q in(A[o],np.clip(A[o]+(A2-A)[r].mean(),0,100),np.full(len(o),A2[r].mean()),np.clip((A[o]+.5)*rt-.5,0,100),np.clip(A[o]+tr,0,100))]
        rows+=[(t,N,n,*(acc[n]/R)) for n in NS]
    return pd.DataFrame(rows,columns=['date','N','n',*C])
def summ(q,B=2000):
    r=np.random.default_rng(1); v,w=q[C].values,q.N.values; f=lambda ix:np.sqrt(np.average(v[ix],axis=0,weights=w[ix])); p=f(np.arange(len(q))); b=np.array([f(r.integers(0,len(q),len(q))) for _ in range(B)]); cap=lambda z,j:100*(z[...,0]-z[...,j])/(z[...,0]-z[...,4]); c=lambda x:[round(float(a),1) for a in np.nanpercentile(x,[2.5,97.5])]
    return dict(rmse=dict(zip(C,p.round(2).tolist())),captured_add=[round(float(cap(p,1)),1),*c(cap(b,1))],captured_ratio=[round(float(cap(p,3)),1),*c(cap(b,3))],no_photo_minus_add=[round(float(p[2]-p[1]),2),*c(b[:,2]-b[:,1])],no_photo_minus_ratio=[round(float(p[2]-p[3]),2),*c(b[:,2]-b[:,3])])
for k in NET:
    T=revisit(k); show('REVISIT_'+k,{'dates':T.date.nunique(),'plots_mean':round(float(T.drop_duplicates('date').N.mean()),1),**{f'n={n}':summ(T[T.n==n].reset_index(drop=True)) for n in NS}})
json.dump(REP,open(f'{OUT}/nb10_report.json','w'),indent=1,default=str); print('P6REPORT10 done')
