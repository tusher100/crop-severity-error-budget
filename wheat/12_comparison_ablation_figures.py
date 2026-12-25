# %% [markdown]
# # Paper 6 - Notebook 12: comparison, ablation and image figures (wheat)
# Fixed before running. Folds and recipe as in notebook 03.
# A. MobileNetV3-Large trained five ways: full recipe, no augmentation, no ImageNet weights, raw severity target instead of logit, image squashed to 224 x 224.
# B. Classical comparison methods trained on the same folds: mean of the training data, colour-threshold lesion segmentation (raw and calibrated), ridge regression, random forest and gradient boosting on colour and texture features.
# C. Same measures for all: MAE, RMSE, R2, Lin's concordance (CCC), bias, plot error with 1 and 4 photos. Intervals by plot; paired difference to MobileNetV3-Large.
# D. Figures from the photos. Examples are chosen by rule (severity quantiles, largest error), not by hand.
# Data and symptom masks: Anderegg and McDonald 2026, CC BY 4.0.
# %%
import glob, os, sys, json, time, subprocess, urllib.request, warnings, numpy as np, pandas as pd, cv2; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from concurrent.futures import ThreadPoolExecutor
OUT=os.environ.get('P6_OUT','/kaggle/working'); IN=os.environ.get('P6_IN','/kaggle/input'); FAKE=os.environ.get('P6_FAKE'); TMP=os.environ.get('P6_TMP','/tmp'); REP={}
BASE='https://libdrive.ethz.ch/public.php/dav/files/Agn94FpGxtKyLkd/'
def show(n,t): REP[n]=t; print('\n==',n); [print(k,v) for k,v in t.items()]
plt.rcParams.update({'font.size':8,'axes.titlesize':8,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':100,'savefig.dpi':300,'savefig.bbox':'tight'})
ph=pd.read_csv(glob.glob(f'{IN}/**/p6_photo_predictions.csv',recursive=True)[0]); H,W=(128,896) if not FAKE else (32,96)
def fetch(i,kind='preview',png=False):
    r=ph.iloc[i]
    if FAKE:
        g=np.random.default_rng(i); im=np.zeros((88,1000,3),'uint8'); im[:]=(60,170,220); im[10:80]=(60,110,60); im[10:80,:int(1000*r.placl)]=(170,130,80); im=np.clip(im.astype(int)+g.integers(-9,9,im.shape),0,255).astype('uint8'); return im if not png else (im[...,0]>150).astype('uint8')
    n=str(r.file_id).replace('.txt','').replace('.JPG',''); p=dict(preview=f'preview/{n}.JPG',overlay=f'overlay/{n}.JPG',result=f'result/piecewise/{n}.JPG',crop=f'crop/{n}.JPG',seg=f'predictions/symptoms_seg/pred/{n}.png',mask=f'mask_aligned/piecewise/{n}.png')[kind]
    for k in range(5):
        try:
            with urllib.request.urlopen(BASE+f'processed/reg/{r.leaf_UID}/'+p,timeout=90) as q: b=np.frombuffer(q.read(),np.uint8)
            im=cv2.imdecode(b,-1 if png else 1); return im if png else im[...,::-1]
        except Exception as e:
            if '404' in str(e): return None
            time.sleep(2*(k+1))
    return None
t1=time.time(); IM=np.lib.format.open_memmap(f'{TMP}/im.npy','w+','uint8',(len(ph),H,W,3)); has=np.zeros(len(ph),bool)
def one(i): im=fetch(i); return None if im is None else cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)
with ThreadPoolExecutor(8) as ex:
    for i,im in enumerate(ex.map(one,range(len(ph)))):
        if im is not None: IM[i]=im; has[i]=True
        if i%4000==0: print(i,round(time.time()-t1),'s',flush=True)
IM.flush(); has&=ph.pred.notna().values; print('photos',has.sum(),'of',len(ph)); assert has.mean()>.9
fold=ph.fold.values; pl=ph.placl.values; np.savez(f'{TMP}/meta.npz',has=has,fold=fold,placl=pl)
# %%
open(f'{TMP}/train.py','w').write("""
import sys,time,numpy as np,torch,torch.nn as nn,torchvision.models as tv,json
TMP,OUT,FAKE,EP=sys.argv[1],sys.argv[2],sys.argv[3]=='1',int(sys.argv[4])
z=np.load(TMP+'/meta.npz'); has,fold,pl=z['has'],z['fold'],z['placl']; IM=np.array(np.load(TMP+'/im.npy',mmap_mode='r')); DEV='cuda' if torch.cuda.is_available() else 'cpu'
mean=torch.tensor([.485,.456,.406],device=DEV)[:,None,None]; std=torch.tensor([.229,.224,.225],device=DEV)[:,None,None]
def batch(ix,aug,sq):
    x=torch.from_numpy(IM[ix]).to(DEV).permute(0,3,1,2).float()/255
    if sq: x=nn.functional.interpolate(x,size=(224,224),mode='bilinear',antialias=True)
    if aug:
        if np.random.rand()<.5: x=x.flip(3)
        if np.random.rand()<.5: x=x.flip(2)
        b=len(x); x=(x*(1+.3*(torch.rand(b,1,1,1,device=DEV)*2-1))*(1+.1*(torch.rand(b,3,1,1,device=DEV)*2-1))+.1*(torch.rand(b,1,1,1,device=DEV)*2-1)).clamp(0,1)
    return (x-mean)/std
for n in sys.argv[5:]:
    raw=n=='raw_target'; y=(pl if raw else np.log((pl+.002)/(1-pl+.002))).astype('float32'); mu,sd=y.mean(),y.std(); Yt=torch.tensor((y-mu)/sd); aug=n!='no_augmentation'; sq=n=='square_224'
    inv=(lambda v:np.clip(v,0,1)) if raw else (lambda v:np.clip(1.004/(1+np.exp(-v))-.002,0,1)); pred=np.full(len(pl),np.nan); H=[]
    for k in range(5):
        torch.manual_seed(k); np.random.seed(k); tr=np.where(has&(fold!=k)&(fold!=(k+1)%5))[0]; te=np.where(has&(fold==k))[0]
        m=tv.mobilenet_v3_large(weights=None if FAKE or n=='no_pretraining' else 'IMAGENET1K_V2'); m.classifier[3]=nn.Linear(1280,1); m=m.to(DEV); BS=64; st=len(tr)//BS; t=time.time()
        op=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=.02); sc=torch.optim.lr_scheduler.OneCycleLR(op,1e-3,total_steps=EP*st); gs=torch.amp.GradScaler(enabled=DEV=='cuda')
        def ev():
            m.eval(); o=np.zeros(len(te),'float32')
            with torch.no_grad():
                for b in range(0,len(te),128): o[b:b+128]=m(batch(te[b:b+128],False,sq))[:,0].float().cpu().numpy()
            return o
        for e in range(EP):
            m.train(); o=np.random.permutation(tr); tot=0
            for b in range(st):
                ix=np.sort(o[b*BS:(b+1)*BS])
                with torch.autocast(DEV,enabled=DEV=='cuda'): l=nn.functional.smooth_l1_loss(m(batch(ix,aug,sq))[:,0],Yt[ix].to(DEV))
                op.zero_grad(); gs.scale(l).backward(); gs.step(op); gs.update(); sc.step(); tot+=l.item()
            q=ev(); H.append([k,e+1,tot/st,float(nn.functional.smooth_l1_loss(torch.tensor(q),Yt[te])),float(np.abs(inv(q*sd+mu)-pl[te]).mean()*100)])
        pred[te]=inv(q*sd+mu); print(n,k,'MAE %.2f'%H[-1][4],round(time.time()-t),'s',flush=True)
        if n=='full': torch.save(m.state_dict(),f'{TMP}/full{k}.pt')
    np.savez(f'{OUT}/abl_{n}.npz',pred=pred,hist=np.array(H))
""")
jobs=[['full','no_augmentation'],['square_224','raw_target','no_pretraining']]; EP=os.environ.get('P6_EP','14')
PS=[subprocess.Popen([sys.executable,f'{TMP}/train.py',TMP,OUT,'1' if FAKE else '0',EP,*j],env={**os.environ,'CUDA_VISIBLE_DEVICES':str(i)},stdout=open(f'{TMP}/log{i}.txt','w'),stderr=subprocess.STDOUT) for i,j in enumerate(jobs)]
# %%
# classical methods, computed while the networks train
IMr=np.load(f'{TMP}/im.npy',mmap_mode='r')
def leafmask(im):
    h=cv2.cvtColor(im,cv2.COLOR_RGB2HSV); bg=((h[...,0]>85)&(h[...,0]<135)&(h[...,1]>60))|((h[...,1]<45)&(h[...,2]>150)); return ~bg
def lesion(im,lm=None):
    lm=leafmask(im) if lm is None else lm; h=cv2.cvtColor(im,cv2.COLOR_RGB2HSV); return lm&((h[...,0]<27)|(h[...,0]>160))&(h[...,2]>50)
def feat(i):
    im=np.asarray(IMr[i]); lm=leafmask(im); ls=lesion(im,lm); n=max(lm.sum(),1); p=im[lm] if lm.sum()>50 else im.reshape(-1,3); hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)[lm] if lm.sum()>50 else cv2.cvtColor(im,cv2.COLOR_RGB2HSV).reshape(-1,3); lab=cv2.cvtColor(im,cv2.COLOR_RGB2LAB)[lm] if lm.sum()>50 else cv2.cvtColor(im,cv2.COLOR_RGB2LAB).reshape(-1,3)
    hs=[np.histogram(hsv[:,c],bins=b,range=r)[0]/len(hsv) for c,b,r in((0,18,(0,180)),(1,8,(0,256)),(2,8,(0,256)))]; g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY); lap=cv2.Laplacian(g,cv2.CV_32F)[lm] if lm.sum()>50 else np.zeros(2)
    return np.r_[ls.sum()/n,p.mean(0),p.std(0),lab.mean(0),lab.std(0),*hs,np.abs(lap).mean(),lap.std()]
t1=time.time(); ix=np.where(has)[0]; X=np.array([feat(i) for i in ix]); print('features',X.shape,round(time.time()-t1),'s'); y=pl[ix]; lg=lambda v:np.log((v+.002)/(1-v+.002)); inv=lambda v:np.clip(1.004/(1+np.exp(-v))-.002,0,1); f=fold[ix]
from sklearn.ensemble import RandomForestRegressor as RF, HistGradientBoostingRegressor as GB; from sklearn.linear_model import RidgeCV; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.isotonic import IsotonicRegression
P={k:np.zeros(len(ix)) for k in('Mean of training data','Colour segmentation, raw','Colour segmentation, calibrated','Ridge regression','Random forest','Gradient boosting')}
for k in range(5):
    tr,te=(f!=k)&(f!=(k+1)%5),f==k; P['Mean of training data'][te]=y[tr].mean(); P['Colour segmentation, raw'][te]=X[te,0]; P['Colour segmentation, calibrated'][te]=IsotonicRegression(out_of_bounds='clip').fit(X[tr,0],y[tr]).predict(X[te,0])
    for n,m in(('Ridge regression',make_pipeline(StandardScaler(),RidgeCV(np.logspace(-2,4,13)))),('Random forest',RF(300,min_samples_leaf=3,n_jobs=-1,random_state=0)),('Gradient boosting',GB(max_iter=300,learning_rate=.06,random_state=0))): P[n][te]=inv(m.fit(X[tr],lg(y[tr])).predict(X[te]))
rc=[p.wait() for p in PS]; [print(open(f'{TMP}/log{i}.txt').read()[-3000:]) for i in range(2)]; assert rc==[0,0],rc
# %%
NM={'full':'MobileNetV3-L, full recipe','no_augmentation':'without augmentation','no_pretraining':'without ImageNet weights','raw_target':'raw severity target','square_224':'square 224 x 224 input'}
for k in NM: P[NM[k]]=np.load(f'{OUT}/abl_{k}.npz')['pred'][ix]
for a in glob.glob(f'{IN}/**/p6_all_networks.csv',recursive=True)[:1]:
    al=pd.read_csv(a); al['k']=al.leaf_UID.astype(str)+al.date.astype(str).str.replace('-',''); al=al.drop_duplicates('k').set_index('k'); kk=ph.leaf_UID.astype(str).values[ix]+ph.date.astype(str).str.replace('-','').values[ix]
    for c,n in(('mnv3s_half','MobileNetV3-S, half res.'),('mnv3s','MobileNetV3-S'),('resnet50','ResNet-50'),('convnext_tiny','ConvNeXt-Tiny')): P[n]=al[c].reindex(kk).values/100
D=ph.iloc[ix][['plot_UID','layer','leaf_UID','date']].copy(); D['y']=100*y; D['unit']=D.plot_UID.astype(str)+'_'+D.layer.astype(str)+'_'+D.date.astype(str)
for n in P: D[n]=100*P[n]
D.to_csv(f'{OUT}/p6_methods.csv',index=False); pls=D.plot_UID.unique(); pid=D.plot_UID.map({p:i for i,p in enumerate(pls)}).values; rg=np.random.default_rng(0); BW=np.array([np.bincount(rg.integers(0,len(pls),len(pls)),minlength=len(pls)) for _ in range(1000)])
Y=D.y.values; un,ui=np.unique(D.unit.values,return_inverse=True); cnt=np.bincount(ui); ok=cnt>=8
def suff(p): return np.stack([np.bincount(pid,v,len(pls)) for v in(np.ones(len(Y)),np.abs(p-Y),(p-Y)**2,p-Y,Y,Y**2,p,p**2,p*Y)],1)
def met(S):
    n,a,s,b,sy,syy,sp,spp,spy=[S[...,i] for i in range(9)]; vy=syy/n-(sy/n)**2; vp=spp/n-(sp/n)**2; c=spy/n-sy*sp/n**2; return dict(MAE=a/n,RMSE=(s/n)**.5,bias=b/n,R2=1-s/n/vy,CCC=2*c/(vy+vp+(sy/n-sp/n)**2))
upl=D.groupby('unit').plot_UID.first().reindex(un).values
def ploterr(p,k):   # Eq. 1: var(prediction)/k + b2, averaged within plots, then over plots
    e=np.bincount(ui,p)/cnt; m=np.bincount(ui,Y)/cnt; dv=lambda v,c:np.bincount(ui,(v-c[ui])**2)/np.maximum(cnt-1,1); q=dv(p,e)/k+(e-m)**2-dv(p-Y,e-m)/cnt; return np.sqrt(pd.Series(q[ok]).groupby(upl[ok]).mean().mean())
tab={}; base=suff(D[NM['full']].values)
for n in P:
    S=suff(D[n].values); a=met(S.sum(0)); B=met(BW@S); d=met(BW@S)['MAE']-met(BW@base)['MAE']; c=lambda v:[round(float(x),2) for x in np.nanpercentile(v,[2.5,97.5])]
    tab[n]=dict(MAE=[round(float(a['MAE']),2),*c(B['MAE'])],RMSE=round(float(a['RMSE']),2),R2=round(float(a['R2']),3),CCC=round(float(a['CCC']),3),bias=round(float(a['bias']),2),dMAE_vs_full=[round(float(a['MAE']-met(base.sum(0))['MAE']),2),*c(d)],plot1=round(float(ploterr(D[n].values,1)),2),plot4=round(float(ploterr(D[n].values,4)),2))
show('METHODS',tab)
bins=[0,1,5,20,50,100.1]; bl=['0-1','1-5','5-20','20-50','>50']; D['bin']=pd.cut(D.y,bins,labels=bl,right=False); show('N_BY_BIN',D.bin.value_counts().to_dict()); show('MAE_BY_BIN',{n:(D[n]-D.y).abs().groupby(D.bin).mean().round(2).to_dict() for n in P}); show('BIAS_BY_BIN',{n:(D[n]-D.y).groupby(D.bin).mean().round(2).to_dict() for n in P})
import torch,torchvision.models as tv
def cost(m,sz):
    M=[0]; hk=[l.register_forward_hook(lambda s,i,o:M.__setitem__(0,M[0]+(o.numel()*s.in_channels//s.groups*s.kernel_size[0]*s.kernel_size[1] if isinstance(s,torch.nn.Conv2d) else o.numel()*s.in_features))) for l in m.modules() if isinstance(l,(torch.nn.Conv2d,torch.nn.Linear))]
    m.eval(); x=torch.zeros(1,3,*sz); torch.set_num_threads(1)
    with torch.no_grad(): m(x); g=M[0]/1e9; [h.remove() for h in hk]; t=[]; [(lambda s:(m(x),t.append(time.time()-s)))(time.time()) for _ in range(12)]
    return dict(GMACs=round(g,2),cpu_ms=round(1000*float(np.median(t[2:])),0),params_M=round(sum(p.numel() for p in m.parameters())/1e6,1))
show('COST',{'MobileNetV3-S, half res.':cost(tv.mobilenet_v3_small(),(64,448)),'MobileNetV3-S':cost(tv.mobilenet_v3_small(),(128,896)),'MobileNetV3-L':cost(tv.mobilenet_v3_large(),(128,896)),'ResNet-50':cost(tv.resnet50(),(128,896)),'ConvNeXt-Tiny':cost(tv.convnext_tiny(),(128,896))})
# %%
# figure: dataset
gi=lambda i:np.where(ix==i)[0][0]
def rowimg(ax,im,t=None,x=None):
    ax.imshow(im,aspect='auto'); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    if t: ax.set_ylabel(t,rotation=0,ha='right',va='center',fontsize=7)
g=ph[has].groupby('leaf_UID').placl.agg(['min','max','size']); g=g[(g['size']>=(10 if not FAKE else 2))&(g['min']<(.02 if not FAKE else 1))]; lf=(g['max']-.6).abs().idxmin(); s=ph[has&(ph.leaf_UID==lf).values].sort_values('date'); s=s.iloc[np.linspace(0,len(s)-1,6).round().astype(int)]
fig,ax=plt.subplots(6,2,figsize=(7.2,3.3),gridspec_kw=dict(hspace=.12,wspace=.28))
for a,(i,r) in zip(ax[:,0],s.iterrows()): rowimg(a,fetch(i),f"{pd.to_datetime(str(r.date)).strftime('%d %b')}\n{100*r.placl:.1f}%")
rg=np.random.default_rng(1); lv=[]
for lo,hi in((0,.002),(.01,.03),(.05,.1),(.2,.3),(.45,.6),(.8,1.01)):
    c=np.where(has&(pl>=lo)&(pl<hi))[0]; lv.append(int(rg.choice(c)) if len(c) else int(np.where(has)[0][np.argmax(pl[has])]))
for a,i in zip(ax[:,1],lv): rowimg(a,fetch(i),f'{100*pl[i]:.1f}%')
ax[0,0].set_title('(a) One leaf over time',loc='left'); ax[0,1].set_title('(b) Six leaves, from healthy to dead',loc='left'); fig.savefig(f'{OUT}/figA_dataset.png'); plt.close(fig)
# figure: preprocessing and augmentation
c=np.where(has&(pl>.15)&(pl<.4))[0]; i=int(np.random.default_rng(2).choice(c)); r=ph.iloc[i]; cr=fetch(i,'overlay'); pv=fetch(i); rs=cv2.resize(pv,(W,H),interpolation=cv2.INTER_AREA); sg=fetch(i,'seg',True); print('example',r.leaf_UID,r.file_id,pl[i],None if cr is None else cr.shape,pv.shape,None if sg is None else (sg.shape,np.unique(sg)[:12].tolist()))
def au(x,b,c_,o,fl): z=np.clip((x/255.)*b*np.array(c_)+o,0,1); return (z[:,::-1] if 'h' in fl else z)[::-1 if 'v' in fl else 1]
fig=plt.figure(figsize=(7.2,3.9)); gs=fig.add_gridspec(6,2,width_ratios=[1,1.15],hspace=.55,wspace=.08); a=fig.add_subplot(gs[:,0]); a.imshow(cr if cr is not None else pv); a.axis('off'); a.set_title('(a) Field photo with detected marks and region',loc='left')
for q,(t,im) in enumerate((('(b) Aligned leaf section',pv),(f'(c) Resized to {H} x {W} pixels',rs),('(d) Augmented: brighter, flipped left-right',au(rs,1.25,(1.05,1,.95),.05,'h')),('(e) Augmented: darker, flipped top-bottom',au(rs,.75,(.95,1,1.05),-.03,'v')),('(f) Leaf mask by colour',np.where(leafmask(rs)[...,None],rs,255)),('(g) Lesion mask by colour',np.where(lesion(rs)[...,None],np.array([214,39,40]),(rs*.5+127).astype('uint8'))))): b=fig.add_subplot(gs[q,1]); rowimg(b,im); b.set_title(t,loc='left')
fig.savefig(f'{OUT}/figB_preprocessing.png'); plt.close(fig)
# figure: input to output
def model(k):
    m=tv.mobilenet_v3_large(weights=None); m.classifier[3]=torch.nn.Linear(1280,1); m.load_state_dict(torch.load(f'{TMP}/full{k}.pt',map_location='cpu')); return m.eval()
MO={}
def cam(i):
    k=int(fold[i]); m=MO.setdefault(k,model(k)); x=(torch.from_numpy(np.array(IMr[i])).permute(2,0,1)[None].float()/255-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
    A=m.features(x); A.retain_grad(); m.classifier(torch.flatten(m.avgpool(A),1)).sum().backward(); c=torch.relu((A.grad.mean((2,3),keepdim=True)*A).sum(1))[0].detach().numpy(); return cv2.resize(c/(c.max()+1e-9),(W,H))
fp=P[NM['full']]; er=np.abs(fp-y); sel=[]
for qv in(.02,.08,.2,.4,.7): c=np.argsort(np.abs(y-qv))[:40]; sel.append(int(ix[c[np.argsort(er[c])[len(c)//2]]]))
worst=[int(ix[np.argmax(fp-y)]),int(ix[np.argmin(fp-y)])]; rows_=sel+worst
fig,ax=plt.subplots(len(rows_),4,figsize=(7.4,4.3),gridspec_kw=dict(hspace=.2,wspace=.03)); 
for q,i in enumerate(rows_):
    im=np.array(IMr[i]); cm=cam(i); sg=fetch(i,'seg',True); hm=(plt.cm.inferno(cm)[...,:3]*255); rowimg(ax[q,0],im,f"Reference {100*pl[i]:.1f}%\nPredicted {100*fp[gi(i)]:.1f}%"+('' if q<5 else '\n(largest error)')); rowimg(ax[q,1],(.45*im+.55*hm).astype('uint8')); rowimg(ax[q,2],np.where(lesion(im)[...,None],np.array([214,39,40]),(im*.5+127).astype('uint8')))
    if sg is not None:
        s2=sg[...,0] if sg.ndim==3 else sg; print('symptom map values',np.unique(s2,return_counts=True)); s2=cv2.resize(s2.astype('uint8'),(1200,max(1,int(1200*s2.shape[0]/s2.shape[1]))),interpolation=cv2.INTER_NEAREST); rowimg(ax[q,3],plt.cm.tab10(np.searchsorted(np.unique(s2),s2)%10)[...,:3])
    else: ax[q,3].axis('off')
for a,t in zip(ax[0],('(a) Input','(b) Grad-CAM','(c) Colour segmentation','(d) Authors\' symptom map')): a.set_title(t,loc='left')
fig.savefig(f'{OUT}/figC_input_output.png'); plt.close(fig)
# figure: accuracy
nets=[n for n in('MobileNetV3-S','MobileNetV3-L, full recipe','ResNet-50','ConvNeXt-Tiny','Random forest','Colour segmentation, calibrated') if n in P]; fig,ax=plt.subplots(2,3,figsize=(7.2,4.9),sharex=True,sharey=True)
for a,n in zip(ax.flat,nets): h=a.hexbin(D.y,D[n],gridsize=45,bins='log',cmap='viridis',mincnt=1,extent=(0,100,0,100)); a.plot([0,100],[0,100],color='#C8553D',lw=.9); a.set_title(n.replace(', full recipe','').replace('Colour segmentation, calibrated','Colour segmentation'),loc='left'); a.text(4,90,f"MAE {tab[n]['MAE'][0]:.2f}\nCCC {tab[n]['CCC']:.3f}",va='top')
fig.supxlabel('Reference severity (%)',fontsize=8); fig.supylabel('Predicted severity (%)',fontsize=8); fig.colorbar(h,ax=ax,label='Photos per cell',shrink=.7); fig.savefig(f'{OUT}/figD_scatter.png'); plt.close(fig)
fig,ax=plt.subplots(1,3,figsize=(7.2,2.4)); hh=np.load(f'{OUT}/abl_full.npz')['hist']; ep=np.arange(1,int(hh[:,1].max())+1)
for col,c,l in((2,'#3A7CA5','training'),(3,'#C8553D','held-out plots')): v=np.stack([hh[hh[:,0]==k][:,col] for k in range(5)]); ax[0].plot(ep,v.mean(0),color=c,label=l,ls='-' if col==2 else '--'); ax[0].fill_between(ep,v.min(0),v.max(0),color=c,alpha=.2)
ax[0].set_xlabel('Epoch'); ax[0].set_ylabel('Smooth-L1 loss'); ax[0].set_yscale('log'); ax[0].legend(frameon=False); ax[0].set_title('(a) Training',loc='left')
for n,c,mk,ls in(('MobileNetV3-L, full recipe','#222222','o','-'),('Random forest','#3A7CA5','s','--'),('Colour segmentation, calibrated','#E0A458','^',':')):
    e=D[n]-D.y; ax[1].plot(bl,e.abs().groupby(D.bin).mean().reindex(bl),color=c,marker=mk,ls=ls,label=n.replace(', full recipe','').replace(', calibrated',''),ms=4); ax[2].plot(bl,e.groupby(D.bin).mean().reindex(bl),color=c,marker=mk,ls=ls,ms=4)
ax[1].set_ylabel('Mean absolute error (points)'); ax[2].set_ylabel('Mean error (points)'); ax[2].axhline(0,color='#999999',lw=.7); ax[1].legend(frameon=False,fontsize=7); ax[1].set_title('(b) Error by severity',loc='left'); ax[2].set_title('(c) Bias by severity',loc='left'); [a.set_xlabel('Reference severity (%)') for a in ax[1:]]; fig.tight_layout(); fig.savefig(f'{OUT}/figE_training_error.png'); plt.close(fig)
# figure: plots over time
u=D.groupby(['plot_UID','layer','date']).agg(y=('y','mean'),n=('y','size')).reset_index(); u=u[u.n>=8]; u['date']=pd.to_datetime(u.date.astype(str)); fig,ax=plt.subplots(1,2,figsize=(7.2,2.6)); 
for a,yr in zip(ax,sorted(u.date.dt.year.unique())[:2]):
    q=u[u.date.dt.year==yr]
    for _,z in q.groupby(['plot_UID','layer']): a.plot(z.date,z.y,color='#9DB4C0',lw=.6,alpha=.7)
    m=q.groupby('date').y.agg(['mean','size']); m=m[m['size']>=5]; a.plot(m.index,m['mean'],color='#C8553D',lw=2); a.set_title(f'{yr} season',loc='left'); a.set_ylabel('Plot severity (%)'); a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%d %b')); a.tick_params(axis='x',rotation=30)
ax[0].plot([],[],color='#9DB4C0',label='one plot'); ax[0].plot([],[],color='#C8553D',lw=2,label='mean of all plots'); ax[0].legend(frameon=False); fig.tight_layout(); fig.savefig(f'{OUT}/figF_time_courses.png'); plt.close(fig)
json.dump(REP,open(f'{OUT}/nb12_report.json','w'),indent=1,default=str); print('P6REPORT12 done')
# %%
# maize: is one raw drone photo available from the public repository (USDA Ag Data Commons)?
if not FAKE:
    try:
        L=json.load(urllib.request.urlopen('https://api.figshare.com/v2/articles/34890802',timeout=60)); print(L['title'],L.get('license')); print([(x['name'],round(x['size']/1e6,1),x['download_url']) for x in L['files']][:12],len(L['files']))
    except Exception as e: print('maize images not reachable:',repr(e)[:300])
