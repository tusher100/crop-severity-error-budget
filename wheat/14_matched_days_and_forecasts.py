# %% [markdown]
# # Paper 6 - Notebook 14: wheat checks after review
# Fixed before running. CPU only. Inputs: outputs of notebooks 10 (p6_all_networks.csv) and 12 (p6_methods.csv, abl_full.npz).
# A. Same-day error on the plot-days that also have a visit 7 days later (same set as the 7-day budget), beside the value for all plot-days.
# B. What is one photo worth? Raw reading, reading combined with the mean of the training plots (weights fitted on other plots), and the mean alone.
# C. Forecasts without a new visit, fitted on the other season only: mean change; the same growth rate on the logit scale; linear regression on severity and day of year. Same dates, photos and target as the revisit test of notebook 10.
# D. Numbers behind Figs. 7, 8 and 11 as text.
# %%
import glob, os, json, numpy as np, pandas as pd
OUT=os.environ.get('P6_OUT','/kaggle/working'); IN=os.environ.get('P6_IN','/kaggle/input'); REP={}
fd=lambda n:sorted(glob.glob(f'{IN}/**/{n}',recursive=True))[0]
d=pd.read_csv(fd('p6_all_networks.csv')); d['date']=pd.to_datetime(d.date.astype(str)); NET=[c for c in('mnv3s_half','mnv3s','mnv3_large','resnet50','convnext_tiny') if c in d]; print(d.shape,NET)
def show(n,t): REP[n]=t; print('\n==',n); [print(k,v) for k,v in t.items()]
def parts(q,h=7):
    R=[]
    for (pl,l),a in q.groupby(['plot_UID','layer']):
        Y=a.pivot_table(index='date',columns='leaf_UID',values='y'); E=a.assign(e=a.p-a.y).pivot_table(index='date',columns='leaf_UID',values='e'); dd=Y.index
        for t in dd:
            y,e=Y.loc[t].dropna(),E.loc[t].dropna(); n=len(y)
            if n<8: continue
            r=dict(plot=pl,layer=l,date=t,sev=y.mean(),vs=y.var(ddof=1),ve=e.var(ddof=1),em=e.mean(),ev=e.var(ddof=1)/n,cov=np.cov(y,e)[0,1],g=np.nan,gv=np.nan,later=np.nan); c=[u for u in dd if abs((u-t).days-h)<=1]
            if c:
                u=min(c,key=lambda u:abs((u-t).days-h)); z=(Y.loc[u]-Y.loc[t]).dropna()
                if len(z)>=8: r['g']=z.mean(); r['gv']=z.var(ddof=1)/len(z); r['later']=Y.loc[u].mean()
            R.append(r)
    return pd.DataFrame(R)
def e0(q,change=0.):   # Eq. 1, pooled over plot-days, as in the 7-day budget
    b=max((q.em**2-q.ev).mean(),0); o={}
    for k in(1,4,8):
        s=q.vs.mean()/k; T=s+max(q.ve.mean()/k+b+2*q['cov'].mean()/k,-s); o[f'{k}ph']=T**.5; o[f'{k}ph_7days']=(T+max((q.g**2-q.gv).mean(),0))**.5; o[f'{k}ph_perfect_cut']=100*(1-(s/T)**.5)
    o['sampling']=q.vs.mean(); o['change']=(q.g**2-q.gv).mean(); o['mean_severity']=q.sev.mean(); return o
def e0plot(q):         # Eq. 1, averaged within plots first (Tables 3, 5 and 7)
    P=q.assign(b2=q.em**2-q.ev).groupby('pid')[['vs','ve','b2','cov']].mean().mean(); return {f'{k}ph':(P.vs/k+max(P.ve/k+max(P.b2,0)+2*P['cov']/k,-P.vs/k))**.5 for k in(1,4,8)}
def ci(Q,fn,n=1000):
    G=[x for _,x in Q.groupby('plot')]; r=np.random.default_rng(0); B=pd.DataFrame([fn(pd.concat([G[i].assign(pid=j) for j,i in enumerate(r.integers(0,len(G),len(G)))],ignore_index=True)) for _ in range(n)]); p=fn(Q.assign(pid=Q['plot']))
    return {k:[round(float(v),2),*[round(float(x),2) for x in np.nanpercentile(B[k],[2.5,97.5])]] for k,v in p.items()}
# %%
# A. matched plot-days
for k in NET:
    Q=parts(d.assign(p=d[k])).reset_index(drop=True); G=Q.dropna(subset=['g']); G=G[G.groupby('date').g.transform('size')>=4]; rest=Q.drop(G.index); G=G.reset_index(drop=True)
    n=1000 if k=='mnv3_large' else 200
    show('SAMEDAY_'+k,dict(n_all=len(Q),n_matched=len(G),all_by_plot=ci(Q,e0plot,n),all_pooled={a:b for a,b in ci(Q,e0,n).items() if '7days' not in a and a!='change'},matched_pooled=ci(G,e0,n),matched_by_plot=ci(G,e0plot,n)))
    if k=='mnv3_large': show('SETS',dict(all=Q.sev.describe().round(2).to_dict(),matched=G.sev.describe().round(2).to_dict(),not_matched=rest.sev.describe().round(2).to_dict(),later_on_matched=round(float(G.later.mean()),2),mean_change=round(float(G.g.mean()),2),change_by_year=G.groupby(G.date.dt.year).g.mean().round(2).to_dict())); QA,GA=Q,G
# %%
# B. value of one photo. target: mean of the OTHER leaves of the plot-day; its sampling variance is subtracted
z=d.copy(); z['p']=z.mnv3_large; z['u']=z.plot_UID.astype(str)+'_'+z.layer.astype(str)+'_'+z.date.astype(str); g=z.groupby('u').y; z['n']=g.transform('size'); z=z[z.n>=8].copy(); g=z.groupby('u').y
z['o']=(g.transform('sum')-z.y)/(z.n-1); z['tv']=z.groupby('u').y.transform(lambda v:v.var(ddof=1))/(z.n-1); z['w']=1/z.n; mk=set(zip(GA['plot'],GA.layer,GA.date)); z['matched']=[t in mk for t in zip(z.plot_UID,z.layer,z.date)]
def value(z):
    z=z.copy(); z['wt']=z.w/z.groupby('plot_UID').w.transform('sum'); z['mean']=0.; z['lin']=0.; z['wa']=0.
    for f in z.fold.unique():
        a,b=z.fold!=f,z.fold==f; t=z[a]; m=np.average(t.o,weights=t.wt); mp=np.average(t.p,weights=t.wt); s=np.average((t.p-mp)*(t.o-m),weights=t.wt)/np.average((t.p-mp)**2,weights=t.wt); z.loc[b,'mean']=m; z.loc[b,'lin']=m+s*(z.p[b]-mp); z.loc[b,'wa']=s
    return z
def vs(z,ix=None):
    e={k:((z[k]-z.o)**2-z.tv) for k in('p','mean','lin')}; return pd.DataFrame({**{k:v*z.wt for k,v in e.items()},'plot':z.plot_UID}).groupby('plot').sum()
for nm,q in(('all',z),('matched',z[z.matched])):
    v=value(q); S=vs(v); r=np.random.default_rng(0); f=lambda s:np.sqrt(np.maximum(s.mean(-2),0)); B=f(S.values[r.integers(0,len(S),(2000,len(S)))]); p=f(S.values); c=lambda x:[round(float(a),2) for a in np.percentile(x,[2.5,97.5])]
    show('ONE_PHOTO_'+nm,{**{k:[round(float(p[i]),2),*c(B[:,i])] for i,k in enumerate(('raw photo','mean only','photo combined with mean'))},'mean minus combined':[round(float(p[1]-p[2]),2),*c(B[:,1]-B[:,2])],'raw minus combined':[round(float(p[0]-p[2]),2),*c(B[:,0]-B[:,2])],'weight of the photo':v.groupby('fold').wa.first().round(2).tolist()})
# %%
# C. forecasts from the other season, no new visit
lg=lambda v:np.log((v+.5)/(100.5-v)); il=lambda v:np.clip(101/(1+np.exp(-v))-.5,0,100); GA['year']=GA.date.dt.year; FC={}
for y in sorted(GA.year.unique()):
    t=GA[GA.year!=y]
    if len(t)<10: continue
    X=np.c_[np.ones(len(t)),t.sev,t.date.dt.dayofyear]; FC[y]=dict(mean=t.g.mean(),rate=(lg((t.sev+t.g).clip(0,100))-lg(t.sev)).mean(),beta=np.linalg.lstsq(X,t.g.values,rcond=None)[0])
print({y:{k:np.round(v,3).tolist() for k,v in f.items()} for y,f in FC.items()})
def fore(a,t):
    f=FC[t.year]; a=np.asarray(a,float); return dict(f_mean=np.clip(a+f['mean'],0,100),f_logit=il(lg(np.clip(a,0,100))+f['rate']),f_linear=np.clip(a+f['beta'][0]+f['beta'][1]*a+f['beta'][2]*t.dayofyear,0,100))
# best case: reference severity of the plot today, all 618 plot-days
R0=pd.DataFrame([dict(date=r.date,none=r.g**2-r.gv,**{k:(v-r.sev-r.g)**2-r.gv for k,v in fore(r.sev,r.date).items()}) for r in GA.itertuples()]); S=R0.groupby('date').agg(['sum','size']); u=list(R0.columns[1:]); M=np.stack([S[(k,'sum')].values for k in u],1); w=S[(u[0],'size')].values; r=np.random.default_rng(0); I=r.integers(0,len(w),(2000,len(w))); B=M[I].sum(1)/w[I].sum(1)[:,None]
show('FORECAST_change_left',{k:[round(float(M[:,i].sum()/w.sum()),1),*np.percentile(B[:,i],[2.5,97.5]).round(1).tolist()] for i,k in enumerate(u)})
NS=(1,3,5); C=['asis','no_photo','true_shift','f_mean','f_logit','f_linear',*[f'add{n}' for n in NS],*[f'later{n}' for n in NS]]
def test(k,R=200,kph=4):
    rg=np.random.default_rng(0); U={}; rows=[]
    for (pl,l),a in d.assign(p=d[k]).groupby(['plot_UID','layer']):
        Y=a.pivot_table(index='date',columns='leaf_UID',values='y'); P=a.pivot_table(index='date',columns='leaf_UID',values='p')
        for t in Y.index:
            c=[u for u in Y.index if abs((u-t).days-7)<=1]
            if not c: continue
            u=min(c,key=lambda u:abs((u-t).days-7)); ok=(Y.loc[t].notna()&Y.loc[u].notna()).values
            if ok.sum()>=8: U.setdefault(t,[]).append((P.loc[t].values[ok],P.loc[u].values[ok],Y.loc[t].values[ok],Y.loc[u].values[ok]))
    for t,L in U.items():
        N=len(L)
        if N<8 or t.year not in FC: continue
        tr=np.mean([x[3].mean()-x[2].mean() for x in L]); acc=np.zeros(len(C))
        for _ in range(R):
            A=[];A2=[];T=[]
            for p1,p2,y1,y2 in L: o=rg.permutation(len(y1)); o2=rg.permutation(len(y1)); A.append(p1[o[:kph]].mean()); A2.append(p2[o2[:kph]].mean()); T.append(y2[o[kph:]].mean())
            A,A2,T=map(np.array,(A,A2,T)); ix=rg.permutation(N); m=lambda q,o=slice(None):((q[o]-T[o])**2).mean(); F=fore(A,t); v=[m(A),0,m(np.clip(A+tr,0,100)),m(F['f_mean']),m(F['f_logit']),m(F['f_linear'])]
            v+=[m(np.clip(A+(A2-A)[ix[:n]].mean(),0,100),ix[n:]) for n in NS]+[m(np.full(N,A2[ix[:n]].mean()),ix[n:]) for n in NS]; acc+=v
        rows.append((t,N,*(acc/R)))
    return pd.DataFrame(rows,columns=['date','N',*C])
T=test('mnv3_large'); v,w=T[C].values,T.N.values; r=np.random.default_rng(1); f=lambda ix:np.sqrt((v[ix]*w[ix][...,None]).sum(-2)/w[ix].sum(-1)[...,None]); p=f(np.arange(len(T))); B=f(r.integers(0,len(T),(5000,len(T)))); c=lambda x:[round(float(a),2) for a in np.percentile(x,[2.5,97.5])]; j=C.index
show('FORECAST_vs_revisit',{'dates':len(T),**{k:[round(float(p[j(k)]),2),*c(B[:,j(k)])] for k in C if k!='no_photo'},**{f'{k} minus {q}':[round(float(p[j(k)]-p[j(q)]),2),*c(B[:,j(k)]-B[:,j(q)])] for k in('f_mean','f_logit','f_linear') for q in('asis','add5','add3')}})
show('FORECAST_by_year',{int(y):{k:round(float(np.sqrt(np.average(q[k],weights=q.N))),2) for k in('asis','f_mean','f_logit','f_linear','add5','true_shift')} for y,q in T.groupby(T.date.dt.year)})
# %%
# D. numbers behind figures 7, 8 and 11
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D=pd.read_csv(fd('p6_methods.csv')); hh=np.load(fd('abl_full.npz'))['hist']; nm={'MobileNetV3-S':'S','MobileNetV3-L, full recipe':'L','ResNet-50':'R','ConvNeXt-Tiny':'C','Random forest':'F','Colour segmentation, calibrated':'K'}; print('\nFIG7')
for n,s in nm.items():
    h=plt.hexbin(D.y,D[n],gridsize=45,mincnt=1,extent=(0,100,0,100)); o=h.get_offsets(); print('@7',s,' '.join(f'{x*10:.0f},{y*10:.0f},{int(a)}' for (x,y),a in zip(o,h.get_array()))); plt.close('all')
for col in(2,3): v=np.stack([hh[hh[:,0]==k][:,col] for k in range(5)]); print('@8',col,'mean',v.mean(0).round(4).tolist(),'min',v.min(0).round(4).tolist(),'max',v.max(0).round(4).tolist())
bl=['0-1','1-5','5-20','20-50','>50']; b=pd.cut(D.y,[0,1,5,20,50,100.1],labels=bl,right=False)
for n,s in nm.items(): e=D[n]-D.y; print('@8b',s,'mae',e.abs().groupby(b,observed=False).mean().round(2).tolist(),'bias',e.groupby(b,observed=False).mean().round(2).tolist())
u=D.groupby(['plot_UID','layer','date']).agg(y=('y','mean'),n=('y','size')).reset_index(); u=u[u.n>=8]; u['date']=pd.to_datetime(u.date.astype(str))
for i,((p_,l),z_) in enumerate(u.groupby(['plot_UID','layer'])):
    for y,q in z_.groupby(z_.date.dt.year): print('@11',y,' '.join(f'{a},{100*b_:.0f}' for a,b_ in zip(q.date.dt.dayofyear,q.y)))
json.dump(REP,open(f'{OUT}/nb14_report.json','w'),indent=1,default=str); print('P6REPORT14 done')
