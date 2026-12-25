"""Accuracy of the nine published maize networks on unseen years (Table 6, Section 3.1) and Figs. 3 and 10.
Usage: python maize/accuracy_and_figures.py <path to uav4slb>   (figures are saved in the current folder)
"""
import sys
R=sys.argv[1].rstrip('/')+'/'   # path to a clone of github.com/GageLab/uav4slb
import pandas as pd,numpy as np,glob,os,pathlib,time,json
K=['year','field','date']
d=pd.read_csv(R+'data/labels/full_dataset.csv')
for c in('date','flight_date'): d[c]=pd.to_datetime(d[c],format='%m/%d/%y')
d['uid']=d.year.astype(str)+d.field+'_'+d['plot'].astype(str);mods=[]
for f in sorted(glob.glob(R+'experiments/*/predictions/')):
    k=f.split('/')[-3].replace('_cv0','');q=pd.concat([pd.read_csv(x) for x in sorted(glob.glob(f+'fold_*_test_predictions.csv'))]).drop_duplicates('image_filename').set_index('image_filename').predicted
    d[k]=d.image_filename.map(q);mods.append(k)
fd=d.groupby(K).ngroup().values;nf=fd.max()+1;rg=np.random.default_rng(0);BW=np.array([np.bincount(rg.integers(0,nf,nf),minlength=nf) for _ in range(2000)]);Y=d.score.values
def suff(p): return np.stack([np.bincount(fd,v,nf) for v in(np.ones(len(Y)),np.abs(p-Y),(p-Y)**2,p-Y,Y,Y**2,p,p**2,p*Y)],1)
def met(S):
    n,a,s,b,sy,syy,sp,spp,spy=[S[...,i] for i in range(9)];vy=syy/n-(sy/n)**2;vp=spp/n-(sp/n)**2;c=spy/n-sy*sp/n**2;return dict(MAE=a/n,RMSE=(s/n)**.5,bias=b/n,R2=1-s/n/vy,CCC=2*c/(vy+vp+(sy/n-sp/n)**2),r=c/np.sqrt(vy*vp))
base=suff(d.eva02_base.values);T=[]
for k in mods+['mean']:
    p=d[k].values if k!='mean' else np.array([d.score[d.year!=y].mean() for y in d.year]);S=suff(p);a=met(S.sum(0));B=met(BW@S);dd=B['RMSE']-met(BW@base)['RMSE'];ci=np.nanpercentile
    T.append((k,*[round(float(a[m]),3) for m in('MAE','RMSE','bias','R2','CCC','r')],[round(float(x),2) for x in ci(B['RMSE'],[2.5,97.5])],round(float(a['RMSE']-met(base.sum(0))['RMSE']),2),[round(float(x),2) for x in ci(dd,[2.5,97.5])]))
print(pd.DataFrame(T,columns=['net','MAE','RMSE','bias','R2','CCC','r','RMSE_ci','dRMSE','d_ci']).to_string())
d['bin']=pd.cut(d.score,[0,2.75,4.75,6.75,9.1],labels=['1-2.5','3-4.5','5-6.5','7-9'])
print(d.bin.value_counts().to_dict());print(pd.DataFrame({k:(d[k]-d.score).abs().groupby(d.bin,observed=True).mean() for k in mods}).round(2).to_string());print('EVA bias by bin',(d.eva02_base-d.score).groupby(d.bin,observed=True).mean().round(2).to_dict())
print('EVA MAE by |offset|',(d.eva02_base-d.score).abs().groupby(d.signed_days_diff.abs()).mean().round(2).to_dict());print('by year RMSE',((d.eva02_base-d.score)**2).groupby(d.year).mean().pow(.5).round(2).to_dict())

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'axes.titlesize':9,'axes.labelsize':9,'axes.titlelocation':'left','axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'savefig.dpi':400,'savefig.bbox':'tight'})
panel_letter=lambda a,l,dx=-.18: a.text(dx,1.04,l,transform=a.transAxes,fontsize=10,fontweight='bold')

rg=np.random.default_rng(0)
s=d.drop_duplicates(['uid','date'])
s=s.sort_values(['uid','date']); st=s.groupby('uid').date.transform('size'); s2=s[st>=2].copy()
s2['set']=s2.groupby('uid').date.transform(lambda v:'|'.join(v.dt.strftime('%m%d')))
FL=[k for k,g in s2.groupby(['year','field']) if g.uid.nunique()>=30]
fig,ax=plt.subplots(1,5,figsize=(7.2,2.5),sharey=True)
for a,(y,f) in zip(ax,FL):
    q=s2[(s2.year==y)&(s2.field==f)]; q=q.assign(t=(q.date-s[(s.year==y)&(s.field==f)].date.min()).dt.days)
    for u in rg.choice(q.uid.unique(),50,replace=False): z=q[q.uid==u]; a.plot(z.t,z.score,color='#9DB4C0',lw=.5,alpha=.7)
    for _,g in q.groupby('set'):
        if g.uid.nunique()>=30: m=g.groupby('t').score.mean(); a.plot(m.index,m,color='#C8553D',lw=1.6,marker='o',ms=3)
    a.set_title(f'{y}, {f}'); a.set_ylim(.5,9.5); a.set_xlim(-1,31); a.set_xticks([0,10,20,30])
ax[0].set_ylabel('Expert score (9 = healthy)'); ax[2].set_xlabel('Days since the first scoring of the field'); ax[4].plot([],[],color='#9DB4C0',label='one plot'); ax[4].plot([],[],color='#C8553D',marker='o',ms=3,label='group mean'); ax[4].legend(loc='lower left',bbox_to_anchor=(-.05,-.02)); fig.tight_layout(w_pad=.4)
fig.savefig('fig_maize_time.png'); plt.close(fig)
fig,ax=plt.subplots(1,3,figsize=(7.2,2.6)); h=ax[0].hexbin(d.score,d.eva02_base,gridsize=(17,14),bins='log',cmap='viridis',mincnt=1,extent=(1,9,1,9)); ax[0].plot([1,9],[1,9],color='#C8553D',lw=1); ax[0].set_xlabel('Expert score'); ax[0].set_ylabel('Predicted score'); ax[0].set_title('EVA-02-B, unseen years'); fig.colorbar(h,ax=ax[0],label='Images per cell')
B=['1-2.5','3-4.5','5-6.5','7-9']
for k,l,c,mk,ls in(('eva02_base','EVA-02-B','#222222','o','-'),('convnextv2_large','ConvNeXt V2-L','#3A7CA5','s','--'),('dinov2_vits14','DINOv2 ViT-S','#E0A458','^',':')): ax[1].plot(B,(d[k]-d.score).abs().groupby(d.bin,observed=True).mean().reindex(B),color=c,marker=mk,ls=ls,ms=4,label=l); ax[2].plot(B,(d[k]-d.score).groupby(d.bin,observed=True).mean().reindex(B),color=c,marker=mk,ls=ls,ms=4)
ax[1].set_ylabel('Mean absolute error'); ax[1].set_ylim(0,2.1); ax[1].legend(loc='upper right'); ax[1].set_title('Error by class'); ax[2].axhline(0,color='#999999',lw=.7); ax[2].set_ylabel('Mean error'); ax[2].set_title('Bias by class'); [a.set_xlabel('Expert score') for a in ax[1:]]; [panel_letter(a,l,dx=-.3) for a,l in zip(ax,'abc')]; fig.tight_layout(w_pad=.8)
fig.savefig('fig_maize_accuracy.png'); plt.close(fig)
