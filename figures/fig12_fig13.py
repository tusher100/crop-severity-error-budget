"""Figs. 12 and 13. The numbers are typed in from the outputs of the analysis scripts: wheat from wheat/09, 10, 11 and 14, maize from the maize folder.
Usage: python figures/fig12_fig13.py   (figures are saved in the current folder)
"""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'axes.titlesize':9,'axes.labelsize':9,'axes.titlelocation':'left','axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'pdf.fonttype':42,'savefig.bbox':'tight'})
panel_letter=lambda a,l,dx=-.18: a.text(dx,1.04,l,transform=a.transAxes,fontsize=10,fontweight='bold')
import numpy as np
G='#C8553D';S='#3A7CA5';M='#222222';N='#8A8A8A'
W=[('Disease change, 7 days',151.9,103.8,220.9,G,'o'),('  after removing date mean',44.6,31.8,58.3,G,'s'),('  after date, leaf layer, treatment',48.8,23.6,57.5,G,'D'),('  after forecast from the other season',46.5,31.9,66.7,G,'v'),('Leaf sampling, 1 photo',9.4,5.7,15.5,S,'^'),('Network, 1 photo',0.64,0.37,1.09,M,'X')]
Z=[('Disease change, 7 days',2.46,.45,3.90,G,'o'),('  after removing field-day mean',-.11,-.28,.02,G,'s'),('after forecast from\nthe other years',.72,-.23,1.39,G,'v'),('Network, all',.34,.18,.45,M,'X'),('Network, after removing\nfield-day mean',.27,.10,.37,M,'P'),('One human rater',.38,None,None,N,'v')]
C=[('Maize, 7 days',[3,5,10,20,50],[90,94,97,98,99],[79,85,93,96,98],[91,95,97,99,99],'#C8553D','o','-'),('Maize, 10 days',[3,5,10,20,50],[88,95,96,98,99],[85,92,95,98,99],[91,96,98,98,100],'#E0A458','s','--'),('Wheat, 7 days',[1,2,3,5],[16.4,53.6,66.6,76.9],[-.3,43.9,59.9,72.2],[27.8,60.1,71.2,80.3],'#3A7CA5','^','-')]
R=[('7 days later',[12.6]*5,[10.9]*5,[14.6,14.6,14.5,14.5,14.6],'#C8553D','o'),('7 days later, trend known',[7.2,7.2,7.2,7.2,7.3],[5.9]*5,[8.1,8.1,8.0,8.1,8.1],'#E0A458','s'),('Same day',[2.8,2.8,2.7,2.8,2.85],[2.2,2.2,2.1,2.2,2.2],[3.55,3.56,3.4,3.5,3.5],'#3A7CA5','^')]
W[1]=('after removing date mean',)+W[1][1:]; W[3]=('after forecast from\nthe other season',)+W[3][1:]; W[2]=('after removing date, leaf\nlayer and treatment means',)+W[2][1:]; Z[1]=('after removing\nfield-day mean',)+Z[1][1:]; Z[4]=('Network, after\nremoving mean',)+Z[4][1:]
fig,ax=plt.subplots(1,2,figsize=(6.6,3.0))
for a,D,t,xl,xm,off in((ax[0],W,'Wheat, close-up leaf photos','Squared error (points²)',(-8,250),9),(ax[1],Z,'Maize, drone photos','Squared error (score units²)',(-.6,4.7),.17)):
    for i,(l,v,lo,hi,c,m) in enumerate(D):
        y=len(D)-1-i
        if lo is not None: a.plot([lo,hi],[y,y],color=c,lw=1.4,zorder=2)
        a.plot(v,y,marker=m,color=c,ms=6,ls='none',zorder=3); a.text(max(hi if hi is not None else v,v+off*(.6 if lo is None or hi<2 else 0))+off,y,f'{v:.3g}'.replace('-','−'),va='center',fontsize=8,color='black')
    a.axvline(0,color='#BBBBBB',lw=.8,zorder=0); a.set_yticks(range(len(D)-1,-1,-1)); a.set_yticklabels([d[0] for d in D]); a.set_ylim(-.6,len(D)-.4); a.set_xlim(*xm); a.set_title(t); a.set_xlabel(xl); a.tick_params(axis='y',length=0)
panel_letter(ax[0],'a',dx=-.62); panel_letter(ax[1],'b',dx=-.5); fig.tight_layout(w_pad=1.2)
fig.savefig('Fig12_error_budget.pdf'); plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(6.7,2.7))
for j,(l,x,v,lo,hi,c,m,ls) in enumerate(C):
    x=np.array(x)*(1+.03*(j-1)); v,lo,hi=map(np.array,(v,lo,hi)); ax[0].errorbar(x,v,yerr=[v-lo,hi-v],color=c,marker=m,ls=ls,lw=1.4,ms=5,capsize=2,label=l)
ax[0].axhline(80,color='#6B6B6B',lw=.9,ls=':'); ax[0].text(50,77,'Preset target, 80%',ha='right',va='top',fontsize=8,color='#6B6B6B')
ax[0].set_xscale('log'); ax[0].set_xticks([1,2,3,5,10,20,50]); ax[0].set_xticklabels(['1','2','3','5','10','20','50']); ax[0].minorticks_off(); ax[0].set_ylim(-6,106); ax[0].set_xlabel('Plots revisited per field and date'); ax[0].set_ylabel('Best-case gain recovered (%)'); ax[0].set_title('Gain from revisiting a few plots'); ax[0].legend(loc='lower right')
for j,(l,v,lo,hi,c,m) in enumerate(R):
    v,lo,hi=map(np.array,(v,lo,hi)); xx=np.arange(5)+.14*(j-1); ax[1].errorbar(xx,v,yerr=[v-lo,hi-v],color=c,marker=m,ls='none',ms=5,lw=1.4,capsize=2,label=l)
ax[1].set_xticks(range(5)); ax[1].set_xticklabels(['MNv3-S\nhalf res.\n1.5 M','MNv3-S\nfull res.\n1.5 M','MNv3-L\nfull res.\n4.2 M','ResNet\n-50\n23.5 M','ConvNeXt\n-Tiny\n27.8 M']); ax[1].set_xlim(-.5,4.5); ax[1].set_ylim(0,20.5); ax[1].set_yticks([0,5,10,15,20]); ax[1].set_ylabel('Plot severity error (points)'); ax[1].set_title('Wheat error hardly depends on the network'); ax[1].legend(loc='upper left',ncol=2)
panel_letter(ax[0],'a',dx=-.14); panel_letter(ax[1],'b',dx=-.12); fig.tight_layout(w_pad=1.2)
fig.savefig('Fig13_revisit_networks.pdf'); plt.close(fig)
