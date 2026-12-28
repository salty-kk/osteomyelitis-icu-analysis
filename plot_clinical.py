"""Clinical pathways and validation. Rebuild the composite from aggregate CSVs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
R=Path(__file__).resolve().parent
A=R/'results'
F=R/'figures'
F.mkdir(parents=True,exist_ok=True)
mpl.rcParams.update({'font.family':'Arial','font.size':7.6,'axes.titlesize':8.5,'axes.labelsize':7.6,
 'xtick.labelsize':7.1,'ytick.labelsize':7.1,'xtick.major.width':.7,'ytick.major.width':.7,
 'xtick.major.size':2.8,'ytick.major.size':2.8,'axes.spines.right':False,'axes.spines.top':False,
 'legend.frameon':False,'legend.fontsize':6.9,'axes.linewidth':.75,'text.color':'#16212C',
 'axes.edgecolor':'#202933','axes.labelcolor':'#16212C','figure.facecolor':'white','axes.facecolor':'white',
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
rate=pd.read_csv(A/'clinical_rates.csv').set_index(['group','variable'])
timing=pd.read_csv(A/'clinical_dates.csv').set_index('group')
perf=pd.read_csv(A/'clinical_validation.csv').set_index('group')
traj=pd.read_csv(A/'clinical_trajectory.csv')
sens=pd.read_csv(A/'clinical_sensitivity.csv')
navy,red,teal,grey,ink='#365F80','#AF6039','#3C786A','#C9D3DB','#22303C'
fig,ax=plt.subplots(3,2,figsize=(7.0866,8.08))
fig.subplots_adjust(left=.155,right=.973,bottom=.083,top=.912,wspace=.575,hspace=.95)
ax=ax.flatten()
def title(ax,lett,name):
 ax.text(-.365,1.31,lett,transform=ax.transAxes,va='baseline',ha='left',weight='bold',color='#151A20',size=10.5)
 ax.text(-.238,1.31,name,transform=ax.transAxes,va='baseline',ha='left',weight='bold',size=8.25)
def legend(ax,cols=2,**kw):
 ax.legend(loc='lower center',bbox_to_anchor=(.48,1.01),ncol=cols,handlelength=1.45,handletextpad=.42,columnspacing=1.0,borderaxespad=.1,**kw)
def interval(ax,x,y,lo,hi,col,marker,**kw):
 ax.errorbar(x,y,xerr=[[max(x-lo,0)],[max(hi-x,0)]],fmt=marker,color=col,ms=4.2,capsize=2,elinewidth=1,capthick=.75,lw=0,**kw)
a=ax[0];title(a,'a','Clinical features by site')
for j,(g,label,cl,mk) in enumerate([('Foot10','Ankle/foot (80)',navy,'o'),('Spine','Vertebral (117)',red,'s')]):
 for i,k in enumerate(['diab','esrd','aureusTested','abscess']):
  b=rate.loc[(g,k)]
  interval(a,b.percent,i+(j-.5)*.3,b.low,b.high,cl,mk,label=label if i==0 else None)
a.set(yticks=range(4),yticklabels=['Diabetes','ESKD','S. aureus','Intraspinal\nlesion'],ylim=(3.45,-.5),xlim=(-1.5,100),xticks=range(0,101,20),xlabel='Patients (%)')
a.get_yticklabels()[2].set_fontstyle('italic')
legend(a)
a=ax[1];title(a,'b','First procedure date')
names=['Before ICU','Day 0 or 1','Day 2 or later']
for j,(g,label,cl,mk) in enumerate([('Foot','Amputation (63)',navy,'o'),('Spine','Fusion (27)',red,'s')]):
 vals=timing.loc[g,['before','day0or1','day2plus']].to_numpy(float)
 n=vals.sum()
 for i,x in enumerate(vals):
  z=1.95996398454;v=x/n;mid=100*(v+z*z/(2*n))/(1+z*z/n);width=100*z*np.sqrt(v*(1-v)/n+z*z/(4*n*n))/(1+z*z/n)
  interval(a,100*v,i+(j-.5)*.30,mid-width,mid+width,cl,mk,label=label if not i else None)
a.set(ylim=(2.43,-.44),yticks=range(3),yticklabels=names,xlim=(0,70),xticks=[0,20,40,60],xlabel='Patients with a valid date (%)')
legend(a)
a=ax[2];title(a,'c','Discharge alive by day 30')
for g,label,cl,ls in [('Foot10','Ankle/foot (80)',navy,'-'),('Spine','Vertebral (117)',red,'--')]:
 b=traj[traj.group.eq(g)]
 a.fill_between(b.day,b.low.clip(lower=0),b.high,step='post',color=cl,alpha=.13,lw=0)
 a.step(b.day,b.percent,where='post',color=cl,ls=ls,lw=1.25,label=label)
a.set(xlim=(0,30),xticks=range(0,31,5),ylim=(0,100),yticks=range(0,101,20),xlabel='Days after the 24-hour landmark',ylabel='Discharged alive (%)')
legend(a)
a=ax[3];title(a,'d','Mortality in validation subsets')
for i,g in enumerate(['TempFoot','TempSpine','DocExtremity','DocOther']):
 b=rate.loc[(g,'death')]
 v=100*perf.loc[g,'Expected']/b.n
 interval(a,b.percent,i-.105,b.low,b.high,ink,'o',label='Observed' if not i else None)
 a.plot(v,i+.105,marker='D',ms=4,mfc='white',mew=1,mec=red,ls='none',label='Predicted' if not i else None)
a.set(xlim=(0,50),xticks=range(0,51,10),ylim=(3.45,-.5),yticks=range(4),yticklabels=['T  Ankle/foot','T  Vertebral','E  Extremity','E  Unspecified'],xlabel='In-hospital mortality (%)')
legend(a)
a=ax[4];title(a,'e','Outcomes below the threshold')
labels=['Temporal','External','By 24 h']
for j,g in enumerate(['Temporal_below','External_below','Documented_below']):
 pos=0
 for ks,name,col,tc in [(['death'],'Died',red,'white'),(['care'],'SNF/rehab',navy,'white'),(['home'],'Home',teal,'white'),(['ltac','other'],'Other',grey,ink)]:
  count=sum(rate.loc[(g,k),'count'] for k in ks);n=rate.loc[(g,'death'),'n']
  width=100*count/n
  a.barh(j,width,left=pos,height=.54,color=col,label=name if not j else None)
  a.text(pos+width/2,j,str(int(count)),ha='center',va='center',fontsize=6.9,color=tc)
  pos+=width
 assert abs(pos-100)<1e-7
a.set(yticks=range(3),yticklabels=labels,ylim=(2.4,-.4),xlim=(0,100),xticks=range(0,101,20),xlabel='All patients below the threshold (%)')
a.legend(loc='lower center',bbox_to_anchor=(.45,1.04),ncol=4,handlelength=.88,handletextpad=.35,columnspacing=.82,borderaxespad=.1,fontsize=6.65)
a=ax[5];title(a,'f','Skilled nursing or rehabilitation')
for j,(g,label,col,mk) in enumerate([('Temporal','Temporal',navy,'o'),('External','External',teal,'s')]):
 b=sens[sens.group.eq(g)].reset_index()
 xx=np.arange(3)+(j-.5)*.14
 a.errorbar(xx,b.percent,yerr=[b.percent-b.low,b.high-b.percent],color=col,lw=1,ls='none',capsize=2,capthick=.8,fmt=mk,ms=4.5,label=label)
a.set(xlim=(-.45,2.45),xticks=range(3),xticklabels=['5%','9.03%','10%'],ylim=(0,70),yticks=range(0,71,10),ylabel='Survivors discharged to care (%)',xlabel='Predicted mortality below cut-off')
legend(a)
fig.canvas.draw()
fig.savefig(F/'Fig_2.pdf',dpi=600)
fig.savefig(F/'Fig_2.svg',dpi=600)
fig.savefig(F/'Fig_2.png',dpi=600)
plt.close(fig)
