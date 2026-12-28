"""Plot cohort selection, mortality, age and first-day measurements."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
R=Path(__file__).resolve().parent;F=R/'figures';L=R/'local_data/cohort_inputs';F.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'Arial','font.size':7,'axes.labelsize':7,'axes.titlesize':7.5,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'axes.linewidth':.8,'lines.linewidth':1,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white','savefig.facecolor':'white'})
C=['#386B8C','#B56E46','#5A8474'];co=json.loads((R/'cohort_flow.json').read_text())
m=pd.read_parquet(L/'mimic_24h.parquet');e=pd.read_parquet(L/'eicu_24h.parquet');D={'Development':m[m.approx_admit_year.le(2017)],'Temporal':m[m.approx_admit_year.gt(2017)],'External':e}
assert [len(x) for x in D.values()]==[352,230,210]
assert sum(int(x.hospital_mortality.sum()) for x in D.values())==109
def flow(ax):
 ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
 def box(x,y,w,h,text,fs=6.8):
  ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,facecolor='white',edgecolor='#555555',lw=.75))
  ax.text(x,y,text,ha='center',va='center',fontsize=fs,linespacing=1.15)
 def arrow(x1,y1,x2,y2):
  ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops={'arrowstyle':'->','lw':.8,'color':'#555555','shrinkA':0,'shrinkB':0})
 for x,label,before,duration,final,short,early in [(.18,'MIMIC-IV v3.1',709,585,582,124,3),(.68,'eICU-CRD v2.0',257,210,210,47,0)]:
  ax.text(x,.985,label,ha='center',va='top',fontsize=8,fontweight='bold')
  box(x,.825,.29,.19,f'Adults with osteomyelitis\nFirst observed ICU episode\nKnown hospital outcome\nn = {before}')
  box(x,.535,.29,.12,f'ICU stay ≥24 hours\nn = {duration}')
  arrow(x,.730,x,.595)
  box(x+.245,.655,.145,.12,f'Excluded\nICU stay <24 h\nn = {short}',6.2)
  arrow(x,.655,x+.1725,.655)
  box(x,.275,.29,.15,f'Alive and in hospital\nat the 24-hour landmark\nn = {final}')
  arrow(x,.475,x,.350)
  box(x+.245,.405,.145,.135,f'Hospital discharge\nor death ≤24 h\nn = {early}',6.1)
  arrow(x,.405,x+.1725,.405)
 for x,text in [(.115,'Development\nEstimated year ≤2017\nn = 352'),(.355,'Temporal validation\nEstimated year ≥2018\nn = 230')]:
  box(x,.065,.21,.12,text,6.3)
  ax.plot([.18,.18,x,x],[.20,.155,.155,.125],color='#555555',lw=.8)
  arrow(x,.15,x,.125)
 box(.68,.065,.29,.12,'External validation\nn = 210',6.8);arrow(.68,.20,.68,.125)

fig=plt.figure(figsize=(170/25.4,7.1))
a=fig.add_axes([.035,.435,.94,.515]);flow(a)
axes=[fig.add_axes([x,.085,.22,.25]) for x in [.105,.435,.765]]
for ax,letter,title in [(a,'a','Patient selection and validation cohorts'),(axes[0],'b','In-hospital mortality'),(axes[1],'c','Age distribution'),(axes[2],'d','Early predictor availability')]:
 ax.set_title(title,loc='left',pad=15)
 ax.annotate(letter,xy=(0,1),xycoords='axes fraction',xytext=((-10 if letter=='a' else -24),15),textcoords='offset points',fontsize=10,fontweight='bold',annotation_clip=False)
def wilson(k,n):
 p=k/n;den=1+1.96**2/n;mid=(p+1.96**2/(2*n))/den;delta=1.96*np.sqrt(p*(1-p)/n+1.96**2/(4*n*n))/den;return mid-delta,mid+delta
for i,(name,d) in enumerate(D.items()):
 n=len(d);events=int(d.hospital_mortality.sum());lo,hi=wilson(events,n);v=events/n*100
 axes[0].bar(i,v,color=C[i],width=.55);axes[0].errorbar(i,v,yerr=[[v-lo*100],[hi*100-v]],fmt='none',color='#333333',capsize=2,lw=.8);axes[0].text(i,hi*100+1.3,f'{events}/{n}',ha='center',fontsize=6.5)
axes[0].set(xticks=range(3),xticklabels=['Dev.','Temporal','External'],ylabel='Mortality (%)',ylim=(0,31))
b=axes[1].boxplot([d.age for d in D.values()],positions=range(3),widths=.5,patch_artist=True,flierprops={'marker':'.','markersize':2},medianprops={'color':'#222222'})
for obj,color in zip(b['boxes'],C):obj.set(facecolor=color,alpha=.75)
axes[1].set(xticks=range(3),xticklabels=['Dev.','Temporal','External'],ylabel='Age (years)')
labs=['rdw_min','lactate_min','aptt_min','temp_mean'];v=np.array([[d[x].notna().mean()*100 for x in labs] for d in D.values()]);axes[2].imshow(v,aspect='auto',vmin=0,vmax=100,cmap=ListedColormap(['#FFFFFF','#E5EDF2','#ADC4D2','#6B91A9','#386B8C']))
for i in range(3):
 for j in range(4):axes[2].text(j,i,f'{v[i,j]:.0f}%',ha='center',va='center',fontsize=6.4,color='white' if v[i,j]>65 else '#222222')
axes[2].set(xticks=range(4),xticklabels=['RDW','Lactate','aPTT','Temp.'],yticks=range(3),yticklabels=['Dev.','Temporal','External']);axes[2].tick_params(length=0)
fig.canvas.draw()
def save(fig,stem):
 fig.savefig(F/(stem+'.pdf'));fig.savefig(F/(stem+'.svg'));fig.savefig(F/(stem+'.png'),dpi=300);fig.savefig(F/(stem+'.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'});plt.close(fig)
save(fig,'Figure_1_Population')
fig,ax=plt.subplots(figsize=(170/25.4,3.9));fig.subplots_adjust(left=.035,right=.975,bottom=.04,top=.96);flow(ax);save(fig,'Cohort_Flowchart_Detailed')
print('Figure 1 saved.')
