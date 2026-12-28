from pathlib import Path
import sys,json,warnings
import numpy as np,pandas as pd,joblib
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.metrics import roc_curve,precision_recall_curve,roc_auc_score,average_precision_score
from nested_models import FoldProcessor
from benchmark_models import ci_metrics
def bootstrap(y,p,n=2000):
 c=ci_metrics(np.asarray(y),np.asarray(p));return {k:c[:,j].tolist() for j,k in enumerate(['AUROC','AP','Brier'])}
warnings.filterwarnings('ignore')
R=Path(__file__).resolve().parent;L=R/'local_data/cohort_inputs';A=R/'results';F=R/'figures';F.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'Arial','font.size':7.5,'axes.labelsize':7.5,'axes.titlesize':7.5,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':6.5,'axes.linewidth':.8,'lines.linewidth':1.2,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white','savefig.facecolor':'white'})
C=['#386B8C','#B56E46','#5A8474'];TC={'Mini':'#5A8474','Compact':'#386B8C','Full':'#9A765E'}
m=pd.read_parquet(L/'mimic_24h.parquet');e=pd.read_parquet(L/'eicu_24h.parquet');D={'Development':m[m.approx_admit_year.le(2017)],'Temporal':m[m.approx_admit_year.gt(2017)],'External':e};Z=np.load(L/'model_predictions.npz');perf=pd.read_csv(A/'primary_performance_2000bootstrap.csv');fs=pd.read_csv(A/'feature_selection.csv');models=joblib.load(L/'fitted_models.joblib');features=json.loads((A/'compact_features.json').read_text())
NAMES={'rdw':'RDW','lactate':'Lactate','aptt':'aPTT','temp':'Temperature','sbp':'SBP','dbp':'DBP','map':'MAP','potassium':'Potassium','hr':'Heart rate','calcium':'Calcium','platelet':'Platelets','chloride':'Chloride','spo2':'SpO2','bun':'Urea','wbc':'WBC','hemoglobin':'Hemoglobin','creatinine':'Creatinine','bilirubin':'Bilirubin','sodium':'Sodium','bicarbonate':'Bicarbonate','glucose':'Glucose','anion_gap':'Anion gap','pt':'PT','inr':'INR','crp':'CRP','albumin':'Albumin','ast':'AST','alt':'ALT','age':'Age','gender':'Sex'}
UNITS={'rdw':'%','lactate':'mmol/L','aptt':'s','temp':'°C','sbp':'mmHg','dbp':'mmHg','map':'mmHg','potassium':'mmol/L','hr':'bpm','calcium':'mmol/L','platelet':'10⁹/L','chloride':'mmol/L','spo2':'%','bun':'mmol/L','wbc':'10⁹/L','hemoglobin':'g/dL','creatinine':'µmol/L','bilirubin':'mg/dL','sodium':'mmol/L','bicarbonate':'mEq/L','glucose':'mg/dL','pt':'s','albumin':'g/dL','age':'years'}
def parts(x):
 s=x.rsplit('_',1);return (s[0],s[1]) if s[-1] in ['min','max','mean'] else (x,'')
def name(x):
 b,s=parts(x);return NAMES.get(b,b)+((' '+s) if s else '')
def axis_name(x):
 b,_=parts(x);return name(x)+(f' ({UNITS[b]})' if b in UNITS else '')
def wilson(e,n):
 e=np.asarray(e);n=np.asarray(n);p=e/n;den=1+1.96**2/n;mid=(p+1.96**2/(2*n))/den;delta=1.96*np.sqrt(p*(1-p)/n+1.96**2/(4*n*n))/den;return mid-delta,mid+delta
def grid(nr,nc,h=6.7,left=.15,wspace=.75):
 fig,ax=plt.subplots(nr,nc,figsize=(170/25.4,min(h,7.0)),squeeze=False);fig.subplots_adjust(left=left,right=.97,bottom=.09,top=.94,wspace=wspace,hspace=.65);return fig,ax.ravel()
def title(ax,letter,text):
 ax.set_title(text,loc='left',pad=14);ax.annotate(letter,xy=(0,1),xycoords='axes fraction',xytext=(-27,14),textcoords='offset points',fontsize=10,fontweight='bold',annotation_clip=False)
def legend(ax,**kw):ax.legend(frameon=False,**kw)
def save(fig,n):
 fig.canvas.draw()
 fig.savefig(F/f'{n}.pdf');fig.savefig(F/f'{n}.svg');fig.savefig(F/f'{n}.png',dpi=300);fig.savefig(F/f'{n}.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'});plt.close(fig);print(n,flush=True)
def roc(ax,y,p,c,label,band=False):
 x,t,_=roc_curve(y,p);ax.plot(x,t,color=c,label=f'{label}: {roc_auc_score(y,p):.3f}')
 if band:
  rng=np.random.default_rng(20261103);xp=np.linspace(0,1,101);vals=[]
  for _ in range(2000):
   ix=rng.integers(len(y),size=len(y))
   if len(np.unique(y[ix]))<2:continue
   xx,tt,_=roc_curve(y[ix],p[ix]);assert np.all(np.diff(xx)>=0);vals.append(np.interp(xp,xx,tt))
  lo,hi=np.quantile(vals,[.025,.975],axis=0);ax.fill_between(xp,lo,hi,color=c,alpha=.12,lw=0)
 ax.set(xlabel='False-positive rate',ylabel='True-positive rate',xlim=(0,1),ylim=(0,1.02))

labs=['rdw_min','lactate_min','aptt_min','temp_mean'];ar=np.array([[d[x].notna().mean()*100 for x in labs] for d in D.values()])
pd.DataFrame(ar,index=D.keys(),columns=labs).to_csv(A/'figure_availability.csv')

fig,a=grid(2,2,7.4,left=.19,wspace=.85);x=fs.head(15);ar=x[['LASSO','Boruta','XGBoost','LightGBM']].to_numpy(float);ar[:,1]/=2
title(a[0],'a','Support for the 15-predictor model');a[0].imshow(ar,aspect='auto',vmin=0,vmax=1,cmap=ListedColormap(['#FFFFFF','#E5EDF2','#ADC4D2','#6B91A9','#386B8C']))
for i in range(15):
 for j in range(4):a[0].text(j,i,f'{ar[i,j]:.2f}',ha='center',va='center',fontsize=6,color='white' if ar[i,j]>.6 else '#222222')
a[0].set(yticks=range(15),yticklabels=[name(v) for v in x.Feature],xticks=range(4),xticklabels=['LASSO','Boruta','XGB','LGB']);a[0].tick_params(length=0,labelsize=6.5)
title(a[1],'b','Compact-tier nested discrimination')
cv=pd.read_csv(A/'nested_algorithm_comparison.csv');cv=cv[cv.Tier.eq('Compact')].sort_values('AUROC',ascending=False);yy=D['Development'].hospital_mortality.to_numpy().astype(int);auc_rows=[]
abbr={'Logistic regression':'Logistic regression','Random forest':'Random forest','Elastic net':'Elastic net','CatBoost':'CatBoost','LightGBM':'LightGBM','XGBoost':'XGBoost','SVM':'SVM','EBM':'EBM','LASSO':'LASSO'}
for i,(_,r) in enumerate(cv.iterrows()):
 ci=bootstrap(yy,Z['OOF_Compact__'+r.Model]);lo,hi=ci['AUROC'];a[1].errorbar(r.AUROC,i,xerr=[[r.AUROC-lo],[hi-r.AUROC]],fmt='o',color=C[0],ecolor='#8BA8B9',capsize=2,lw=.8);auc_rows.append({'Model':r.Model,'AUROC':r.AUROC,'Low':lo,'High':hi})
a[1].set(yticks=range(9),yticklabels=[abbr[v] for v in cv.Model],xlabel='Outer-OOF AUROC (95% CI)',xlim=(.3,.95));a[1].invert_yaxis();a[1].tick_params(axis='y',labelsize=6.5);pd.DataFrame(auc_rows).to_csv(A/'algorithm_intervals.csv',index=False)
for jj,(metric,lab,ylim) in enumerate([('AUROC','Validation AUROC',(.4,1)),('Brier','Validation Brier score',(.04,.24))]):
 ax=a[jj+2];title(ax,chr(99+jj),lab)
 for j,(cohort,c) in enumerate([('Temporal',C[1]),('External',C[2])]):
  q=perf[perf.Cohort.eq(cohort)].set_index('Tier').loc[['Mini','Compact','Full']];v=q[metric].to_numpy();ax.errorbar(np.arange(3)+(j-.5)*.1,v,yerr=[v-q[metric+'_low'].to_numpy(),q[metric+'_high'].to_numpy()-v],fmt='o-',color=c,capsize=2,lw=1,label=cohort)
 ax.set(xticks=range(3),xticklabels=['Mini','Compact','Full'],ylabel=metric,ylim=ylim);legend(ax,loc='upper right')
save(fig,'Figure_2_Model_Architecture')

fig,a=grid(3,2,8.7,left=.14,wspace=.65);fig.subplots_adjust(hspace=.72)
calrows=[]
for j,k in enumerate(['Temporal','External']):
 y=D[k].hospital_mortality.to_numpy().astype(int);p=Z['Compact__'+k];c=C[j+1];title(a[j],chr(97+j),f'{k} compact-model ROC');roc(a[j],y,p,c,'AUROC',True);a[j].plot([0,1],[0,1],'--',color='#888888',lw=.7);legend(a[j],loc='lower right')
 title(a[j+2],chr(99+j),f'{k} precision–recall');pr,rec,_=precision_recall_curve(y,p);a[j+2].step(rec,pr,where='post',color=c,label=f'AP = {average_precision_score(y,p):.3f}');a[j+2].axhline(y.mean(),ls='--',lw=.7,color='#888888',label=f'Prevalence = {y.mean():.3f}');a[j+2].set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1.03));legend(a[j+2],loc='upper right')
 title(a[j+4],chr(101+j),f'{k} calibration');bins=pd.qcut(p,5,labels=False,duplicates='drop')
 for b in np.unique(bins):
  z=bins==b;n=z.sum();ev=y[z].sum();o=y[z].mean();pred=p[z].mean();lo,hi=wilson(ev,n);a[j+4].errorbar(pred,o,yerr=[[o-lo],[hi-o]],fmt='o',color=c,capsize=2,lw=.8);calrows.append({'Cohort':k,'Bin':b+1,'N':n,'Events':ev,'Observed':o,'Predicted':pred,'Low':lo,'High':hi})
 a[j+4].plot([0,1],[0,1],'--',color='#888888',lw=.7);a[j+4].set(xlabel='Mean predicted probability',ylabel='Observed mortality',xlim=(0,1),ylim=(0,1))
pd.DataFrame(calrows).to_csv(A/'calibration_bins.csv',index=False);save(fig,'Figure_3_Validation')


SH=np.load(L/'shap_values.npz');sv=SH['Development'];ev=SH['External'];order=np.argsort(abs(sv).mean(0));fig,a=grid(2,2,8.0,left=.19,wspace=.9)
title(a[0],'a','Compact-model global importance');a[0].barh(range(15),abs(sv).mean(0)[order],color=[C[1] if i in order[-3:] else C[0] for i in order]);a[0].set(yticks=range(15),yticklabels=[name(features[i]) for i in order],xlabel='Mean absolute SHAP value');a[0].tick_params(axis='y',labelsize=6.5)
title(a[1],'b','All development-patient contributions');rng=np.random.default_rng(42);cmap=mpl.colors.LinearSegmentedColormap.from_list('Values',['#386B8C','#D2D7DB','#B56E46'])
for row,i in enumerate(order):
 vals=SH['Development_features'][:,i];v=(vals-vals.min())/(vals.max()-vals.min()) if vals.max()>vals.min() else np.zeros(len(vals));a[1].scatter(sv[:,i],row+rng.uniform(-.25,.25,len(vals)),s=3,c=v,cmap=cmap,vmin=0,vmax=1,alpha=.7,linewidths=0,rasterized=True)
a[1].axvline(0,color='#888888',ls='--',lw=.6);a[1].set(yticks=range(15),yticklabels=[name(features[i]) for i in order],xlabel='SHAP contribution to probability');a[1].tick_params(axis='y',labelsize=6.5)
title(a[2],'c','Development and external contributions')
for j,(v,c,lab) in enumerate([(sv,C[0],'Development'),(ev,C[2],'External')]):a[2].plot(abs(v).mean(0)[order],np.arange(15)+(j-.5)*.18,'o',color=c,label=lab,ms=3)
a[2].set(yticks=range(15),yticklabels=[name(features[i]) for i in order],xlabel='Mean absolute SHAP value');a[2].tick_params(axis='y',labelsize=6.5);legend(a[2],loc='lower right')
i=int(order[-1]);title(a[3],'d',name(features[i])+' dependence')
for val,col,lab in [(0,C[0],'Survived'),(1,C[1],'Died')]:
 z=D['Development'].hospital_mortality.to_numpy()==val;raw=D['Development'][features[i]].fillna(D['Development'][features[i]].median()).to_numpy();a[3].scatter(raw[z],sv[z,i],s=9,color=col,alpha=.65,linewidths=0,label=lab)
a[3].set(xlabel=axis_name(features[i]),ylabel='SHAP contribution');legend(a[3],loc='upper left');save(fig,'Figure_5_Interpretability')

# Measurement availability and selection across overlapping training folds.
fig,a=grid(2,2,7.4,left=.20,wspace=.9);missing=D['Development'].drop(columns=['hospital_mortality','subject_key','approx_admit_year']).isna().mean().sort_values(ascending=False);missing.to_csv(A/'candidate_missingness.csv')
q=missing.head(16).iloc[::-1];title(a[0],'a','Greatest development missingness');a[0].barh(range(len(q)),q*100,color=C[0]);a[0].axvline(40,color='#888888',ls='--',lw=.7);a[0].set(yticks=range(len(q)),yticklabels=[name(x) for x in q.index],xlabel='Missing (%)',xlim=(0,105));a[0].tick_params(axis='y',labelsize=6.5)
title(a[1],'b','Compact-predictor availability');avail=np.array([[d[f].notna().mean()*100 for f in features] for d in D.values()]).T;a[1].imshow(avail,aspect='auto',vmin=0,vmax=100,cmap=ListedColormap(['#FFFFFF','#E5EDF2','#ADC4D2','#6B91A9','#386B8C']))
for i in range(15):
 for j in range(3):a[1].text(j,i,f'{avail[i,j]:.0f}',ha='center',va='center',fontsize=6,color='white' if avail[i,j]>65 else '#222222')
a[1].set(yticks=range(15),yticklabels=[name(f) for f in features],xticks=range(3),xticklabels=['Dev.','Temporal','External']);a[1].tick_params(length=0,labelsize=6.5)
freq={f:0 for f in features}
for f in L.glob('nested_fold_*.joblib'):
 support=joblib.load(f)['support'].sort_values('Score',ascending=False,kind='stable');top=set(support.Feature.head(15));freq={k:v+(k in top) for k,v in freq.items()}
title(a[2],'c','Selection in outer training partitions');a[2].barh(range(15),[freq[f] for f in features[::-1]],color=C[0]);a[2].set(yticks=range(15),yticklabels=[name(f) for f in features[::-1]],xlabel='Outer training partitions (of 5)',xlim=(0,5.5));a[2].tick_params(axis='y',labelsize=6.5)
title(a[3],'d','Compact algorithm selection across folds');sel=pd.read_csv(A/'nested_selection.csv');sel=sel[sel.Tier.eq('Compact')];cnt=sel.Selected_model.value_counts();a[3].barh(range(len(cnt)),cnt.values,color=C[0]);a[3].set(yticks=range(len(cnt)),yticklabels=cnt.index,xlabel='Outer training partitions (of 5)',xlim=(0,5.5));save(fig,'Supplementary_S1_Predictor_Availability')

fig,a=grid(2,2,6.8,left=.22,wspace=.85);sub=pd.read_csv(A/'validation_subgroups.csv');sens=pd.read_csv(A/'sensitivity_analysis.csv')
for j,k in enumerate(['Temporal','External']):
 q=sub[sub.Cohort.eq(k)].reset_index(drop=True);title(a[j],chr(97+j),k+' subgroup discrimination');a[j].errorbar(q.AUROC,range(len(q)),xerr=[q.AUROC-q.Low,q.High-q.AUROC],fmt='o',color=C[j+1],capsize=3,lw=.8);a[j].set(yticks=range(len(q)),yticklabels=[f'{v.Subgroup} ({v.Events}/{v.N})' for _,v in q.iterrows()],xlabel='AUROC (95% CI)',xlim=(0,1));a[j].invert_yaxis();a[j].tick_params(axis='y',labelsize=6.5)
 q=sens[sens.Cohort.eq(k)].reset_index(drop=True);title(a[j+2],chr(99+j),k+' sensitivity analyses');a[j+2].errorbar(q.AUROC,range(len(q)),xerr=[q.AUROC-q.Low,q.High-q.AUROC],fmt='o',color=C[j+1],capsize=3,lw=.8);a[j+2].set(yticks=range(len(q)),yticklabels=q.Analysis,xlabel='AUROC (95% CI)',xlim=(0,1));a[j+2].invert_yaxis();a[j+2].tick_params(axis='y',labelsize=6.5)
save(fig,'Supplementary_S2_Validation_Robustness')

probs=models['Compact']['calibrator'].predict_proba(__import__('scipy').special.logit(np.clip(models['Compact']['model'].predict_proba(models['Compact']['processor'].transform(D['Development'],15))[:,1],1e-7,1-1e-7)).reshape(-1,1))[:,1];y=D['Development'].hospital_mortality.to_numpy();th=json.loads((A/'thresholds.json').read_text())['Compact'];case_idx=[np.flatnonzero(y==1)[np.argmax(probs[y==1])],np.flatnonzero(y==0)[np.argmin(probs[y==0])],np.flatnonzero((y==1)&(probs<th))[np.argmax(probs[(y==1)&(probs<th)])]]
fig,a=grid(3,1,8.2,left=.23,wspace=.6);fig.subplots_adjust(hspace=.72);base=float(SH['Base'])
for ax,idx,letter,lab in zip(a,case_idx,'abc',['Highest-risk decedent','Lowest-risk survivor','Missed death below development threshold']):
 title(ax,letter,lab);ix=np.argsort(-abs(sv[idx]))[:7];vals=np.r_[sv[idx,ix],sv[idx].sum()-sv[idx,ix].sum()];labels=[name(features[i]) for i in ix]+['Other 8 predictors'];start=base
 for j,v in enumerate(vals):ax.barh(j,abs(v),left=min(start,start+v),height=.58,color=C[1] if v>=0 else C[0]);start+=v
 assert abs(start-probs[idx])<1e-5
 ax.set(yticks=range(8),yticklabels=labels,xlabel='Cumulative predicted probability',xlim=(0,max(.16,base+sum(vals[vals>0])+.04)));ax.invert_yaxis();ax.tick_params(axis='y',labelsize=6.5);ax.text(.98,.98,f'Base {base:.3f}; prediction {probs[idx]:.3f}',transform=ax.transAxes,ha='right',va='top',fontsize=6.5)
save(fig,'Supplementary_S4_Individual_Explanations')
fig,a=grid(3,2,8.7,left=.14,wspace=.65);fig.subplots_adjust(hspace=.72)
for ax,i,letter in zip(a,order[::-1][:6],'abcdef'):
 title(ax,letter,name(features[i]));raw=D['Development'][features[i]].fillna(D['Development'][features[i]].median());raw=raw*{'calcium':.2495,'bun':.357,'creatinine':88.4}.get(parts(features[i])[0],1);ax.scatter(raw,sv[:,i],s=8,color=C[0],alpha=.6,linewidths=0,rasterized=True);ax.axhline(0,color='#888888',ls='--',lw=.6);ax.set(xlabel=axis_name(features[i]),ylabel='SHAP contribution')
save(fig,'Supplementary_S5_Dependence')

cp=pd.read_csv(A/'apache_matched_calibration.csv');cp.Model=cp.Model.replace({'Mini':'Mini model','Compact':'Compact model','Full':'Full model'})
# Clinical benchmarks and measurement availability.
# a,b share patients; c,d quantify threshold-dependent benefit; e tests a
# simple alternative; f measures whether all three inputs were observed.
fig,a=grid(3,2,7.0,left=.19,wspace=.98);fig.subplots_adjust(hspace=.88,top=.94,bottom=.08)
paired=pd.read_csv(R/'results/apache_all_tier_paired_differences.csv');q=paired[paired.Metric.eq('AUROC')].reset_index(drop=True)
title(a[0],'a','Discrimination versus APACHE-IVa')
for i,row in q.iterrows():
 a[0].errorbar(row.Difference,i,xerr=[[row.Difference-row.Low],[row.High-row.Difference]],fmt='o',color=TC[['Mini','Compact','Full'][i]],capsize=2,lw=.8,ms=3)
a[0].axvline(0,color='#888888',ls='--',lw=.7);a[0].set(yticks=range(3),yticklabels=['Mini','Compact','Full'],xlabel='Paired AUROC difference (95% CI)',xlim=(-.36,.13));a[0].invert_yaxis()
ap=np.load(L/'apache_prediction_cache.npz');title(a[1],'b','Same-patient ROC (n = 185)')
for k,col in [('Mini',TC['Mini']),('Compact',TC['Compact']),('Full',TC['Full']),('APACHE','#444444')]:roc(a[1],ap['y'],ap[k],col,'APACHE-IVa' if k=='APACHE' else k)
a[1].plot([0,1],[0,1],'--',lw=.7,color='#999999');legend(a[1],loc='lower right',fontsize=5.8)
nb=pd.read_csv(R/'results/apache_matched_decision_curves.csv');title(a[2],'c','Hypothetical threshold trade-offs')
for k,col in [('Mini',TC['Mini']),('Compact',TC['Compact']),('APACHE-IVa','#444444')]:
 q=nb[nb.Model.eq(k)];a[2].plot(q.Threshold,q.Net_benefit,color=col,label=k)
q=nb[nb.Model.eq('Mini')];visible=q.Treat_all.ge(-.03);a[2].plot(q.loc[visible,'Threshold'],q.loc[visible,'Treat_all'],ls='--',color='#999999',lw=.7,label='Treat all');a[2].axhline(0,ls=':',lw=.7,color='#666666');a[2].set(xlabel='Threshold probability',ylabel='Net benefit',ylim=(-.03,.15),xlim=(.05,.30));legend(a[2],loc='upper right',fontsize=5.8)
delta=pd.read_csv(R/'results/apache_net_benefit_differences.csv');q=delta[delta.Model_minus_APACHE.eq('Mini')];title(a[3],'d','Mini benefit versus APACHE-IVa')
a[3].fill_between(q.Threshold,q.Low,q.High,color=TC['Mini'],alpha=.16,lw=0);a[3].plot(q.Threshold,q.Difference,color=TC['Mini']);a[3].axhline(0,color='#888888',ls='--',lw=.7);a[3].set(xlabel='Threshold probability',ylabel='Net-benefit difference (95% CI)',xlim=(.05,.30))
bench=pd.read_csv(R/'results/simple_benchmarks.csv');names=['Mini','Three-predictor ridge','RDW only','Age and sex','Missingness only'];q=bench[bench.Cohort.eq('External')].set_index('Model').loc[names]
title(a[4],'e','External diagnostic comparators')
a[4].errorbar(q.AUROC,range(len(q)),xerr=[q.AUROC-q.AUROC_low,q.AUROC_high-q.AUROC],fmt='o',color=C[0],capsize=2,lw=.8,ms=3);a[4].set(yticks=range(len(q)),yticklabels=['Mini','Three-input ridge','RDW only','Age and sex','Missingness only'],xlabel='AUROC (95% CI)',xlim=(.4,.95));a[4].tick_params(axis='y',labelsize=6.0);a[4].invert_yaxis()
title(a[5],'f','All three inputs observed')
for i,(lab,d) in enumerate(D.items()):
 n=len(d);count=int(d[['rdw_min','lactate_min','aptt_min']].notna().all(axis=1).sum());lo,hi=wilson(count,n);p=count/n*100
 a[5].bar(i,p,color=C[i],width=.55);a[5].errorbar(i,p,yerr=[[p-lo*100],[hi*100-p]],fmt='none',color='#333333',capsize=2,lw=.8);a[5].text(i,hi*100+2,f'{count}/{n}',ha='center',fontsize=6.2)
a[5].set(xticks=range(3),xticklabels=['Dev.','Temporal','External'],ylabel='Complete measurement (%)',ylim=(0,82));save(fig,'Figure_4_Clinical_Comparison')

# Temporal and external decision curves and risk groups.
fig,a=grid(2,2,5.9,left=.14,wspace=.65);fig.subplots_adjust(hspace=.80);threshold=np.linspace(.01,.5,100);risk=pd.read_csv(A/'risk_groups.csv')
for j,k in enumerate(['Temporal','External']):
 y=D[k].hospital_mortality.to_numpy().astype(int);title(a[j],chr(97+j),f'{k} decision curves')
 for tier in ['Mini','Compact']:
  p=Z[tier+'__'+k];tp=np.array([((p>=t)&(y==1)).mean() for t in threshold]);fp=np.array([((p>=t)&(y==0)).mean() for t in threshold]);a[j].plot(threshold,tp-fp*threshold/(1-threshold),color=TC[tier],label=tier)
 nb=y.mean()-(1-y.mean())*threshold/(1-threshold);z=nb>=-.06;a[j].plot(threshold[z],nb[z],'--',color='#888888',label='Treat all');a[j].axhline(0,color='#333333',ls=':',lw=.7,label='Treat none');a[j].set(xlabel='Threshold probability',ylabel='Net benefit',xlim=(0,.5),ylim=(-.06,.23));legend(a[j],loc='upper right')
 title(a[j+2],chr(99+j),f'{k} fixed-cutoff risk groups');r=risk[risk.Cohort.eq(k)].reset_index(drop=True);obs=r.Observed.to_numpy();lo,hi=wilson(r.Events,r.N);a[j+2].bar(range(4),obs*100,color=C[j+1],width=.55);a[j+2].errorbar(range(4),obs*100,yerr=[(obs-lo)*100,(hi-obs)*100],fmt='none',color='#333333',capsize=2,lw=.8);a[j+2].plot(range(4),r.Predicted*100,'o--',color='#333333',lw=.8,label='Mean predicted')
 for i,row in r.iterrows():a[j+2].text(i,hi[i]*100+2,f'{int(row.Events)}/{int(row.N)}',ha='center',fontsize=6.5)
 a[j+2].set(xticks=range(4),xticklabels=['Q1','Q2','Q3','Q4'],ylabel='Mortality (%)',ylim=(0,100));legend(a[j+2],loc='upper left')
save(fig,'Supplementary_S3_Risk_and_Thresholds')

import subprocess,sys
subprocess.run([sys.executable,str(R/'plot_cohort_flow.py')],check=True)
