"""Compare prognostic models and assess the availability of predictor measurements."""
from pathlib import Path
import os,json,sys,warnings
os.environ['OMP_NUM_THREADS']='2'
import numpy as np,pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings('ignore')
R=Path(__file__).resolve().parent
L=R/'local_data/cohort_inputs'
A=R/'results';A.mkdir(exist_ok=True)
PRIVATE=R/'local_data';PRIVATE.mkdir(exist_ok=True)
B=2000;SEED=20261103
FEATURES=json.loads((A/'mini_features.json').read_text())

def metrics(y,p):
 # Equivalent rank/tie-group definitions avoid repeated estimator validation
 # overhead in paired bootstrap loops. Checked against sklearn below.
 n1=sum(y);n0=len(y)-n1
 auc=(rankdata(p)[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
 ix=np.argsort(-p,kind='stable');ps=p[ix];ys=y[ix];tp=np.cumsum(ys)
 ends=np.r_[np.flatnonzero(np.diff(ps)!=0),len(ps)-1];hits=tp[ends]
 ap=np.sum(np.diff(np.r_[0,hits])/n1*hits/(ends+1))
 return np.array([auc,ap,np.mean((y-p)**2)])

def ci_metrics(y,p):
 assert np.allclose(metrics(y,p),[roc_auc_score(y,p),average_precision_score(y,p),brier_score_loss(y,p)],atol=1e-12)
 rng=np.random.default_rng(SEED);vals=[]
 for _ in range(B):
  ix=rng.integers(len(y),size=len(y))
  if np.unique(y[ix]).size==2:vals.append(metrics(y[ix],p[ix]))
 return np.quantile(vals,[.025,.975],axis=0)

def calibration(y,p):
 lr=LogisticRegression(C=1e8,max_iter=3000).fit(logit(np.clip(p,1e-7,1-1e-7)).reshape(-1,1),y)
 return {'Calibration_intercept':float(lr.intercept_[0]),'Calibration_slope':float(lr.coef_[0,0]),'Expected_observed':float(sum(p)/sum(y))}

def net_benefit(y,p,ts):
 pos=p[:,None]>=ts[None,:]
 return ((pos&(y[:,None]==1)).sum(0)-(pos&(y[:,None]==0)).sum(0)*ts/(1-ts))/len(y)

def run():
 m=pd.read_parquet(L/'mimic_24h.parquet');e=pd.read_parquet(L/'eicu_24h.parquet')
 train=m[m.approx_admit_year.le(2017)];tem=m[m.approx_admit_year.gt(2017)]
 z=np.load(L/'model_predictions.npz');rows=[];preds={};labels={}
 yt=train.hospital_mortality.astype(int).to_numpy()
 display={'rdw_min':'RDW','lactate_min':'Lactate','aptt_min':'aPTT','temp_min':'Temperature minimum','temp_mean':'Temperature mean','sbp_mean':'SBP mean'};definitions={'Age and sex':['age','gender'],**{display.get(f,f)+' only':[f] for f in FEATURES},'Three-predictor ridge':FEATURES};(A/'diagnostic_comparator_names.json').write_text(json.dumps(list(definitions)+['Missingness only']),encoding='utf8')
 fitted={}
 for name,fs in definitions.items():
  fitted[name]=(make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=1,penalty='l2',solver='lbfgs',random_state=42,max_iter=3000)).fit(train[fs],yt),fs)
 missing_model=LogisticRegression(C=1,random_state=42,max_iter=3000).fit(train[FEATURES].isna().astype(int),yt)
 for cohort,d in [('Temporal',tem),('External',e)]:
  y=d.hospital_mortality.astype(int).to_numpy();labels[cohort]=y
  pp={name:mod.predict_proba(d[fs])[:,1] for name,(mod,fs) in fitted.items()}
  pp['Missingness only']=missing_model.predict_proba(d[FEATURES].isna().astype(int))[:,1]
  for tier in ['Mini','Compact','Full']:pp[tier]=z[tier+'__'+cohort]
  for name,p in pp.items():
   q=metrics(y,p);ci=ci_metrics(y,p);r={'Cohort':cohort,'Model':name,'N':len(y),'Events':int(sum(y))}
   for j,k in enumerate(['AUROC','AP','Brier']):r[k]=q[j];r[k+'_low']=ci[0,j];r[k+'_high']=ci[1,j]
   r.update(calibration(y,p));rows.append(r);preds[cohort+'__'+name]=p
   print(cohort,name,'AUROC',round(q[0],4),flush=True)
 pd.DataFrame(rows).to_csv(A/'simple_benchmarks.csv',index=False)
 # Same-patient APACHE comparisons, all tiers, with paired intervals.
 ap=np.load(L/'apache_prediction_cache.npz');y=ap['y'].astype(int);pa=ap['APACHE']
 pairs=[];cs=[];rng=np.random.default_rng(SEED)
 for name,p in [(k,ap[k]) for k in ['Mini','Compact','Full']]+[('APACHE-IVa',pa)]:
  q=metrics(y,p);ci=ci_metrics(y,p);rr={'Model':name,'N':len(y),'Events':int(sum(y)),**calibration(y,p)}
  for j,k in enumerate(['AUROC','AP','Brier']):rr[k]=q[j];rr[k+'_low']=ci[0,j];rr[k+'_high']=ci[1,j]
  cs.append(rr)
  if name=='APACHE-IVa':continue
  bs=[]
  for _ in range(B):
   ix=rng.integers(len(y),size=len(y))
   if np.unique(y[ix]).size==2:bs.append(metrics(y[ix],p[ix])-metrics(y[ix],pa[ix]))
  ci=np.quantile(bs,[.025,.975],axis=0);delta=metrics(y,p)-metrics(y,pa)
  for j,k in enumerate(['AUROC','AP','Brier']):pairs.append({'Comparison':name+' minus APACHE-IVa','Metric':k,'Difference':delta[j],'Low':ci[0,j],'High':ci[1,j],'N':len(y),'Events':int(sum(y))})
 pd.DataFrame(cs).to_csv(A/'apache_matched_calibration.csv',index=False)
 pd.DataFrame(pairs).to_csv(A/'apache_all_tier_paired_differences.csv',index=False)
 # Pairwise tier/benchmark contrasts use identical resampled validation patients.
 diffs=[]
 for cohort,d in [('Temporal',tem),('External',e)]:
  y=d.hospital_mortality.astype(int).to_numpy()
  for lhs,rhs in [('Mini','Compact'),('Mini','Three-predictor ridge'),('Mini','RDW only')]:
   p=preds[cohort+'__'+lhs];q=preds[cohort+'__'+rhs];bs=[]
   for _ in range(B):
    ix=rng.integers(len(y),size=len(y))
    if np.unique(y[ix]).size==2:bs.append(metrics(y[ix],p[ix])-metrics(y[ix],q[ix]))
   ci=np.quantile(bs,[.025,.975],axis=0);delta=metrics(y,p)-metrics(y,q)
   for j,k in enumerate(['AUROC','AP','Brier']):diffs.append({'Cohort':cohort,'Comparison':lhs+' minus '+rhs,'Metric':k,'Difference':delta[j],'Low':ci[0,j],'High':ci[1,j]})
 pd.DataFrame(diffs).to_csv(A/'benchmark_paired_differences.csv',index=False)
 # Hypothetical threshold analysis. These thresholds have no established
 # osteomyelitis-specific intervention or prospective decision validation.
 y=ap['y'].astype(int);ts=np.arange(.05,.30001,.01);dca=[];contrasts=[]
 for name,p in [('Mini',ap['Mini']),('Compact',ap['Compact']),('APACHE-IVa',pa)]:
  nb=net_benefit(y,p,ts);bs=[]
  for _ in range(B):
   ix=rng.integers(len(y),size=len(y));bs.append(net_benefit(y[ix],p[ix],ts)-net_benefit(y[ix],pa[ix],ts))
  ci=np.quantile(bs,[.025,.975],axis=0)
  for j,t in enumerate(ts):
   flag=p>=t;tp=int(sum(flag&(y==1)));fp=int(sum(flag&(y==0)))
   dca.append({'Model':name,'Threshold':t,'Net_benefit':nb[j],'Treat_all':y.mean()-(1-y.mean())*t/(1-t),'N':len(y),'TP':tp,'FP':fp,'Flagged_per_100':flag.mean()*100,'Sensitivity':tp/sum(y),'PPV':tp/sum(flag) if sum(flag) else np.nan})
   contrasts.append({'Model_minus_APACHE':name,'Threshold':t,'Difference':nb[j]-net_benefit(y,pa,ts)[j],'Low':ci[0,j],'High':ci[1,j]})
 pd.DataFrame(dca).to_csv(A/'apache_matched_decision_curves.csv',index=False);pd.DataFrame(contrasts).to_csv(A/'apache_net_benefit_differences.csv',index=False)
 # Completeness is evaluated in the same fixed external cohort.
 availability=[];patterns=[]
 for cohort,d in [('Development',train),('Temporal',tem),('External',e)]:
  missing=d[FEATURES].isna();yy=d.hospital_mortality.astype(int).to_numpy();code=(missing.astype(str)).agg(''.join,axis=1)
  for fs in FEATURES:availability.append({'Cohort':cohort,'Feature':fs,'N':len(d),'Observed':int(d[fs].notna().sum()),'Missing_percent':d[fs].isna().mean()*100})
  for pattern in sorted(code.unique()):
   ix=code.eq(pattern).to_numpy();rr={'Cohort':cohort,'Missing_inputs_in_mini_feature_order':pattern,'N':int(sum(ix)),'Events':int(sum(yy[ix]))}
   if cohort!='Development' and np.unique(yy[ix]).size==2:
    rr['Mini_AUROC']=roc_auc_score(yy[ix],preds[cohort+'__Mini'][ix])
   patterns.append(rr)
 pd.DataFrame(availability).to_csv(A/'three_predictor_availability.csv',index=False);pd.DataFrame(patterns).to_csv(A/'measurement_patterns.csv',index=False)
 # Coefficients describe fixed diagnostic comparators, not a new selected model.
 coefs=[]
 for name,(mod,fs) in fitted.items():
  lr=mod[-1];imp=mod[0];sc=mod[1]
  for j,f in enumerate(fs):coefs.append({'Model':name,'Feature':f,'Training_median':imp.statistics_[j],'Training_mean':sc.mean_[j],'Training_sd':sc.scale_[j],'Standardized_coefficient':lr.coef_[0,j],'Intercept':lr.intercept_[0]})
 pd.DataFrame(coefs).to_csv(A/'diagnostic_comparator_parameters.csv',index=False)
 np.savez(PRIVATE/'diagnostic_predictions.npz',**preds)
 print('POST HOC DIAGNOSTIC ANALYSES COMPLETE',flush=True)

if __name__=='__main__':run()
