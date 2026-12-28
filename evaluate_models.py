from pathlib import Path
import sys,json,warnings
import pandas as pd,numpy as np,joblib
from scipy.special import logit,expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from nested_models import FoldProcessor,model,metrics,bootstrap
warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parent;L=ROOT/'local_data/cohort_inputs';O=ROOT/'results'
def run():
 mm=pd.read_parquet(L/'mimic_24h.parquet');ee=pd.read_parquet(L/'eicu_24h.parquet');train=mm[mm.approx_admit_year.le(2017)];temporal=mm[mm.approx_admit_year.gt(2017)]
 models=joblib.load(L/'fitted_models.joblib');cache=np.load(L/'model_predictions.npz');f=models['Compact'];proc=f['processor'];mod=f['model'];features=[proc.names[i] for i in proc.order[:15]]
 (O/'compact_features.json').write_text(json.dumps(features,indent=2),encoding='utf-8')
 dfmap={'Development nested':train,'Temporal':temporal,'External':ee};rows=[];risk=[];sub=[];predictions={}
 th=json.loads((O/'thresholds.json').read_text())['Compact'];cutoffs=np.quantile(cache['Compact__Development nested'],[.25,.5,.75]);rng=np.random.default_rng(20261103)
 for lab,d in dfmap.items():
  p=cache['Compact__'+lab];y=d.hospital_mortality.astype(int).to_numpy();predictions[lab]=p;lr=LogisticRegression(C=1e8).fit(logit(np.clip(p,1e-7,1-1e-7)).reshape(-1,1),y)
  tp=((p>=th)&(y==1)).sum();tn=((p<th)&(y==0)).sum();fp=((p>=th)&(y==0)).sum();fn=((p<th)&(y==1)).sum()
  rows.append({'Cohort':lab,'Threshold':th,'Calibration_intercept':lr.intercept_[0],'Calibration_slope':lr.coef_[0,0],'Expected_observed':p.sum()/y.sum(),'Sensitivity':tp/(tp+fn),'Specificity':tn/(tn+fp),'PPV':tp/(tp+fp) if tp+fp else np.nan,'NPV':tn/(tn+fn) if tn+fn else np.nan,'TP':tp,'TN':tn,'FP':fp,'FN':fn})
  group=np.digitize(p,cutoffs,right=False)
  for g in range(4):
   z=group==g;risk.append({'Cohort':lab,'Group':g+1,'N':int(z.sum()),'Events':int(y[z].sum()),'Observed':y[z].mean() if z.sum() else np.nan,'Predicted':p[z].mean() if z.sum() else np.nan})
  if lab=='Development nested':continue
  for col,vals in [('gender',[0,1]),('age',[0,1])]:
   data=d.gender.to_numpy() if col=='gender' else (d.age>=65).astype(int).to_numpy()
   for val in vals:
    z=data==val
    if len(np.unique(y[z]))<2:continue
    ci=bootstrap(y[z],p[z]);sub.append({'Cohort':lab,'Subgroup':('Female' if val==0 else 'Male') if col=='gender' else ('Age <65' if val==0 else 'Age >=65'),'N':int(z.sum()),'Events':int(y[z].sum()),**metrics(y[z],p[z]),'Low':ci['AUROC'][0],'High':ci['AUROC'][1]})
 pd.DataFrame(rows).to_csv(O/'detailed_performance.csv',index=False);pd.DataFrame(risk).to_csv(O/'risk_groups.csv',index=False);pd.DataFrame(sub).to_csv(O/'validation_subgroups.csv',index=False)
 (O/'risk_cutoffs.json').write_text(json.dumps(cutoffs.tolist()),encoding='utf-8')
 # Paired comparison with the database's native APACHE-IVa probabilities on exactly matched patients.
 ap=pd.read_parquet(L/'apache_comparator.parquet').set_index('patientunitstayid');idx=ee.index.intersection(ap.index);positions=ee.index.get_indexer(idx);yy=ee.loc[idx].hospital_mortality.astype(int).to_numpy();pa=ap.loc[idx].predictedhospitalmortality.to_numpy();pm=cache['Compact__External'][positions]
 comp=[]
 for name,p in [('Mini model',cache['Mini__External'][positions]),('Compact model',pm),('Full model',cache['Full__External'][positions]),('APACHE-IVa',pa)]:
  ci=bootstrap(yy,p);r={'Model':name,'N':len(yy),'Events':int(yy.sum()),**metrics(yy,p)}
  for k,v in ci.items():r[k+'_low'],r[k+'_high']=v
  comp.append(r)
 pd.DataFrame(comp).to_csv(O/'apache_paired_comparison.csv',index=False)
 vals=[]
 for _ in range(2000):
  ix=rng.integers(len(yy),size=len(yy))
  if len(np.unique(yy[ix]))<2:continue
  a=metrics(yy[ix],pm[ix]);b=metrics(yy[ix],pa[ix]);vals.append([a[k]-b[k] for k in ['AUROC','AP','Brier']])
 dif=[]
 for j,k in enumerate(['AUROC','AP','Brier']):
  lo,hi=np.quantile(np.asarray(vals)[:,j],[.025,.975]);dif.append({'Metric':k,'Compact_minus_APACHE':metrics(yy,pm)[k]-metrics(yy,pa)[k],'Low':lo,'High':hi})
 pd.DataFrame(dif).to_csv(O/'apache_paired_differences.csv',index=False);np.savez(L/'apache_prediction_cache.npz',y=yy,Mini=cache['Mini__External'][positions],Compact=pm,Full=cache['Full__External'][positions],APACHE=pa)
 # Hospital-cluster resampling assesses the effect of within-hospital dependence externally.
 y=ee.hospital_mortality.astype(int).to_numpy();p=cache['Compact__External'];h=ee.hospitalid.to_numpy();unique=np.unique(h);bs=[]
 for _ in range(2000):
  sampled=rng.choice(unique,len(unique),replace=True);ix=np.concatenate([np.flatnonzero(h==z) for z in sampled])
  if len(np.unique(y[ix]))==2:bs.append(list(metrics(y[ix],p[ix]).values()))
 (O/'external_cluster_bootstrap.json').write_text(json.dumps({'N_hospitals':len(unique),'Resamples':len(bs),'Intervals':{k:np.quantile(np.asarray(bs)[:,j],[.025,.975]).tolist() for j,k in enumerate(['AUROC','AP','Brier'])}},indent=2),encoding='utf-8')
 # Sensitivities preserve the selected algorithm, hyperparameters and predictor names.
 # The scaler and imputation are refitted on each modified development dataset only.
 sens=[];sprobs={}
 from sklearn.impute import SimpleImputer
 from sklearn.preprocessing import StandardScaler
 def refit(name,tr,te,ex,fs=features):
  yt=tr.hospital_mortality.astype(int).to_numpy();new=Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler()),('model',model(f['name'],f['parameters'],yt))]);oof=cross_val_predict(new,tr[fs],yt,cv=StratifiedKFold(3,shuffle=True,random_state=42),method='predict_proba')[:,1];cal=LogisticRegression(C=1e8).fit(logit(np.clip(oof,1e-7,1-1e-7)).reshape(-1,1),yt);new.fit(tr[fs],yt)
  for cohort,d in [('Temporal',te),('External',ex)]:
   if len(d)<10 or d.hospital_mortality.nunique()<2:continue
   pp=cal.predict_proba(logit(np.clip(new.predict_proba(d[fs])[:,1],1e-7,1-1e-7)).reshape(-1,1))[:,1];y=d.hospital_mortality.astype(int).to_numpy();ci=bootstrap(y,pp);sens.append({'Analysis':name,'Cohort':cohort,'N_train':len(tr),'Events_train':int(yt.sum()),'N':len(d),'Events':int(y.sum()),**metrics(y,pp),'Low':ci['AUROC'][0],'High':ci['AUROC'][1]});sprobs[name+'__'+cohort]=pp
 six=pd.read_parquet(L/'mimic_6h.parquet');six_e=pd.read_parquet(L/'eicu_6h.parquet');refit('6-hour predictor window',six.loc[train.index],six.loc[temporal.index],six_e)
 refit('Complete-case analysis',train.dropna(subset=features),temporal.dropna(subset=features),ee.dropna(subset=features))
 refit('Exclude ambiguous split years',train[train.approx_admit_year.le(2016)],temporal[temporal.approx_admit_year.ge(2019)],ee)
 if any(x in features for x in ['age','gender']):refit('Without demographic predictors',train,temporal,ee,[x for x in features if x not in ['age','gender']])
 pd.DataFrame(sens).to_csv(O/'sensitivity_analysis.csv',index=False);np.savez(L/'sensitivity_predictions.npz',**sprobs)
 print('Additional evaluation complete; compact features:',features,flush=True);print(pd.DataFrame(comp).to_string(index=False),flush=True)
if __name__=='__main__':run()
