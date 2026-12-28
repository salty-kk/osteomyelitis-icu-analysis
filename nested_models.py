"""Fully nested model selection from re-extracted early physiology only."""
from pathlib import Path
import warnings,json,itertools,os,time
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np,pandas as pd,joblib
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from sklearn.base import clone
from scipy.special import logit
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from interpret.glassbox import ExplainableBoostingClassifier
from boruta import BorutaPy
warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parent;LOCAL=ROOT/'local_data/cohort_inputs';OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
SEED=42
def log(x):print(x,flush=True)

class FoldProcessor:
 def fit(self,X,y):
  self.columns=[c for c in X if X[c].isna().mean()<=.4 and X[c].nunique(dropna=True)>1]
  self.imputer=SimpleImputer(strategy='median');v=self.imputer.fit_transform(X[self.columns]);cor=pd.DataFrame(v).corr().abs().to_numpy();keep=[]
  for j in range(v.shape[1]):
   if all(cor[j,k]<=.90 for k in keep):keep.append(j)
  self.keep=keep;v=v[:,keep];self.names=[self.columns[j] for j in keep];self.scaler=StandardScaler().fit(v);z=self.scaler.transform(v)
  lr=LogisticRegression(penalty='l1',solver='liblinear',C=1,class_weight='balanced',max_iter=3000,random_state=SEED).fit(z,y)
  bor=BorutaPy(RandomForestClassifier(n_jobs=2,class_weight='balanced',max_depth=4,random_state=SEED),n_estimators=100,max_iter=20,random_state=SEED,verbose=0).fit(v,np.asarray(y))
  xgb=XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.05,n_jobs=2,random_state=SEED,scale_pos_weight=(len(y)-sum(y))/sum(y),eval_metric='logloss').fit(v,y)
  lgb=LGBMClassifier(n_estimators=100,max_depth=3,num_leaves=7,learning_rate=.05,n_jobs=2,verbosity=-1,class_weight='balanced',random_state=SEED).fit(v,y)
  def scale(a):return a/max(np.max(a),1e-12)
  self.support=pd.DataFrame({'Feature':self.names,'LASSO':(abs(lr.coef_[0])>1e-8).astype(int),'Boruta':bor.support_.astype(int)*2+bor.support_weak_.astype(int),'XGBoost':scale(xgb.feature_importances_),'LightGBM':scale(lgb.feature_importances_)})
  self.support['Score']=self.support[['LASSO','Boruta','XGBoost','LightGBM']].sum(axis=1)
  self.order=np.argsort(-self.support.Score.to_numpy(),kind='stable');return self
 def transform(self,X,k):
  z=self.scaler.transform(self.imputer.transform(X[self.columns])[:,self.keep]);ix=self.order[:min(k,z.shape[1])] if k else self.order
  return z[:,ix]

SPECS={
 'Logistic regression':[{'C':c,'penalty':'l2','solver':'liblinear'} for c in [.1,1,10]],
 'LASSO':[{'C':c,'penalty':'l1','solver':'liblinear'} for c in [.1,1,10]],
 'Elastic net':[{'C':c,'penalty':'elasticnet','solver':'saga','l1_ratio':.5} for c in [.1,1,10]],
 'Random forest':[{'max_depth':d,'min_samples_leaf':5} for d in [3,6]],
 'XGBoost':[{'max_depth':d,'learning_rate':.05} for d in [2,3]],
 'LightGBM':[{'max_depth':d,'num_leaves':7,'learning_rate':.05} for d in [2,3]],
 'CatBoost':[{'depth':d,'learning_rate':.05} for d in [2,4]],
 'SVM':[{'C':c,'gamma':g} for c,g in itertools.product([.1,1],['scale',.01])],
 'EBM':[{'interactions':i,'max_leaves':3} for i in [0,3]]}
TIERS={'Mini':3,'Compact':15,'Full':None}
def model(name,par,y):
 if name in ['Logistic regression','LASSO','Elastic net']:return LogisticRegression(**par,class_weight='balanced',max_iter=3000,random_state=SEED)
 if name=='Random forest':return RandomForestClassifier(**par,n_estimators=150,class_weight='balanced',n_jobs=2,random_state=SEED)
 if name=='XGBoost':return XGBClassifier(**par,n_estimators=150,scale_pos_weight=(len(y)-sum(y))/sum(y),n_jobs=2,random_state=SEED,eval_metric='logloss')
 if name=='LightGBM':return LGBMClassifier(**par,n_estimators=150,class_weight='balanced',n_jobs=2,random_state=SEED,verbosity=-1)
 if name=='CatBoost':return CatBoostClassifier(**par,iterations=150,auto_class_weights='Balanced',thread_count=2,random_seed=SEED,verbose=False)
 if name=='SVM':return SVC(**par,probability=True,class_weight='balanced',random_state=SEED)
 if name=='EBM':return ExplainableBoostingClassifier(**par,max_rounds=1000,outer_bags=4,early_stopping_rounds=30,n_jobs=2,random_state=SEED)

def tune(X,y,seed=SEED):
 folds=list(StratifiedKFold(3,shuffle=True,random_state=seed).split(X,y));cache=[]
 for tr,va in folds:
  proc=FoldProcessor().fit(X.iloc[tr],y[tr]);cache.append((tr,va,proc))
 results=[]
 for tier,k in TIERS.items():
  for name,pars in SPECS.items():
   best=None
   for par in pars:
    pred=np.zeros(len(y))
    for tr,va,proc in cache:
     mod=model(name,par,y[tr]);mod.fit(proc.transform(X.iloc[tr],k),y[tr]);pred[va]=mod.predict_proba(proc.transform(X.iloc[va],k))[:,1]
    auc=roc_auc_score(y,pred)
    if best is None or auc>best['Inner_AUROC']:best={'Tier':tier,'Model':name,'Parameters':par,'Inner_AUROC':auc,'inner_pred':pred}
   results.append(best)
 return results

def metrics(y,p):return {'AUROC':float(roc_auc_score(y,p)),'AP':float(average_precision_score(y,p)),'Brier':float(brier_score_loss(y,p))}
def bootstrap(y,p,n=2000):
 rng=np.random.default_rng(20261103);y=np.asarray(y);p=np.asarray(p);v=[]
 for _ in range(n):
  ix=rng.integers(len(y),size=len(y))
  if len(np.unique(y[ix]))==2:v.append(list(metrics(y[ix],p[ix]).values()))
 ar=np.asarray(v);return {k:np.quantile(ar[:,j],[.025,.975]).tolist() for j,k in enumerate(['AUROC','AP','Brier'])}

def run():
 mm=pd.read_parquet(LOCAL/'mimic_24h.parquet');ee=pd.read_parquet(LOCAL/'eicu_24h.parquet')
 train=mm[mm.approx_admit_year.le(2017)].copy();temp=mm[mm.approx_admit_year.gt(2017)].copy()
 excluded={'hospital_mortality','subject_key','approx_admit_year','hospitalid'};columns=[x for x in train if x not in excluded]
 X=train[columns];y=train.hospital_mortality.astype(int).to_numpy();log(f'Development n={len(y)}, deaths={sum(y)}, candidate physiological features={len(columns)}')
 outer=list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(X,y));OOF={f'{tier}__{name}':np.zeros(len(y)) for tier in TIERS for name in SPECS};selected={tier:np.zeros(len(y)) for tier in TIERS};choices=[]
 for fold,(tr,va) in enumerate(outer):
  path=LOCAL/f'nested_fold_{fold+1}.joblib'
  if path.exists():cache=joblib.load(path);log(f'Loading completed outer fold {fold+1}')
  else:
   log(f'Outer fold {fold+1}/5: fitting complete inner pipelines')
   tuned=tune(X.iloc[tr],y[tr],SEED+fold);proc=FoldProcessor().fit(X.iloc[tr],y[tr]);pred={}
   for r in tuned:
    k=TIERS[r['Tier']];mod=model(r['Model'],r['Parameters'],y[tr]);mod.fit(proc.transform(X.iloc[tr],k),y[tr]);pred[r['Tier']+'__'+r['Model']]=mod.predict_proba(proc.transform(X.iloc[va],k))[:,1]
   cache={'tuned':tuned,'pred':pred,'support':proc.support,'valid_indices':va};joblib.dump(cache,path)
  calibrated={}
  for rr in cache['tuned']:
   key=rr['Tier']+'__'+rr['Model'];cal=LogisticRegression(C=1e8).fit(logit(np.clip(rr['inner_pred'],1e-7,1-1e-7)).reshape(-1,1),y[tr]);calibrated[key]=cal.predict_proba(logit(np.clip(cache['pred'][key],1e-7,1-1e-7)).reshape(-1,1))[:,1]
  for key,v in calibrated.items():OOF[key][va]=v
  for tier in TIERS:
   best=max([r for r in cache['tuned'] if r['Tier']==tier],key=lambda r:r['Inner_AUROC']);selected[tier][va]=calibrated[tier+'__'+best['Model']];choices.append({'Outer_fold':fold+1,'Tier':tier,'Selected_model':best['Model'],'Inner_AUROC':best['Inner_AUROC'],'Parameters':json.dumps(best['Parameters'])})
  log(f'Outer fold {fold+1} complete')
 log('Fitting final development-only selection and frozen estimators')
 if (LOCAL/'final_tuning.joblib').exists():tuned=joblib.load(LOCAL/'final_tuning.joblib')
 else:tuned=tune(X,y);joblib.dump(tuned,LOCAL/'final_tuning.joblib')
 proc=FoldProcessor().fit(X,y);proc.support.sort_values('Score',ascending=False).to_csv(OUT/'feature_selection.csv',index=False);pd.DataFrame(choices).to_csv(OUT/'nested_selection.csv',index=False)
 rows=[];models={};predictions={};thresholds={}
 for tier,k in TIERS.items():
  best=max([r for r in tuned if r['Tier']==tier],key=lambda r:r['Inner_AUROC']);mod=model(best['Model'],best['Parameters'],y);mod.fit(proc.transform(X,k),y);cal=LogisticRegression(C=1e8).fit(logit(np.clip(best['inner_pred'],1e-7,1-1e-7)).reshape(-1,1),y);models[tier]={'calibrator':cal,'processor':proc,'model':mod,'k':k,'name':best['Model'],'parameters':best['Parameters']}
  from sklearn.metrics import roc_curve
  fp,tp,thr=roc_curve(y,selected[tier]);thresholds[tier]=float(thr[np.argmax(tp-fp)])
  for cohort,df,pred in [('Development nested',train,selected[tier]),('Temporal',temp,None),('External',ee,None)]:
   yy=df.hospital_mortality.astype(int).to_numpy();pp=pred if pred is not None else cal.predict_proba(logit(np.clip(mod.predict_proba(proc.transform(df[columns],k))[:,1],1e-7,1-1e-7)).reshape(-1,1))[:,1];ci=bootstrap(yy,pp);r={'Tier':tier,'Selected_algorithm':best['Model'],'Cohort':cohort,'N':len(df),'Events':int(sum(yy)),'N_features':min(k,len(proc.names)) if k else len(proc.names),**metrics(yy,pp)}
   for key,value in ci.items():r[key+'_low'],r[key+'_high']=value
   rows.append(r);predictions[tier+'__'+cohort]=pp
   log(r)
 joblib.dump(models,LOCAL/'fitted_models.joblib');np.savez(LOCAL/'model_predictions.npz',**predictions,**{'OOF_'+k:v for k,v in OOF.items()})
 pd.DataFrame(rows).to_csv(OUT/'primary_performance_2000bootstrap.csv',index=False)
 pd.DataFrame([{'Tier':tier,'Model':name,**metrics(y,pred)} for key,pred in OOF.items() for tier,name in [key.split('__')]]).to_csv(OUT/'nested_algorithm_comparison.csv',index=False)
 (OUT/'thresholds.json').write_text(json.dumps(thresholds,indent=2),encoding='utf-8')
 (OUT/'design.json').write_text(json.dumps({'Random_seed':SEED,'Outer_folds':5,'Inner_folds':3,'Candidate_features':columns,'Predictor_domain':'age, gender, and time-stamped physiological measurements; no discharge diagnosis, administrative, microbiology or treatment variables','Imputation':'fold-local median','Missing_threshold':.4,'Correlation_threshold':.9,'Feature_selection':'LASSO + Boruta + XGBoost + LightGBM, recalculated in every inner and outer training partition','Calibration':'Logistic calibration on inner out-of-fold predictions; fitted only within each outer training partition, and on development-only OOF predictions for the frozen final models','Primary_tier':'Compact, 15 selected predictors','Development_N':len(train),'Temporal_N':len(temp),'External_N':len(ee)},indent=2),encoding='utf-8')
 log('NESTED ANALYSIS COMPLETE')
if __name__=='__main__':run()
