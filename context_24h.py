"""Examine diagnostic timing and compare predictions in the same patients."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import duckdb
import json
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
R=Path(__file__).resolve().parent
L=R/'local_data/cohort_inputs'
A=R/'results'
B=Path(os.environ['OSTEOMYELITIS_DATA_ROOT'])
M=B/'mimic-iv_3.1/mimic-iv-3.1'
E=B/'eicu_collaborative_research_database_2.0/base'
m=pd.read_parquet(L/'mimic_cohort.parquet')
e=pd.read_parquet(L/'eicu_cohort.parquet')
c=duckdb.connect();c.execute("SET threads=2");c.execute("SET memory_limit='512MB'")
c.register('m',m[['hadm_id']].astype(str));c.register('e',e[['patientunitstayid']].astype(str))
rd=lambda f:f"read_csv('{f.as_posix()}',header=true,all_varchar=true)"
icd="(icd_version='9' AND (icd_code LIKE '7300%' OR icd_code LIKE '7301%' OR icd_code LIKE '7302%')) OR (icd_version='10' AND (icd_code LIKE 'M86%' OR icd_code LIKE 'M462%'))"
md=c.execute(f"select hadm_id::bigint as hadm_id,icd_code,icd_version,seq_num::int as seq_num,long_title from {rd(M/'hosp/diagnoses_icd.csv.gz')} a join m using (hadm_id) left join {rd(M/'hosp/d_icd_diagnoses.csv.gz')} b using (icd_version,icd_code) where ({icd})").df()
ed=c.execute(f"""select patientunitstayid::bigint as rid,icd9code,diagnosisstring,diagnosisoffset::int as offs,diagnosispriority as priority from {rd(E/'diagnosis.csv.gz')} join e using (patientunitstayid) where replace(icd9code,'.','') LIKE '7300%' OR replace(icd9code,'.','') LIKE '7301%' OR replace(icd9code,'.','') LIKE '7302%' OR lower(diagnosisstring) LIKE '%osteomyelitis%'""").df()
assert len(m)==md.hadm_id.nunique()==582
assert len(e)==ed.rid.nunique()==210
ex=pd.read_parquet(L/'eicu_24h.parquet')
assert ex.index.equals(e.set_index('record_id').index)
assert np.array_equal(e.patientunitstayid,ex.index)
a=pd.read_parquet(L/'apache_comparator.parquet').set_index('patientunitstayid').reindex(ex.index).predictedhospitalmortality
ix=a.notna().to_numpy()
p=np.load(L/'model_predictions.npz')
ap=np.load(L/'apache_prediction_cache.npz')
assert np.allclose(a[ix],ap['APACHE'])
y=ex.hospital_mortality.astype(int).to_numpy()
assert np.array_equal(ap['y'],y[ix])
for k in ['Mini','Compact','Full']:
 assert np.allclose(p[k+'__External'][ix],ap[k])
t=ed.loc[ed.offs.le(1440)]
known=ex.index.isin(t.rid)
both=known&ix
complete=ex[['rdw_min','lactate_min','aptt_min']].notna().all(axis=1).to_numpy()
rows=[]
sv=pd.read_csv(M/'hosp/services.csv.gz',usecols=['hadm_id','curr_service','transfertime'])
sv=sv.loc[sv.hadm_id.isin(m.hadm_id)].merge(m[['hadm_id','intime']],on='hadm_id',validate='many_to_one')
assert sv.hadm_id.nunique()==582
ortho=sv.curr_service.eq('ORTHO')
by24=pd.to_datetime(sv.transfertime).le(pd.to_datetime(sv.intime)+pd.Timedelta(hours=24))
def add(src, label, mask, total):
 rows.append([src,label,int(mask.sum()),int(total.sum()),100*mask.sum()/total.sum()])
for name,mask in [('Development',m.approx_admit_year.le(2017)),('Temporal',m.approx_admit_year.ge(2018)),('All MIMIC-IV',m.hadm_id.notna())]:
 def match(test):return mask&m.hadm_id.isin(md.loc[test,'hadm_id'])
 add(name,'First listed',match(md.seq_num.eq(1)),mask)
 add(name,'ORTHO anytime',mask&m.hadm_id.isin(sv.loc[ortho,'hadm_id']),mask)
 add(name,'ORTHO by 24 h',mask&m.hadm_id.isin(sv.loc[ortho&by24,'hadm_id']),mask)
 ic=md.icd_version.eq('10')
 ten=match(ic)
 add(name,'ICD-10-CM',ten,mask)
 add(name,'Vertebral',match(ic&md.icd_code.str.startswith('M462')),ten)
 add(name,'Ankle and foot',match(ic&md.long_title.str.contains('ankle and foot',case=False,na=False)),ten)
for reg,mask,q in [('All eICU',np.ones(len(ex),bool),ed),('Recorded by 24 h',known,t),('Matched by 24 h',both,t)]:
 for site in ['extremity','vertebral']:
  add(reg,site,mask&ex.index.isin(q.loc[q.diagnosisstring.str.contains(site,case=False,na=False),'rid']),mask)
 add(reg,'All three inputs measured',mask&complete,mask)
 features=json.loads((A/'compact_features.json').read_text(encoding='utf8'))
 add(reg,'All 15 inputs measured',mask&ex[features].notna().all(axis=1).to_numpy(),mask)
 add(reg,'With APACHE-IVa',mask&ix,mask)
 add(reg,'Deaths',mask&(y==1),mask)
counts=pd.DataFrame(rows,columns=['Population','Characteristic','Count','Total','Percent'])
counts.to_csv(A/'diagnostic_context.csv',index=False)
print(counts.to_string(index=False))
assert known.sum()==168 and y[known].sum()==23
def auc(Y,P):
 n=Y.shape[1]
 d=Y.sum(axis=1)
 return ((rankdata(P,axis=1)*Y).sum(axis=1)-d*(d+1)/2)/(d*(n-d))
def assess(mask):
 Y=y[mask]
 I=np.random.default_rng(42).integers(len(Y),size=(2000,len(Y)))
 I=I[(Y[I].sum(axis=1)>0)&(Y[I].sum(axis=1)<len(Y))]
 I=np.vstack([np.arange(len(Y)),I])
 res=[]
 for k in ['APACHE-IVa','Compact','Mini','Full']:
  pred=a.to_numpy()[mask] if k=='APACHE-IVa' else p[k+'__External'][mask]
  assert np.isfinite(pred).all()
  score=auc(Y[I],pred[I])
  if k=='APACHE-IVa':ref=score
  diff=score-ref
  err=((Y[I]-pred[I])**2).mean(axis=1)
  res.append([k,len(Y),int(Y.sum()),pred.sum(),pred.sum()/Y.sum(),err[0],score[0],*np.percentile(score[1:],[2.5,97.5]),diff[0],*np.percentile(diff[1:],[2.5,97.5]),average_precision_score(Y,pred),*np.percentile(err[1:],[2.5,97.5])])
 return pd.DataFrame(res,columns=['Model','N','Deaths','Expected','E_O','Brier','AUROC','Low','High','Diff','Diff_low','Diff_high','AP','Brier_low','Brier_high'])
df=assess(both)
print(df.round(4).to_string(index=False))
df.to_csv(A/'paired_by_24h.csv',index=False)
th=json.loads((A/'thresholds.json').read_text(encoding='utf8'))['Compact']
pred=p['Compact__External']
above=pred>=th
pd.DataFrame([dict(Threshold=th,Deaths_above=int(y[above].sum()),Survivors_above=int((1-y[above]).sum()),
                   Deaths_below=int(y[~above].sum()),Survivors_below=int((1-y[~above]).sum()),
                   Expected=pred.sum(),Observed=int(y.sum()))]).to_csv(A/'external_classification.csv',index=False)
