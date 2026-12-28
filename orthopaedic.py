"""Post hoc clinical analyses of existing admissions. No model fitting or patient data export."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import duckdb
import json
from scipy.stats import rankdata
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
proc=c.execute(f"select hadm_id::bigint as hadm_id,icd_code,icd_version,chartdate::date as dt,long_title from {rd(M/'hosp/procedures_icd.csv.gz')} a join m using (hadm_id) left join {rd(M/'hosp/d_icd_procedures.csv.gz')} b using (icd_version,icd_code)").df()
ds=c.execute(f"select hadm_id::bigint as hadm_id,icd_code,icd_version,seq_num::int as seq_num,long_title from {rd(M/'hosp/diagnoses_icd.csv.gz')} a join m using (hadm_id) left join {rd(M/'hosp/d_icd_diagnoses.csv.gz')} b using (icd_version,icd_code)").df()
link=c.execute(f"select hadm_id::bigint as hadm_id, discharge_location,dischtime::timestamp as h_end,admittime::timestamp as h_start, admission_location from {rd(M/'hosp/admissions.csv.gz')} join m using (hadm_id)").df()
ee=c.execute(f"select patientunitstayid::bigint as rid,hospitaldischargelocation,hospitaldischargeoffset::double as endmins,hospitaladmitoffset::double as startmins from {rd(E/'patient.csv.gz')} join e using (patientunitstayid)").df()
def on(df,cond):return m.hadm_id.isin(df.loc[cond,'hadm_id'])
ank=on(md,md.long_title.str.contains('ankle and foot',case=False,na=False))
v=on(md,md.icd_code.str.startswith('M462'))
new=on(md,md.icd_version.eq('10'))
p9=proc.icd_version.eq('9');p10=~p9;cd=proc.icd_code;desc=proc.long_title.fillna('')
amp=(p9&cd.str.match('^841[0-9]$')) | (p10&cd.str.startswith('0Y6'))
high=amp&((p9&cd.str.fullmatch('841[3-9]'))|(p10&~desc.str.contains('Foot|Toe',case=False)))
fus=p10&cd.str.startswith(('0RG','0SG'))&desc.str.contains('vertebr|cervic|lumbar|thoraci|lumbosacral|occipito',case=False)
m['group']=np.select([ank,v,new],['foot','vertebra','other10'],'other9')
m['ep']=np.where(m.approx_admit_year.le(2017),'Dev','Temp')
m['h_end']=link.set_index('hadm_id').h_end.reindex(m.hadm_id).values
m['disp']=link.set_index('hadm_id').discharge_location.reindex(m.hadm_id).values
m['home']=m.disp.isin(['HOME','HOME HEALTH CARE'])
m['from_snf']=link.set_index('hadm_id').admission_location.reindex(m.hadm_id).eq('TRANSFER FROM SKILLED NURSING FACILITY').to_numpy()
m['days']=(m.h_end-pd.to_datetime(m.intime)).dt.total_seconds()/86400-1
m['amp']=on(proc,amp)
m['high']=on(proc,high)
m['fusion']=on(proc,fus)
m['death']=m.hospital_mortality.astype(int)
m['diab']=on(ds,(ds.icd_version.eq('9')&ds.icd_code.str.startswith('250'))|(ds.icd_version.eq('10')&ds.icd_code.str.startswith(('E08','E09','E10','E11','E13'))))
m['esrd']=on(ds,ds.icd_code.isin(['5856','N186']))
m['live30']=(m.days.le(30)&m.death.eq(0))
e['death']=e.hospital_mortality.astype(int)
e['disp']=ee.set_index('rid').hospitaldischargelocation.reindex(e.record_id).values
e['home']=e.disp.eq('Home')
e['days']=ee.set_index('rid').endmins.reindex(e.record_id).values/1440-1
e['live30']=(e.days.le(30)&e.death.eq(0))
def site(q):
 return np.select([e.patientunitstayid.isin(q.loc[q.diagnosisstring.str.contains(site,case=False),'rid']) for site in ['extremity','vertebral']],['extremity','vertebra'],'other')
e['group']=site(ed)
e['early']=site(t)
from statistics import NormalDist
assert not (ank&v).any() and m.hadm_id.nunique()==582
assert not set(ed.loc[ed.diagnosisstring.str.contains('extremity'),'rid'])&set(ed.loc[ed.diagnosisstring.str.contains('vertebral'),'rid'])
assert not (set(md[md.icd_version.eq('9')].hadm_id)&set(md[md.icd_version.eq('10')].hadm_id))
assert m.days.gt(0).all() and e.days.gt(0).all() and e.uniquepid.nunique()==210
assert (m.hospital_expire_flag==m.death).all() and (e.disp.eq('Death')==e.death).all()
mb=c.execute(f"""select hadm_id::bigint as hadm_id,org_name,charttime::timestamp as tt from {rd(M/'hosp/microbiologyevents.csv.gz')} join m using (hadm_id) where spec_type_desc='BLOOD CULTURE' and test_name='Blood Culture, Routine'""").df()
mb=mb.merge(link,on='hadm_id',validate='many_to_one')
mb=mb[mb.tt.between(mb.h_start,mb.h_end)&~mb.org_name.fillna('').eq('CANCELLED')]
m['tested']=m.hadm_id.isin(mb.hadm_id)
m['aureus']=on(mb,mb.org_name.eq('STAPH AUREUS COAG +'))
m['abscess']=on(ds,ds.icd_code.isin(['3241','G061']))
m['care']=m.disp.isin(['SKILLED NURSING FACILITY','REHAB'])
m['ltac']=m.disp.eq('CHRONIC/LONG TERM ACUTE CARE')
m['unknown']=m.disp.isna()|((m.disp=='DIED')&(m.death==0))
m['skilled']=m.disp.eq('SKILLED NURSING FACILITY')
m['rehab']=m.disp.eq('REHAB')
e['care']=e.disp.isin(['Skilled Nursing Facility','Rehabilitation'])
e['ltac']=e.disp.eq('Nursing Home')
e['unknown']=e.disp.isna()
e['skilled']=e.disp.eq('Skilled Nursing Facility')
e['rehab']=e.disp.eq('Rehabilitation')
assert (m.disp[m.death==1]=='DIED').all()
m['risk']=np.nan
mm=pd.read_parquet(L/'mimic_24h.parquet')
assert mm.index.equals(m.set_index('record_id').index)
assert np.array_equal(mm.hospital_mortality,m.death) and np.array_equal(ex.hospital_mortality,e.death)
assert np.array_equal(mm.approx_admit_year,m.approx_admit_year)
temp=m.ep.eq('Temp')
m.loc[temp,'risk']=p['Compact__Temporal']
e['risk']=p['Compact__External']
e['apache']=a.to_numpy()
e['minicomp']=complete
m['minicomp']=mm[['rdw_min','lactate_min','aptt_min']].notna().all(axis=1).to_numpy()
th=json.loads((A/'thresholds.json').read_text(encoding='utf8'))['Compact']
for df in [m,e]:
 df['other']=~(df.home|df.care|df.ltac|df.unknown|df.death.eq(1))
 assert (df[['death','home','care','ltac','other','unknown']].astype(int).sum(axis=1)==1).all()
 df['out']=df.death.eq(0)
 df['still30']=df.days.gt(30)
 df['dead30']=df.days.le(30)&df.death.eq(1)
 df['home30']=df.home&df.days.le(30)
 df['age65']=df.age.ge(65)
def ci(x,n):
 if not n:return [np.nan]*3
 z=NormalDist().inv_cdf(.975)
 v=x/n
 cen=(v+z*z/(2*n))/(1+z*z/n)
 width=z*np.sqrt(v*(1-v)/n+z*z/(4*n*n))/(1+z*z/n)
 return [100*k for k in (v,cen-width,cen+width)]
rows=[]
def rec(label,k,x,n):
 rows.append([label,k,int(x),int(n),*ci(int(x),int(n))])
def report(label,d):
 n=len(d)
 for k in ['death','home','care','skilled','rehab','ltac','unknown','other','age65','dead30','still30','live30','home30','minicomp','diab','esrd','abscess','tested','aureus']:
  if k in d:rec(label,k,d[k].sum(),n)
 if 'tested' in d:rec(label,'aureusTested',d.aureus.sum(),d.tested.sum())
 rec(label,'careSurvivors',d.care.sum(),n-d.death.sum())
 rec(label,'homeSurvivors',d.home.sum(),n-d.death.sum())
 rec(label,'careKnown',d.care.sum(),n-d.death.sum()-d.unknown.sum())
 rec(label,'careExpanded',d.care.sum()+d.ltac.sum(),n-d.death.sum())
 rec(label,'deathCheck',d.death.sum()+d.disp.eq('DIED').mul(d.out).sum(),n)
qrows=[]
sites={'MIMIC':m,'Foot':m[ank],'Foot9':m[ank&~new],'Foot10':m[ank&new],'Spine':m[v],'Residual9':m[~new&~ank],'Residual10':m[new&~v&~ank],
 'Temporal':m[temp],'TempSites':m[temp&(ank|v)],'TempFoot':m[temp&ank],'TempSpine':m[temp&v],'TempOther':m[temp&~ank&~v],
 'External':e,'Documented':e[known],'DocSites':e[known&e.early.ne('other')],'DocExtremity':e[known&e.early.eq('extremity')],'DocSpine':e[known&e.early.eq('vertebra')],'DocOther':e[known&e.early.eq('other')],
 'AllExtremity':e[e.group.eq('extremity')],'AllSpine':e[e.group.eq('vertebra')],'NoEarly':e[~known]}
for label,d in sites.items():
 report(label,d)
 for k in ['age','days','icu_hours']:
  qrows.append([label,k,*d[k].quantile([.25,.50,.75]).to_list()])
pd.DataFrame(qrows,columns=['group','variable','q1','median','q3']).to_csv(A/'clinical_quartiles.csv',index=False)
# Code-linked procedure markers, independent of treatment indication.
dates=[]
for label,mask,flag in [('Foot',ank,amp),('Foot9',ank&~new,amp),('Foot10',ank&new,amp),('Spine',v,fus)]:
 d=m[mask].set_index('hadm_id')
 ops=proc[flag&proc.hadm_id.isin(d.index)].copy()
 assert ops.dt.notna().all()
 dt=ops.groupby('hadm_id').dt.min().reindex(d.index)
 bad=dt.lt(pd.to_datetime(d.admittime).dt.normalize())|dt.gt(pd.to_datetime(d.h_end).dt.normalize())
 off=(dt-pd.to_datetime(d.intime).dt.normalize()).dt.days
 n=dt.notna().sum()
 cats=[sum((off<0)&~bad),sum(off.isin([0,1])&~bad),sum((off>1)&~bad),sum(bad)]
 assert sum(cats)==n
 rec(label,'procedure',n,len(d))
 rec(label,'differentDates',ops.groupby('hadm_id').dt.nunique().gt(1).sum(),n)
 rec(label,'firstValid',n-sum(bad),len(d))
 rec(label,'firstLate',cats[2],n-sum(bad))
 if label!='Spine':
  rec(label,'ankleOrAbove',d.high.sum(),len(d))
  rec(label,'distalOnly',n-d.high.sum(),len(d))
 dates.append([label,len(d),n,*cats])
pd.DataFrame(dates,columns=['group','n','with_code','before','day0or1','day2plus','invalid']).to_csv(A/'clinical_dates.csv',index=False)
routes=[]
for label,mask,ops in [('Ankle or foot, amputation',ank,amp),('Vertebral, fusion',v,fus)]:
 d=m[mask & on(proc,ops)]
 survivors=d[d.out]
 assert len(d)==len(survivors)+d.death.sum()
 routes.append([label,len(d),d.death.sum(),len(survivors),survivors.home.sum(),survivors.care.sum(),
                survivors.ltac.sum(),survivors.other.sum()+survivors.unknown.sum(),*ci(survivors.care.sum(),len(survivors))])
pd.DataFrame(routes,columns=['group','N','deaths','survivors','home','care','ltac','other_or_unknown','percent','low','high']).to_csv(A/'clinical_procedures.csv',index=False)
# Side-specific sensitivity in ICD-10 records.
dd=md[md.hadm_id.isin(m.loc[new&ank,'hadm_id'])].copy()
dd['side']=dd.long_title.str.extract('(right|left) ankle and foot',expand=False).str.title()
aa=proc[amp&proc.hadm_id.isin(dd.hadm_id)].copy()
aa['side_op']=aa.long_title.str.extract('(Right|Left)',expand=False)
jj=dd[['hadm_id','side']].merge(aa[['hadm_id','side_op']],on='hadm_id').dropna()
rec('Foot10','sideCoded',jj.hadm_id.nunique(),aa.hadm_id.nunique())
rec('Foot10','sideMatched',jj.loc[jj.side.eq(jj.side_op),'hadm_id'].nunique(),jj.hadm_id.nunique())
# Restricted model checks in validation patients only. No submodel fitting.
def roc(Y,P):
 n=Y.shape[1];d=Y.sum(axis=1)
 return ((rankdata(P,axis=1)*Y).sum(axis=1)-d*(d+1)/2)/(d*(n-d))
def assess(d):
 y=d.death.to_numpy();p=d.risk.to_numpy();n=len(d)
 assert np.isfinite(p).all()
 rng=np.random.default_rng(20261225)
 ix=rng.integers(n,size=(2000,n))
 ix=ix[(y[ix].sum(axis=1)>0)&(y[ix].sum(axis=1)<n)]
 scores=roc(y[ix],p[ix])
 return [n,int(sum(y)),p.sum(),p.sum()/sum(y),np.mean((p-y)**2),roc(y[None,:],p[None,:])[0],*np.quantile(scores,[.025,.975]),len(ix)]
perf=[]
for group in ['Temporal','TempSites','TempFoot','TempSpine','TempOther','External','Documented','DocSites','DocExtremity','DocSpine','DocOther','NoEarly']:
 d=sites[group]
 if d.death.sum()>=10 and group not in ['Temporal','External','Documented']:perf.append([group,*assess(d)])
 for marker,cond in [('below',d.risk.lt(th)),('above',d.risk.ge(th))]:
  part=d[cond]
  for k in ['death','home','care','skilled','rehab','ltac','unknown','other']:
   rec(group+'_'+marker,k,part[k].sum(),len(part))
  for k in ['care','home','skilled','rehab']:
   rec(group+'_'+marker,k+'Survivors',part[k].sum(),part.out.sum())
  rec(group+'_'+marker,'careExpanded',part.care.sum()+part.ltac.sum(),part.out.sum())
  rec(group+'_'+marker,'fraction',cond.sum(),len(d))
pd.DataFrame(perf,columns=['group','N','Deaths','Expected','E_O','Brier','AUROC','Low','High','Valid']).to_csv(A/'clinical_validation.csv',index=False)
# Sensitivity to hospital sampling in the external series with a recorded diagnosis by 24 h.
def cluster(group,d):
 rng=np.random.default_rng(20261225)
 ids,rev=np.unique(d.hospitalid,return_inverse=True)
 blocks=[np.where(rev==j)[0] for j in range(len(ids))]
 Y=d.death.to_numpy();P=d.risk.to_numpy();C=d.care.to_numpy()
 stats=[]
 for b in range(2000):
  j=np.concatenate([blocks[i] for i in rng.integers(len(ids),size=len(ids))])
  y=Y[j];q=P[j];sel=(q<th)&(y==0)
  stats.append([float(C[j][sel].mean()) if sel.any() else np.nan,roc(y[None,:],q[None,:])[0] if y.min()!=y.max() else np.nan])
 return [group,len(ids),*np.nanpercentile(np.array(stats)[:,0]*100,[2.5,97.5]),*np.nanpercentile(np.array(stats)[:,1],[2.5,97.5])]
pd.DataFrame([cluster(g,sites[g]) for g in ['External','Documented']],columns=['group','hospitals','careLowPct','careHighPct','aucLow','aucHigh']).to_csv(A/'clinical_cluster.csv',index=False)
# Every patient is observed to discharge or death. Fractions do not use censoring at death.
paths=[]
for g in ['Foot10','Spine','Temporal','Documented']:
 d=sites[g]
 for t0 in range(31):
  left=(d.days.le(t0)&d.out).sum()
  died=(d.days.le(t0)&~d.out).sum()
  stays=len(d)-left-died
  paths.append([g,t0,len(d),left,died,stays,*ci(left,len(d))])
pd.DataFrame(paths,columns=['group','day','N','live_discharge','dead','still','percent','low','high']).to_csv(A/'clinical_trajectory.csv',index=False)
sens=[]
for label,d in [('Temporal',m[temp]),('External',e),('Documented',e[known]),('NoSNFtransfer',m[temp&~m.from_snf])]:
 for cutoff in [.05,th,.10]:
  f=d[d.risk.lt(cutoff)]
  n=int(f.out.sum())
  x=int(f.care.sum())
  sens.append([label,cutoff,len(f),int(f.death.sum()),n,x,int(f.skilled.sum()),int(f.rehab.sum()),*ci(x,n)])
pd.DataFrame(sens,columns=['group','cutoff','below','deaths','survivors','care','skilled','rehab','percent','low','high']).to_csv(A/'clinical_sensitivity.csv',index=False)
out=pd.DataFrame(rows,columns=['group','variable','count','n','percent','low','high'])
assert not out.duplicated(['group','variable']).any()
out.to_csv(A/'clinical_rates.csv',index=False)
print('Clinical summary complete',len(out))
