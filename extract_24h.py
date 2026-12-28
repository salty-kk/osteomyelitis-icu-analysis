"""Extract observations recorded in the first six and 24 hours of intensive care.
"""
from pathlib import Path
import json,concurrent.futures,traceback,os
import pandas as pd,numpy as np,duckdb
ROOT=Path(__file__).resolve().parent;LOCAL=ROOT/'local_data/cohort_inputs';LOCAL.mkdir(parents=True,exist_ok=True)
BASE=Path(os.environ['OSTEOMYELITIS_DATA_ROOT'])
M=BASE/'mimic-iv_3.1/mimic-iv-3.1';E=BASE/'eicu_collaborative_research_database_2.0/base'
def log(x):print(x,flush=True)
def rd(path,cols=None):return pd.read_csv(path,usecols=cols,low_memory=False)

def cohorts():
 c=conn()
 q=f"SELECT DISTINCT try_cast(subject_id AS BIGINT) AS subject_id,try_cast(hadm_id AS BIGINT) AS hadm_id FROM {csvsql(M/'hosp/diagnoses_icd.csv.gz')} WHERE (icd_version='9' AND (icd_code LIKE '7300%' OR icd_code LIKE '7301%' OR icd_code LIKE '7302%')) OR (icd_version='10' AND (icd_code LIKE 'M86%' OR icd_code LIKE 'M462%'))"
 ds=c.execute(q).df();broad_n=c.execute(f"SELECT count(DISTINCT hadm_id) FROM {csvsql(M/'hosp/diagnoses_icd.csv.gz')} WHERE (icd_version='9' AND icd_code LIKE '730%') OR (icd_version='10' AND (icd_code LIKE 'M86%' OR icd_code LIKE 'M462%'))").fetchone()[0]
 pat=rd(M/'hosp/patients.csv.gz');adm=rd(M/'hosp/admissions.csv.gz',['subject_id','hadm_id','admittime','dischtime','deathtime','hospital_expire_flag']);icu=rd(M/'icu/icustays.csv.gz')
 for col in ['intime','outtime']:icu[col]=pd.to_datetime(icu[col])
 # Select the first observed ICU admission per person.
 first=icu.sort_values(['subject_id','intime','stay_id']).drop_duplicates('subject_id')
 mm=first.merge(ds,on=['subject_id','hadm_id']).merge(pat,on='subject_id').merge(adm,on=['subject_id','hadm_id'])
 mm['admittime']=pd.to_datetime(mm.admittime);mm['age']=mm.anchor_age+mm.admittime.dt.year-mm.anchor_year
 bounds=mm.anchor_year_group.str.split(' - ',expand=True).astype(float);mm['approx_admit_year']=mm.admittime.dt.year+(bounds[0]+bounds[1])/2-mm.anchor_year
 mm['hospital_mortality']=mm.hospital_expire_flag;mm['icu_hours']=(mm.outtime-mm.intime).dt.total_seconds()/3600
 mm=mm[mm.age.ge(18)&mm.hospital_mortality.isin([0,1])].copy();m_before=len(mm);mm=mm[mm.icu_hours.ge(24)].copy()
 duration_m=len(mm)
 mm['deathtime']=pd.to_datetime(mm.deathtime,errors='coerce');mm['dischtime']=pd.to_datetime(mm.dischtime,errors='coerce')
 landmark=mm.intime+pd.Timedelta(hours=24)
 mm=mm[~(mm.deathtime.le(landmark)|mm.dischtime.le(landmark))].copy()
 mm['gender']=(mm.gender=='M').astype(int);mm['record_id']=mm.stay_id
 dd=c.execute(f"SELECT DISTINCT try_cast(patientunitstayid AS BIGINT) AS patientunitstayid FROM {csvsql(E/'diagnosis.csv.gz')} WHERE replace(icd9code,'.','') LIKE '7300%' OR replace(icd9code,'.','') LIKE '7301%' OR replace(icd9code,'.','') LIKE '7302%' OR lower(diagnosisstring) LIKE '%osteomyelitis%'").df()
 ep=rd(E/'patient.csv.gz',['patientunitstayid','patienthealthsystemstayid','uniquepid','age','gender','hospitaldischargeyear','unitvisitnumber','hospitalid','hospitaldischargestatus','unitdischargeoffset','hospitaldischargeoffset'])
 ep.age=pd.to_numeric(ep.age.replace('> 89','91'),errors='coerce')
 # Earliest observed discharge year; deterministic hospital-stay ID tie-breaker where dates are masked.
 # Within the selected hospitalization, unitvisitnumber resolves ICU sequence.
 first_e=ep.sort_values(['uniquepid','hospitaldischargeyear','patienthealthsystemstayid','unitvisitnumber','patientunitstayid']).drop_duplicates('uniquepid')
 ee=first_e.merge(dd[['patientunitstayid']].drop_duplicates(),on='patientunitstayid')
 ee['hospital_mortality']=ee.hospitaldischargestatus.map({'Alive':0,'Expired':1});ee['icu_hours']=ee.unitdischargeoffset/60
 ee=ee[ee.age.ge(18)&ee.hospital_mortality.notna()].copy();e_before=len(ee);ee=ee[ee.icu_hours.ge(24)].copy()
 duration_e=len(ee);ee=ee[pd.to_numeric(ee.hospitaldischargeoffset,errors='coerce').gt(1440)].copy()
 ee['gender']=(ee.gender=='Male').astype(int);ee['record_id']=ee.patientunitstayid
 flow_counts={'MIMIC_strict_diagnosis_admissions':len(ds),'MIMIC_broad_diagnosis_admissions':int(broad_n),'MIMIC_before_24h':m_before,'MIMIC_included':len(mm),'MIMIC_excluded_at_landmark':duration_m-len(mm),'eICU_excluded_at_landmark':duration_e-len(ee),'eICU_before_24h':e_before,'eICU_included':len(ee),'MIMIC_unique_patients':int(mm.subject_id.nunique()),'eICU_unique_patients':int(ee.uniquepid.nunique()),'MIMIC_temporal_patient_overlap':len(set(mm[mm.approx_admit_year.le(2017)].subject_id)&set(mm[mm.approx_admit_year.gt(2017)].subject_id))}
 mm.to_parquet(LOCAL/'mimic_cohort.parquet',index=False);ee.to_parquet(LOCAL/'eicu_cohort.parquet',index=False)
 (ROOT/'cohort_flow.json').write_text(json.dumps(flow_counts,indent=2),encoding='utf-8');log(flow_counts)
 return mm,ee

def conn():
 c=duckdb.connect();c.execute("SET memory_limit='384MB'");c.execute('SET threads=2');c.execute(f"SET temp_directory='{(LOCAL/'duckdb_temp').as_posix()}'");return c
def csvsql(f):return f"read_csv('{f.as_posix()}',header=true,all_varchar=true,auto_detect=true,ignore_errors=false)"

def mimic_chart(mm):
 out=LOCAL/'mimic_chart.parquet'
 if out.exists():return log('Using cached MIMIC chart observations')
 c=conn();co=mm[['stay_id','intime']].copy();co['stay_id']=co.stay_id.astype(str);c.register('cohort',co)
 items=[220045,220050,220179,220051,220180,220052,220181,225312,220210,224690,223761,223762,220277]
 q=f"""SELECT CAST(v.stay_id AS BIGINT) AS record_id, CAST(itemid AS INTEGER) AS itemid,
 try_cast(valuenum AS DOUBLE) AS value,
 epoch(try_cast(charttime AS TIMESTAMP)-c.intime)/3600 AS hour,
 epoch(greatest(try_cast(storetime AS TIMESTAMP),try_cast(charttime AS TIMESTAMP))-c.intime)/3600 AS available_hour
 FROM {csvsql(M/'icu/chartevents.csv.gz')} v INNER JOIN cohort c ON v.stay_id=c.stay_id
 WHERE try_cast(itemid AS INTEGER) IN ({','.join(map(str,items))}) AND try_cast(valuenum AS DOUBLE) IS NOT NULL
 AND try_cast(charttime AS TIMESTAMP)>=c.intime AND try_cast(charttime AS TIMESTAMP)<=c.intime+INTERVAL 24 HOUR"""
 log('Scanning original MIMIC chartevents');c.execute(f"COPY ({q}) TO '{out.as_posix()}' (FORMAT PARQUET)");log('MIMIC chart observations cached')

LABS={'wbc':[51300,51301],'platelet':[51265],'crp':[50889],'lactate':[50813],'albumin':[50862],'rdw':[51277],'hemoglobin':[51222],'creatinine':[50912],'bun':[51006],'ast':[50878],'alt':[50861],'bilirubin':[50885],'inr':[51237],'pt':[51274],'aptt':[51275],'calcium':[50893],'sodium':[50983],'potassium':[50971],'chloride':[50902],'bicarbonate':[50882],'glucose':[50931],'anion_gap':[50868]}
def mimic_lab(mm):
 out=LOCAL/'mimic_lab.parquet'
 if out.exists():return log('Using cached MIMIC laboratory observations')
 c=conn();co=mm[['hadm_id','stay_id','intime']].copy();co.hadm_id=co.hadm_id.astype(str);c.register('cohort',co);items=sum(LABS.values(),[])
 q=f"""SELECT c.stay_id AS record_id,CAST(itemid AS INTEGER) AS itemid,try_cast(valuenum AS DOUBLE) AS value,
 epoch(try_cast(charttime AS TIMESTAMP)-c.intime)/3600 AS hour,
 epoch(greatest(try_cast(storetime AS TIMESTAMP),try_cast(charttime AS TIMESTAMP))-c.intime)/3600 AS available_hour
 FROM {csvsql(M/'hosp/labevents.csv.gz')} v INNER JOIN cohort c ON v.hadm_id=c.hadm_id
 WHERE try_cast(itemid AS INTEGER) IN ({','.join(map(str,items))}) AND try_cast(valuenum AS DOUBLE) IS NOT NULL
 AND try_cast(charttime AS TIMESTAMP)>=c.intime AND try_cast(charttime AS TIMESTAMP)<=c.intime+INTERVAL 24 HOUR"""
 log('Scanning original MIMIC labevents');c.execute(f"COPY ({q}) TO '{out.as_posix()}' (FORMAT PARQUET)");log('MIMIC laboratory observations cached')

def eicu_events(ee,kind):
 out=LOCAL/f'eicu_{kind}.parquet'
 if out.exists():return log(f'Using cached eICU {kind}')
 c=conn();co=ee[['patientunitstayid']].astype(str);c.register('cohort',co)
 if kind=='vital':
  f='vitalPeriodic.csv.gz';off='observationoffset';fields=['heartrate','systemicmean','systemicsystolic','systemicdiastolic','respiration','temperature','sao2'];sel=','.join(f'try_cast({x} AS DOUBLE) AS {x}' for x in fields)
 elif kind=='aperiodic':
  f='vitalAperiodic.csv.gz';off='observationoffset';fields=['noninvasivemean','noninvasivesystolic','noninvasivediastolic'];sel=','.join(f'try_cast({x} AS DOUBLE) AS {x}' for x in fields)
 elif kind=='temperature':
  f='nurseCharting.csv.gz';off='nursingchartoffset';sel="lower(nursingchartcelltypevallabel) AS label,lower(nursingchartcelltypevalname) AS name,try_cast(nursingchartvalue AS DOUBLE) AS value,try_cast(nursingchartentryoffset AS DOUBLE)/60 AS entry_hour"
 else:
  f='lab.csv.gz';off='labresultoffset';sel='lower(labname) AS labname,try_cast(labresult AS DOUBLE) AS value,try_cast(labresultrevisedoffset AS DOUBLE)/60 AS revised_hour'
 q=f"SELECT CAST(v.patientunitstayid AS BIGINT) AS record_id,try_cast({off} AS DOUBLE)/60 AS hour,{sel} FROM {csvsql(E/f)} v INNER JOIN cohort c ON v.patientunitstayid=c.patientunitstayid WHERE try_cast({off} AS DOUBLE) BETWEEN 0 AND 1440"
 if kind=='temperature':q+=" AND (lower(nursingchartcelltypevallabel) LIKE '%temperature%' OR lower(nursingchartcelltypevalname) LIKE '%temperature%') AND try_cast(nursingchartvalue AS DOUBLE) IS NOT NULL"
 log(f'Scanning original eICU {kind}');c.execute(f"COPY ({q}) TO '{out.as_posix()}' (FORMAT PARQUET)");log(f'eICU {kind} cached')

def aggregate(mm,ee):
 mv=pd.read_parquet(LOCAL/'mimic_chart.parquet');ml=pd.read_parquet(LOCAL/'mimic_lab.parquet');ev=pd.read_parquet(LOCAL/'eicu_vital.parquet');ea=pd.read_parquet(LOCAL/'eicu_aperiodic.parquet');el=pd.read_parquet(LOCAL/'eicu_lab.parquet')
 # Observation-level ranges remove obvious recording artifacts before aggregation.
 vmap={'hr':[220045],'map':[220052,220181,225312],'sbp':[220050,220179],'dbp':[220051,220180],'resp_rate':[220210,224690],'temp':[223761,223762],'spo2':[220277]}
 limits={'hr':(0,300),'map':(0,300),'sbp':(0,400),'dbp':(0,300),'resp_rate':(0,70),'temp':(10,50),'spo2':(0,100)}
 nurse=pd.read_parquet(LOCAL/'eicu_temperature.parquet') if (LOCAL/'eicu_temperature.parquet').exists() else None
 ranges=[]
 for hours in [6,24]:
  for label,co in [('mimic',mm),('eicu',ee)]:
   result=co.copy().set_index('record_id');out=pd.DataFrame(index=result.index)
   for name,items in vmap.items():
    if label=='mimic':
     z=mv[mv.itemid.isin(items)&mv.hour.le(hours)&mv.available_hour.le(hours)].copy()
     if name=='temp':z.loc[z.itemid.eq(223761),'value']=(z.loc[z.itemid.eq(223761),'value']-32)*5/9
    else:
     col={'hr':'heartrate','map':'systemicmean','sbp':'systemicsystolic','dbp':'systemicdiastolic','resp_rate':'respiration','temp':'temperature','spo2':'sao2'}[name]
     z=ev[ev.hour.le(hours)][['record_id',col]].rename(columns={col:'value'}).copy()
     if name in ['map','sbp','dbp']:
      ac={'map':'noninvasivemean','sbp':'noninvasivesystolic','dbp':'noninvasivediastolic'}[name];z=pd.concat([z,ea[ea.hour.le(hours)][['record_id',ac]].rename(columns={ac:'value'})])
     if name=='temp':z.loc[z.value.gt(50),'value']=(z.loc[z.value.gt(50),'value']-32)*5/9
     if name=='temp' and nurse is not None:
      extra=nurse[nurse.hour.le(hours)&nurse.entry_hour.le(hours)].copy()
      unit=extra['name'].fillna('')+' '+extra['label'].fillna('');fahrenheit=unit.str.contains(r'\(f\)|fahrenheit',regex=True);unknown=~unit.str.contains(r'\(c\)|celsius|\(f\)|fahrenheit',regex=True)
      convert=fahrenheit|(unknown&extra.value.gt(50));extra.loc[convert,'value']=(extra.loc[convert,'value']-32)*5/9
      z=pd.concat([z,extra[['record_id','value']]],ignore_index=True)
    low,high=limits[name];bad=z.value.notna()&~(z.value.gt(low)&z.value.le(high));ranges.append({'cohort':label,'hours':hours,'variable':name,'observations':int(z.value.notna().sum()),'invalid_observations':int(bad.sum()),'range':f'>{low}, <= {high}'})
    z.loc[bad,'value']=np.nan;g=z.groupby('record_id').value
    for fun in ['min','max','mean']:out[name+'_'+fun]=getattr(g,fun)()
   emap={'wbc':['wbc x 1000'],'platelet':['platelets x 1000'],'crp':['crp','c-reactive protein'],'lactate':['lactate'],'albumin':['albumin'],'rdw':['rdw'],'hemoglobin':['hgb'],'creatinine':['creatinine'],'bun':['bun'],'ast':['ast (sgot)'],'alt':['alt (sgpt)'],'bilirubin':['total bilirubin'],'inr':['pt - inr'],'pt':['pt'],'aptt':['ptt'],'calcium':['calcium'],'sodium':['sodium'],'potassium':['potassium'],'chloride':['chloride'],'bicarbonate':['bicarbonate','hco3'],'glucose':['glucose'],'anion_gap':['anion gap']}
   for name,items in LABS.items():
    if label=='mimic':z=ml[ml.itemid.isin(items)&ml.hour.le(hours)&ml.available_hour.le(hours)].copy()
    else:z=el[el.labname.isin(emap[name])&el.hour.le(hours)&(el.revised_hour.le(hours)|el.revised_hour.isna())].copy()
    if name!='anion_gap':z.loc[z.value.le(0),'value']=np.nan
    g=z.groupby('record_id').value
    for fun in ['min','max']:out[name+'_'+fun]=getattr(g,fun)()
   out['age']=result.age;out['gender']=result.gender;out['hospital_mortality']=result.hospital_mortality;out['subject_key']=result.subject_id if label=='mimic' else result.uniquepid
   out['approx_admit_year']=result.approx_admit_year if label=='mimic' else result.hospitaldischargeyear
   if label=='eicu':out['hospitalid']=result.hospitalid
   out.to_parquet(LOCAL/f'{label}_{hours}h.parquet');log(f'{label} {hours}h: {out.shape}, {int(out.hospital_mortality.sum())} deaths')
 pd.DataFrame(ranges).to_csv(ROOT/'observation_ranges.csv',index=False)
 # Native APACHE-IVa mortality probabilities, without refitting, for paired external comparison.
 ap=rd(E/'apachePatientResult.csv.gz');ap=ap[ap.apacheversion.astype(str).str.lower().eq('iva')&ap.patientunitstayid.isin(ee.record_id)].copy()
 ap.predictedhospitalmortality=pd.to_numeric(ap.predictedhospitalmortality,errors='coerce');ap=ap[ap.predictedhospitalmortality.between(0,1)].sort_values('apachepatientresultsid').drop_duplicates('patientunitstayid')
 ap[['patientunitstayid','predictedhospitalmortality','apachescore']].to_parquet(LOCAL/'apache_comparator.parquet',index=False)

if __name__=='__main__':
 mm,ee=cohorts()
 with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
  fut=[pool.submit(mimic_chart,mm),pool.submit(mimic_lab,mm),pool.submit(eicu_events,ee,'vital'),pool.submit(eicu_events,ee,'aperiodic'),pool.submit(eicu_events,ee,'lab'),pool.submit(eicu_events,ee,'temperature')]
  for x in concurrent.futures.as_completed(fut):x.result()
 aggregate(mm,ee)
