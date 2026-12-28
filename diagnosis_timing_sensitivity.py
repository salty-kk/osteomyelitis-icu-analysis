"""Evaluate eICU validation among patients with a diagnosis recorded by hour 24."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import duckdb
from benchmark_models import ci_metrics, metrics

R = Path(__file__).resolve().parent
L = R / 'local_data/cohort_inputs'
A = R / 'results'
E = Path(os.environ['OSTEOMYELITIS_DATA_ROOT']) / 'eicu_collaborative_research_database_2.0/base'
c = duckdb.connect()
c.execute("SET memory_limit='384MB'")
c.execute('SET threads=1')
csv = lambda p: f"read_csv('{p.as_posix()}',header=true,all_varchar=true)"
ee=pd.read_parquet(L/'eicu_cohort.parquet');ids=ee.patientunitstayid.astype(str).tolist();query=f"SELECT CAST(patientunitstayid AS BIGINT) patientunitstayid,min(try_cast(diagnosisoffset AS DOUBLE)) earliest_diagnosis_offset FROM {csv(E/'diagnosis.csv.gz')} WHERE (replace(icd9code,'.','') LIKE '7300%' OR replace(icd9code,'.','') LIKE '7301%' OR replace(icd9code,'.','') LIKE '7302%' OR lower(diagnosisstring) LIKE '%osteomyelitis%') AND patientunitstayid IN ({','.join(repr(x) for x in ids)}) GROUP BY patientunitstayid"
d=c.execute(query).df().set_index('patientunitstayid');ex=pd.read_parquet(L/'eicu_24h.parquet');ix=ex.index.map(d.earliest_diagnosis_offset.to_dict()).to_numpy()<=1440;y=ex.hospital_mortality.astype(int).to_numpy();z=np.load(L/'model_predictions.npz')
sens=[]
for tier in ['Mini','Compact','Full']:
 p=z[tier+'__External'];ci=ci_metrics(y[ix],p[ix]);v=metrics(y[ix],p[ix]);row={'Analysis':'eICU osteomyelitis recorded by 24 h','Model':tier,'N':int(sum(ix)),'Events':int(sum(y[ix]))}
 for j,k in enumerate(['AUROC','AP','Brier']):row[k]=v[j];row[k+'_low']=ci[0,j];row[k+'_high']=ci[1,j]
 sens.append(row)
pd.DataFrame(sens).to_csv(A/'diagnosis_timing_sensitivity.csv',index=False)
