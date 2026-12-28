"""Run in a new private working directory with credentialed database access."""
from pathlib import Path
import subprocess,sys,json,shutil
import pandas as pd,joblib
R=Path(__file__).resolve().parent
from nested_models import FoldProcessor
for name in ['extract_24h.py','nested_models.py','evaluate_models.py','predictor_contributions.py']:
 subprocess.run([sys.executable,str(R/name)],check=True)
L=R/'local_data/cohort_inputs';A=R/'results'
models=joblib.load(L/'fitted_models.joblib');m=models['Mini'];fs=[m['processor'].names[i] for i in m['processor'].order[:3]]
(A/'mini_features.json').write_text(json.dumps(fs,indent=2),encoding='utf8')
for name in ['benchmark_models.py','diagnosis_timing_sensitivity.py']:
 subprocess.run([sys.executable,str(R/name)],check=True)
base=pd.read_csv(A/'primary_performance_2000bootstrap.csv');b=pd.read_csv(A/'simple_benchmarks.csv')
for i,q in b.iterrows():
 if q.Model in ['Mini','Compact','Full']:
  z=base[base.Tier.eq(q.Model)&base.Cohort.eq(q.Cohort)].iloc[0]
  for k in ['AUROC_low','AUROC_high','AP_low','AP_high','Brier_low','Brier_high']:b.loc[i,k]=z[k]
b.to_csv(A/'simple_benchmarks.csv',index=False)
subprocess.run([sys.executable,str(R/'draw_figures.py')],check=True)

for name in ['context_24h.py','score_local.py','orthopaedic.py','plot_clinical.py']:
 subprocess.run([sys.executable,str(R/name)],check=True)
F=R/'figures'; (F/'manuscript').mkdir(exist_ok=True)
for src,dst in {'Figure_1_Population': 'Fig_1', 'Fig_2': 'Fig_2', 'Figure_2_Model_Architecture': 'Fig_S1', 'Supplementary_S1_Predictor_Availability': 'Fig_S2', 'Figure_3_Validation': 'Fig_S3', 'Figure_4_Clinical_Comparison': 'Fig_S4', 'Supplementary_S2_Validation_Robustness': 'Fig_S5', 'Supplementary_S3_Risk_and_Thresholds': 'Fig_S6', 'Figure_5_Interpretability': 'Fig_S7', 'Supplementary_S4_Individual_Explanations': 'Fig_S8', 'Supplementary_S5_Dependence': 'Fig_S9'}.items():
 shutil.copyfile(F/(src+'.png'),F/'manuscript'/(dst+'.png'))
