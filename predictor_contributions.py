from pathlib import Path
import numpy as np,pandas as pd,joblib,shap,warnings
from scipy.special import logit
from nested_models import FoldProcessor
warnings.filterwarnings('ignore');np.random.seed(42)
R=Path(__file__).resolve().parent;L=R/'local_data/cohort_inputs';O=R/'results'
models=joblib.load(L/'fitted_models.joblib');f=models['Compact'];proc=f['processor'];mod=f['model'];cal=f['calibrator']
m=pd.read_parquet(L/'mimic_24h.parquet');m=m[m.approx_admit_year.le(2017)];e=pd.read_parquet(L/'eicu_24h.parquet');features=[proc.names[i] for i in proc.order[:15]]
X=proc.transform(m,15);E=proc.transform(e,15)
def predict(z):return cal.predict_proba(logit(np.clip(mod.predict_proba(z)[:,1],1e-7,1-1e-7)).reshape(-1,1))[:,1]
ex=shap.KernelExplainer(predict,shap.kmeans(X,10));sv=ex.shap_values(X,nsamples=256,silent=True,l1_reg=0);ev=ex.shap_values(E,nsamples=256,silent=True,l1_reg=0)
np.savez(L/'shap_values.npz',Development=sv,External=ev,Base=ex.expected_value,Development_features=X,External_features=E)
assert np.max(abs(sv.sum(1)+ex.expected_value-predict(X)))<1e-5
pd.DataFrame({'Feature':features,'Development_mean_absolute':abs(sv).mean(0),'External_mean_absolute':abs(ev).mean(0)}).sort_values('Development_mean_absolute',ascending=False).to_csv(O/'shap_importance.csv',index=False)
print('SHAP completed for all development and external patients, probability scale including development-only calibration.',flush=True)
