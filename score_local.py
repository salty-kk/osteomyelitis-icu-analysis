"""Reproduce calibrated predictions locally with the research models. No model export."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
import joblib
from nested_models import FoldProcessor

def predict(frame, fit):
    """Input columns use extract_24h.py names and units, with missing observations set to NaN."""
    proc = fit['processor']
    z = proc.transform(frame[proc.columns], fit['k'])
    raw = fit['model'].predict_proba(z)[:, 1]
    values = logit(np.clip(raw, 1e-7, 1 - 1e-7)).reshape(-1, 1)
    return fit['calibrator'].predict_proba(values)[:, 1]

def check(folder):
    fits = joblib.load(folder/'fitted_models.joblib')
    old = np.load(folder/'model_predictions.npz')
    temporal = pd.read_parquet(folder/'mimic_24h.parquet')
    temporal = temporal.loc[temporal.approx_admit_year.ge(2018)]
    ext = pd.read_parquet(folder/'eicu_24h.parquet')
    for tier, model in fits.items():
        for name, data in [('Temporal', temporal), ('External', ext)]:
            prob = predict(data, model)
            np.testing.assert_allclose(prob, old[tier+'__'+name], rtol=1e-7, atol=1e-9)
            print(name, tier, model['name'], model['parameters'], len(data),
                  round(roc_auc_score(data.hospital_mortality,prob),5),round(prob.sum(),3))

if __name__ == '__main__':
    check(Path(__file__).resolve().parent/'local_data/cohort_inputs')
