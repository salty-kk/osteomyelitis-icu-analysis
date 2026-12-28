# Osteomyelitis in intensive care

Python scripts for a retrospective cohort study of in-hospital mortality and discharge destination in adults with a recorded diagnosis of osteomyelitis. The analyses use a 24-hour landmark after ICU admission. The primary model estimates subsequent in-hospital mortality. The site, procedure and discharge analyses are exploratory.

## Data access

This repository contains source code and software requirements only. Reproduction requires authorised access to MIMIC-IV v3.1 and eICU-CRD v2.0 through PhysioNet. Researchers must obtain access independently and follow the applicable data use agreements. No patient records, fitted models or patient-level predictions are distributed.

## Run the analysis

Use a separate, private copy of these files in an authorised environment. The scripts write patient-level extracts and fitted models to disk. Do not run them in a public or synchronised directory. Do not upload generated files to this repository.

1. Use Python 3.12.3 in an isolated environment. Consult `runtime_versions.json` for the recorded environment. Install the packages with `python -m pip install -r requirements.txt`.
2. Set the environment variable `OSTEOMYELITIS_DATA_ROOT` to the parent folder of the two database directories below. Retain the original compressed CSV files.
3. From the directory containing the scripts, run `python run_analysis.py`. Use an empty working copy for each new dataset. Intermediate files are cached locally.

```text
OSTEOMYELITIS_DATA_ROOT/
  mimic-iv_3.1/mimic-iv-3.1/
    hosp/
    icu/
  eicu_collaborative_research_database_2.0/base/
```

The MIMIC-IV hospital module supplies patient demographics, admissions, service assignments, diagnoses, procedures, code dictionaries, laboratory results and microbiology records. The ICU module supplies stays and charted measurements. The eICU scripts read the patient, diagnosis, vitalPeriodic, vitalAperiodic, nurseCharting, lab and apachePatientResult tables.

## Analysis files

| Files | Purpose |
| --- | --- |
| `run_analysis.py` | Runs the extraction, model development, validation, clinical analyses and figures in sequence. |
| `extract_24h.py` | Defines cohorts and derives measurements during the first six and 24 hours. |
| `nested_models.py` | Fits and calibrates models using nested cross-validation. |
| `evaluate_models.py`, `benchmark_models.py` | Estimate performance, compare with APACHE-IVa and evaluate sensitivity to measurement availability. |
| `predictor_contributions.py` | Estimates contributions to predictions on the probability scale. |
| `diagnosis_timing_sensitivity.py`, `context_24h.py` | Examine early diagnostic documentation and paired comparisons. |
| `score_local.py` | Recalculates probabilities using locally fitted models. |
| `orthopaedic.py` | Links anatomical site, coded procedures, blood cultures and discharge destinations. |
| `draw_figures.py`, `plot_cohort_flow.py`, `plot_clinical.py` | Generate the study figures. |

## Outputs

The scripts write summary statistics to `results/`, numbered plots to `figures/manuscript/` and intermediate files to `local_data/`. The clinical analyses use predictions from the original models without refitting by site. The development cohort determines the mortality threshold. Time to discharge is measured from the 24-hour landmark. Discharge destination describes the recorded setting at discharge and does not establish new functional impairment.
