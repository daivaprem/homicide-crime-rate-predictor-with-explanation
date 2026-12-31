# Explainable crime-risk forecast for Indian districts

Forecasts each district's **next-year homicide and violent-crime rate** (per 100,000 people) from NCRB crime history, Census 2001/2011 and
bordering districts, explains each forecast with SHAP, and shows it on an India map with what-if inputs.

## Run the dashboard

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py     # http://localhost:8501
```

## Rebuild everything (only if you change data or models)

```bash
python src/prepare_data.py         # a few seconds
python src/experiments.py          # about 8 minutes on 16 cores; add --summary to only redo the tables
python src/train.py                # about 30 seconds
python report/build_slides.py
python report/build_report.py
```

## Main results (homicide)

- Models clearly beat "same as last year": about 12% lower RMSE in 2009-2014 and 19% lower in 2020-2022.
- Neighbours' rates help a little. The graph network and census data add nothing clear on top.
- Full tables: `artifacts/experiment_results.csv`, intervals: `artifacts/comparisons.csv`.

## Files

| Path | What it is |
|---|---|
| `src/crosswalk.py` | every district name 2001-2022 -> its Census 2001 district (no fuzzy matching) |
| `src/prepare_data.py` | builds `data/processed/`; coverage checks in `match_report.json` |
| `src/model_lib.py` | shared features, GCN, XGBoost settings (used by experiments, training and the app) |
| `src/experiments.py` | 10 models, test years 2009-2014 and 2020-2022, 5 seeds, bootstrap intervals |
| `src/train.py` | final model, 2023 forecast, SHAP |
| `report/` | slides and report; `results_data.py` reads every quoted number from `artifacts/` |
| `old_version/` | the first version. Its results contain errors: do not use or quote them |

## Data (public copies on GitHub: check against NCRB / Census originals before publishing)

- NCRB district-wise IPC 2001-2012: `KshitiAnilKumar/Crime-Trend-Analysis-India`
- NCRB 2013 and 2014: `manassdhumal/India-Crime-Pattern-Analysis-Prediction-System` (its 2015-2022 file looks artificial and was rejected)
- NCRB 2017-2022: `gawdechinmay17/india-crime-analysis`
- Census 2001: `preetskhalsa97/census2001auto`; Census 2011: `nishusharma1608/India-Census-2011-Analysis`
- District polygons (GADM): `geohacker/india`

Religion and caste are excluded on purpose. Forecasts describe areas, never individuals.
