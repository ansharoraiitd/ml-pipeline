# Income Prediction — End-to-End ML Pipeline

Predicts whether an individual earns >$50K/year from census-style
attributes (Adult Income dataset). The focus isn't the model — it's
the pipeline around it: leakage-safe preprocessing, class imbalance
handling, SHAP explainability, and a deployed API.

**Live demo:** [API docs](https://income-prediction-api-513976967636.us-central1.run.app/docs)
*(Cloud Run free-tier services spin down when idle — first request may take a few seconds to cold-start.)*

---

## What this demonstrates

- **Leakage-safe preprocessing** — a single `sklearn.Pipeline` handles
  MNAR-aware missing value imputation, cardinality-aware categorical
  encoding, and feature engineering, fit only on training folds so
  nothing from the test set leaks into preprocessing decisions.
- **Class imbalance** — the target is ~24% positive. Addressed with
  SMOTE and class weighting, then threshold tuning (not the default
  0.5 cutoff) to raise minority-class recall from 40% to 66%.
- **Explainability** — SHAP values computed per-prediction, so every
  API response includes *why* the model predicted what it did, not
  just the prediction.
- **Deployment** — FastAPI serves the trained pipeline, containerised
  with Docker, deployed on GCP Cloud Run. A Streamlit frontend wraps
  the API for manual testing.
- **SQL feature engineering** — some features are engineered via SQL
  against a local SQLite copy of the data rather than pure pandas.

---

## Why these choices (full reasoning in `DECISIONS.md`)

Adult Income was chosen over a cleaner dataset specifically because
it has real missing data (encoded as `"?"`, not `NaN`), genuine class
imbalance, mixed categorical/numerical features, and a known
redundant-feature trap (`education` vs `education-num`). The capstone
(API + SHAP + deployment) extends this same repo rather than
starting fresh, since the cleaning and tuning decisions made in
Weeks 1–3 are the foundation the deployed model depends on.

---

## Project structure

```
ml-pipeline/
├── data_loader.py              # Loads + does initial pass on Adult Income
├── preprocessing.py            # Cleaning, missing-value handling (MNAR-aware)
├── feature_pipeline.py         # FeatureEngineer — the leakage-safe sklearn Pipeline
├── imbalance_handling.py       # SMOTE + class weighting
├── hyperparameter_tuning.py    # Tuning + threshold selection
├── shap_explainability.py      # Per-prediction SHAP values
├── sql_toolkit.py              # SQL-driven feature engineering (SQLite)
├── api.py                      # FastAPI service — trains once at startup, serves predictions
├── frontend/app.py             # Streamlit UI calling the API
├── Dockerfile                  # Container definition for Cloud Run
└── day*_week*_*.py             # Day-by-day build log (see below)
```

The `dayN_weekM_*.py` scripts are the incremental build log — each one
is a working step (load/explore → preprocess → pipeline → SQL
features → tuning → imbalance handling → SHAP) rather than a final
deliverable. The production-facing code is `api.py` and the modules
it imports.

---

## Results

| Metric | Before tuning | After SMOTE + threshold tuning |
|---|---|---|
| Minority-class recall | 40% | 66% |

(See `shap_summary.png`, `threshold_analysis.png` for the supporting plots.)

---

## Running locally

```bash
git clone https://github.com/ansharoraiitd/ml-pipeline
cd ml-pipeline
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run the API
uvicorn api:app --reload --port 8000
# → http://localhost:8000/docs

# Run the frontend (separate terminal)
cd frontend && pip install -r requirements.txt && streamlit run app.py
```

## Running with Docker

```bash
docker build -t ml-pipeline .
docker run -p 8000:8000 ml-pipeline
```

---

## Tech stack

Python · scikit-learn · imbalanced-learn (SMOTE) · SHAP · FastAPI ·
Streamlit · SQLite · Docker · GCP Cloud Run
