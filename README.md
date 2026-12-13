# TrustShield — Synthetic Fraud Intelligence Platform

**ByteBloom · TrustShield**

An interactive fraud investigation and intelligence platform built on a synthetic
Bitcoin-style transaction dataset and a Random Forest trained on it. Six connected
sections: a command centre, an investigation studio with per-transaction
explainability, a relationship network explorer, a what-if simulator, a simulated
alert centre, and a model evaluation view.

> **Synthetic demonstration.** Every transaction, relationship and alert in this
> application is generated. The model is trained on that generated data. Nothing
> here describes real Bitcoin activity, and the metrics are not real-world fraud
> detection performance.

---

## What is in it

| Section | Purpose |
|---|---|
| **Command Center** | Portfolio overview: transactions analysed, suspicious and high-risk counts, average risk score, held-out model metrics, risk distribution, volume over time, alert summary. |
| **Transaction Investigation** | Search by transaction id or pick a row from the sortable table. Shows amount, timestamp, derived profile, risk score, classification, fraud probability, a plain-English investigation summary, feature contributions, and downloadable case reports. |
| **Fraud Network** | A generated transaction relationship graph drawn with NetworkX and Plotly. Click a node to inspect it, see suspicious clusters, and read exactly how the graph was generated. |
| **What-If Simulator** | Change amount, frequency, velocity, risk scores, fan-out, degree or time of day and watch the model re-score the transaction, with a before/after comparison and an isolated effect per input. |
| **Live Alert Center** | A replayed stream of flagged transactions with severity and status filters, and New / Under Investigation / Resolved triage held in Streamlit session state. |
| **Model Intelligence** | Precision, recall, F1, PR-AUC, ROC-AUC, accuracy, confusion matrix, ROC and PR curves, score separation, feature importance, and the exact model configuration. |

---

## Deploy on Streamlit Community Cloud

The repository is deployable as it stands. No dataset, model file or secret is
needed: the app generates the synthetic dataset and trains its model at startup.

1. Open <https://share.streamlit.io> and click **Create app**.
2. Repository `SujaanBhalla/trustshield`, branch `main`, main file path
   `dashboard/app.py`.
3. Optional: choose a subdomain, for example `trustshield`.
4. Click **Deploy**.

What happens on the platform:

* On the first page load the app generates 10,000 synthetic transactions and
  trains the Random Forest in memory (about 10-20 seconds on a small container),
  then keeps the result in `st.cache_resource` for the life of the process.
  Nothing is written to disk.
* `requirements.txt` is the complete deployed dependency set: Streamlit, Plotly,
  NetworkX, scikit-learn, joblib, NumPy and pandas.
* `.streamlit/config.toml` at the repository root supplies the dark theme.

---

## Run locally

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m streamlit run dashboard/app.py
```

The app opens at <http://localhost:8501> and works with an empty `data/` and
`models/` directory. If you have previously trained and saved the synthetic
artifacts, they are loaded instead of being regenerated:

```bat
python -m src.training.generate_synthetic_data   :: writes data/processed/synthetic_bitcoin_transactions.csv
python -m src.training.train_synthetic_model     :: writes models/synthetic_random_forest.joblib + results/synthetic_model_results.txt
```

Both paths produce the same model: `dashboard/synthetic.py` calls the training
scripts' own generator, feature engineering, split and estimator configuration.

---

## How it works

### The synthetic dataset

`src/training/generate_synthetic_data.py` builds 10,000 transactions with seed
42. It simulates ten behavioural archetypes with deliberate overlap, so the
classes are not trivially separable:

* legitimate: retail, merchant, high-frequency trader, institutional whale;
* fraudulent: large exit drain, smurfing/structuring, high-risk counterparty
  pair, mixer fan-out, and a low-and-slow "stealth" pattern.

Each row carries amount, frequency, sender and receiver risk scores, counterparty
count, average amount, velocity, network degree, a heuristic pattern score
computed from observable values only, a timestamp over 90 days, and the
`suspicious_pattern_score` / `fraud_label` columns.

### The model

`src/training/train_synthetic_model.py` derives 13 per-row features (the nine
numeric columns plus cyclical hour, day of week and an off-peak flag) and fits a
`RandomForestClassifier(n_estimators=250, max_depth=14, max_features="sqrt",
class_weight="balanced_subsample", random_state=42)` on an 80/20 stratified
split. Nothing cross-row is computed, so there is no leakage between train and
test.

### Risk bands

| Band | Fraud probability |
|---|---|
| Critical | ≥ 0.80 |
| High | ≥ 0.55 |
| Medium | ≥ 0.30 |
| Low | below 0.30 |

These are **display conventions**, fixed in `dashboard/analytics.py`, not
operating points tuned on the test split. "Flagged" means the probability is at
or above 0.50, which is the threshold the evaluation itself uses.

### Explainability

No SHAP values are shown and none are claimed. Contributions are measured by
**occlusion**: each feature group is set to its training-split median in turn and
the transaction is re-scored. The drop in fraud probability is that group's
contribution to this transaction. Time of day is occluded as a group (sin, cos and
the off-peak flag together) because the three only mean something jointly.

The interface separates three different things explicitly:

* **model probability** - the single score the classifier returned;
* **feature contribution** - how much one group of inputs moved that score;
* **global feature importance** - an impurity-based property of the whole model.

### The network

The graph is **generated**, and the app documents the method on the page:

1. every transaction is assigned to one of 180 cohorts by a seeded RNG (seed 7);
2. inside a cohort, transactions are chained in timestamp order;
3. each transaction gets two extra links to later members of the same cohort,
   which produces the fan-out shapes.

No edge represents a real blockchain relationship. Node risk values are the
model's output for that synthetic transaction.

### The alert stream

`analytics.build_alert_pool` takes every flagged transaction, orders it by
timestamp and gives it a stable `ALR-####` id. The centre replays that pool: the
first 12 arrive immediately, **Advance simulation** adds 10 more, and triage
status lives in `st.session_state`. There is no external streaming service and no
simulated clock beyond the dataset's own timestamps.

---

## Results

Measured on the 2,000 held-out synthetic transactions (250 fraudulent), seed 42:

| Metric | Value |
|---|---|
| Precision | 0.9673 |
| Recall | 0.9480 |
| F1-score | 0.9576 |
| PR-AUC (average precision) | 0.9917 |
| ROC-AUC | 0.9987 |
| Accuracy | 0.9895 |

Confusion matrix `[[TN, FP], [FN, TP]]` = `[[1742, 8], [13, 237]]`.

The full report is committed at `results/synthetic_model_results.txt` and is
reproduced by `python -m src.training.train_synthetic_model`.

**These numbers describe a generated dataset with designed-in class structure.
They say nothing about real-world Bitcoin fraud detection.**

---

## Tests

```bat
python -m tests.test_dashboard
```

A dependency-free runner (pytest is not required) that checks the data layer, the
analytics and the running Streamlit app. It covers the stored evaluation, the
deterministic rebuild, risk band boundaries, the split, the ROC/PR reproduction,
occlusion attribution, the what-if simulator, the generated network, alert status
transitions, case report contents, transaction search, and every navigation
section through Streamlit's `AppTest` - including a cold start with no saved
artifacts.

---

## Project structure

```
dashboard/app.py                    Streamlit UI: six sections, one entry point
dashboard/analytics.py              scoring, risk bands, explainability, network, alerts
dashboard/reports.py                case report CSV + Markdown generation
dashboard/theme.py                  palette, CSS, Plotly layout
dashboard/synthetic.py              the one synthetic pipeline (saved artifacts or rebuild)
src/training/generate_synthetic_data.py   synthetic dataset generator (seed 42)
src/training/train_synthetic_model.py     features, split, fit, evaluate
src/training/validate_synthetic_data.py   dataset quality audit
tests/test_dashboard.py             platform and app checks
.streamlit/config.toml              dark theme + Cloud configuration
requirements.txt                    deployed dependencies
results/synthetic_model_results.txt stored evaluation report
```

That is the whole repository: there is no second pipeline, no research mode and
no alternative dataset. Every module under `src/` is imported by the application
and is exercised by the test suite.

---

## Data and artifact policy

* `data/raw/`, `data/processed/` and `models/*.joblib`, `models/*.pt` are
  gitignored. Nothing generated is committed.
* The repository contains no third-party or licensed dataset: the synthetic data
  is generated at runtime by committed source.
* No credentials, tokens or `.env` files are used by this application.
* The deployed app reads only source-controlled Python and configuration files.

---

## Limitations

* **Synthetic only.** The dataset and its fraudulent scenarios were designed by
  the same project that trains the model. Performance here is not a forecast of
  real-world performance.
* **Bimodal scores.** With balanced class weights the forest is often extremely
  confident, so many scores sit near 0 or 1 and the High/Medium bands hold
  relatively few transactions.
* **Occlusion is not causal.** Setting a feature to its median and re-scoring
  measures model sensitivity, not real-world cause.
* **Derived transaction profile.** The dataset has no transaction-type column, so
  the interface derives one from amount, counterparty count and frequency
  thresholds. It is labelled as derived everywhere it appears.
* **The network is invented.** Cohort assignment is synthetic; only the node risk
  values are real model output.
* **Risk bands are display conventions**, not tuned operating points.
* **Alerts are a replay**, not a live monitor, and triage status lasts for the
  browser session.
* **In-sample rows.** Scores are shown for all 10,000 transactions, including the
  8,000 the model was trained on; the investigation page states which split a
  transaction belongs to.
