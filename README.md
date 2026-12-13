# TrustShield — AI-Powered Digital Fraud Intelligence

**ByteBloom · TrustShield**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-7.2-3F4F75?logo=plotly&logoColor=white)
![NetworkX](https://img.shields.io/badge/NetworkX-3.7-2C7FB8)

An interactive fraud investigation and intelligence platform built on a synthetic
Bitcoin-style transaction dataset and a Random Forest trained on it. TrustShield
turns a fraud classifier into an analyst-facing product: a portfolio command
centre, per-transaction investigation with model explainability, a relationship
network explorer, a live what-if simulator, a triageable alert centre, and a
full model evaluation view.

> ### ⚠️ Synthetic demonstration
> Every transaction, relationship and alert in this application is **generated**.
> The model is trained on that generated data. Nothing here describes real
> Bitcoin activity, and the metrics below are **not** real-world fraud detection
> performance. The dataset is designed by the same project that trains the model,
> so it carries none of the ambiguity of production financial data.

---

## Contents

- [Project identity](#project-identity)
- [Dashboard features](#dashboard-features)
- [Technology stack](#technology-stack)
- [Model performance](#model-performance)
- [Explainability](#explainability)
- [The synthetic dataset](#the-synthetic-dataset)
- [Running locally](#running-locally)
- [Deploy on Streamlit Community Cloud](#deploy-on-streamlit-community-cloud)
- [Tests](#tests)
- [Project structure](#project-structure)
- [Data and artifact policy](#data-and-artifact-policy)
- [Limitations](#limitations)

---

## Project identity

| | |
|---|---|
| **Project** | TrustShield |
| **Tagline** | AI-Powered Digital Fraud Intelligence |
| **Team** | ByteBloom |
| **Category** | AI / ML · Financial Fraud Detection |
| **Repository** | <https://github.com/SujaanBhalla/trustshield> |
| **Entry point** | `dashboard/app.py` |
| **Built with** | Python · Streamlit · scikit-learn · Plotly · NetworkX |

TrustShield is a complete, self-contained demonstration of an end-to-end fraud
intelligence workflow — data generation, model training, evaluation,
explainability, network analysis, simulation and reporting — with no external
dataset, service or credential required.

---

## Dashboard features

The application opens directly into the **Command Center**. A single radio
selector in the sidebar navigates the six sections below.

### 1. Command Center

The portfolio-level view an analyst would see first.

- **Six headline indicators** — transactions analysed, suspicious transactions
  detected, high-risk transactions, average transaction risk score, fraud
  detection rate, and held-out model performance.
- **Risk distribution** — a bar chart of transactions per risk band, and a
  stacked histogram of the full 0–100 score distribution coloured by severity.
- **Transaction volume over time** — daily transaction counts across the 90-day
  synthetic window, with the model's daily flag count overlaid as a line, so
  detection volume can be read against total traffic.
- **Alert summary** — feed counts by triage status and the five most recent
  alerts, with a pointer into the Live Alert Center.

### 2. Transaction Investigation

The core investigative workspace.

- **Search** any transaction by its ID (`BTC_SYN_000018`), filter the table by
  risk classification, restrict to suspicious transactions only, or page through
  up to 500 rows — sorted highest risk first.
- **Select a row** in the searchable table to open it, or type an ID to jump
  straight to that transaction.
- **Investigation summary** — a plain-English paragraph explaining what the
  model concluded and which signals drove it, headed by the transaction ID and a
  severity badge.
- **Transaction detail** — amount, timestamp, derived transaction profile, risk
  score (0–100), and the model's fraud probability, each on its own indicator.
- **Evaluation context** — states whether the row was part of the training split
  (an in-sample fit) or held out (a genuine out-of-sample prediction), alongside
  its synthetic ground-truth label.
- **Why was this flagged?** — the feature contribution chart and table, plus the
  model's global feature importance for comparison.
- **Case report** — download the full investigation as CSV or Markdown, with a
  preview and a generated report ID.

### 3. Fraud Network

Relationship analysis over the synthetic transaction graph.

- **Graph summary** — node count, edge count, generated cohort count and the
  number of flagged nodes.
- **Focus a transaction** — pick from the 200 highest-scoring transactions or
  click any node in the plot to re-centre the view on it.
- **Neighbourhood controls** — adjust traversal depth (1–3 hops) and cap the
  number of rendered nodes, so the view stays readable at any size.
- **Selected transaction panel** — cluster, risk score, fraud probability,
  connection count and amount for the focused node.
- **Suspicious clusters** — a ranked table of generated cohorts by flagged count,
  flagged share, mean and peak risk score.
- **Generation method** — an in-app expander documents exactly how the graph was
  built, so no edge is mistaken for a real blockchain relationship.

### 4. What-If Simulator

The platform's signature feature: a direct, hands-on read of model behaviour.

- **Modify any of ten inputs** — transaction amount, average amount, transaction
  frequency, unique counterparties, network degree, velocity, sender risk score,
  receiver risk score, heuristic pattern score, and time of day.
- **Live re-scoring** — the trained model scores the modified transaction on
  every interaction; nothing is cached or approximated.
- **Result panel** — original risk score, simulated risk score, the point
  difference, and the risk category transition (for example `Medium → Critical`).
- **Comparison chart** — a before/after bar comparison of the two scores.
- **What changed** — a plain-English narrative plus a table giving the
  **isolated effect** of each changed input, measured by reverting that single
  input and holding the rest of the simulation fixed.
- **Sensible defaults** — opens on the flagged transaction closest to the
  decision boundary, where a change can actually cross a band.

### 5. Live Alert Center

A simulated alert monitoring and triage interface.

- **Replayed alert stream** — every flagged transaction, ordered by timestamp and
  given a stable `ALR-####` identifier. The first 12 arrive immediately;
  **Advance simulation** brings in 10 more; **Reset feed** clears the triage
  state.
- **Severity and status filters** — narrow the queue by risk band or by triage
  state.
- **Alert queue** — alert ID, transaction ID, raise time, amount, severity, risk
  score, transaction profile and current status.
- **Triage actions** — mark the selected alert **Under Investigation**,
  **Resolved**, or reopen it as **New**, stored in Streamlit session state.
- **Per-alert detail** — severity, risk score and probability, amount and current
  status for the selected alert.

### 6. Model Intelligence

Full transparency on the model behind every score.

- **Six evaluation metrics** — precision, recall, F1-score, PR-AUC, ROC-AUC and
  accuracy, all measured on the held-out split.
- **Confusion matrix** — rendered as a heatmap with a companion table explaining
  each of the four outcomes in plain language, plus the catch rate and false
  alarm count at the 0.50 threshold.
- **Evaluation curves** — the ROC curve and the precision–recall curve, plotted
  from the model's actual scores.
- **Score separation** — held-out fraud probabilities split by true class, so the
  class separation behind the metrics is visible.
- **Global feature importance** — impurity-based importance across all 13
  features.
- **Dataset and model facts** — class balance, split sizes, estimator count, max
  depth, class weighting, random seed, decision threshold and artifact source.

---

## Technology stack

| Layer | Technology | Role in TrustShield |
|---|---|---|
| Application | **Python 3.12** | The single language for data generation, model training, analytics and the UI. |
| Application | **Streamlit** | Serves the six-section interface, manages widget state and session triage, and caches the trained platform per server process. |
| Machine learning | **scikit-learn** | `RandomForestClassifier` for fraud classification, plus the metrics, stratified split and ROC/PR curve computation used in evaluation. |
| Data processing | **pandas** | Loads the transaction table, derives per-row features, aggregates risk bands, timelines and cluster statistics. |
| Data processing | **NumPy** | Vectorised probability scoring, confusion matrix handling and curve arrays. |
| Visualisation | **Plotly** | Every interactive chart — risk distributions, volume timeline, attribution bars, confusion heatmap, ROC and PR curves, and the network graph. |
| Graph analysis | **NetworkX** | Builds the transaction relationship graph, computes bounded neighbourhoods, node degrees and connected-cluster statistics for the Fraud Network Explorer. |
| Reporting | **joblib** | Persists and reloads the trained model artifact bundle. |

**How the pieces connect.** `src/training/` generates the dataset and trains the
model. `dashboard/synthetic.py` exposes that one pipeline — loading the saved
artifacts when they exist, regenerating them in memory when they do not.
`dashboard/analytics.py` scores the full dataset, classifies risk, computes
attribution, builds the network and assembles the alert pool.
`dashboard/reports.py` renders case reports, and `dashboard/theme.py` supplies the
palette, CSS and shared Plotly layout. `dashboard/app.py` is the only Streamlit
entry point.

**Dependencies.** `requirements.txt` is the complete deployed set — seven pinned
packages (Streamlit, Plotly, NetworkX, scikit-learn, joblib, NumPy, pandas). There
is no deep-learning framework and no graph neural network in the deployed
application.

---

## Model performance

Measured on the **2,000 held-out synthetic transactions** (250 fraudulent) from an
80/20 stratified split with seed 42. These figures are reproduced by
`python -m src.training.train_synthetic_model` and stored in
[`results/synthetic_model_results.txt`](results/synthetic_model_results.txt).

| Metric | Value |
|---|---|
| **Precision** | 96.73% |
| **Recall** | 94.80% |
| **F1-score** | 95.76% |
| **PR-AUC** (average precision) | 99.17% |
| **ROC-AUC** | 99.8743% |
| **Accuracy** | 98.95% |

**Confusion matrix** at the 0.50 decision threshold, `[[TN, FP], [FN, TP]]`:

| | Predicted legitimate | Predicted fraudulent |
|---|---|---|
| **Actually legitimate** | 1,742 | 8 |
| **Actually fraudulent** | 13 | 237 |

The model catches 237 of 250 fraudulent transactions while raising 8 false
alarms across 1,750 legitimate ones.

**Model configuration**

```
RandomForestClassifier(
    n_estimators=250,
    max_depth=14,
    min_samples_split=6,
    min_samples_leaf=3,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=42,
)
```

**Most influential features** (impurity-based importance, all 13 features):

| Feature | Importance |
|---|---|
| Sender risk score | 0.2520 |
| Receiver risk score | 0.2473 |
| Heuristic pattern score | 0.1554 |
| Network degree | 0.1013 |
| Transaction velocity | 0.0773 |

> **These numbers describe a generated dataset with deliberately overlapping
> class structure.** They are a measure of how well the model recovers patterns
> the generator planted. They are not a forecast of real-world Bitcoin fraud
> detection performance and should never be presented as one.

*Note: the stored report rounds ROC-AUC to `0.9987`; 99.8743% is the value
recomputed from the ROC curve by the test suite.*

---

## Explainability

Explainability is a first-class feature, not an afterthought, and it is
implemented with a method that is actually run against the model.

**Method — occlusion attribution.** For each of 11 feature groups, the value is
replaced with its median across the training split and the transaction is
re-scored. The resulting drop in fraud probability is that group's contribution
to this specific transaction. Time of day is occluded as a single group (its sine,
cosine and off-peak flag together), because the three components only carry
meaning jointly.

**What the interface separates explicitly:**

- **Model probability** — the single fraud score the classifier returned for the
  transaction.
- **Feature contribution** — how much one group of inputs moved that score,
  measured by occlusion, signed (positive pushes towards fraud, negative pulls
  away).
- **Global feature importance** — an impurity-based property of the whole model
  that says nothing about any individual transaction.

**What it does not claim.** No SHAP values are computed or displayed, and the
interface says so. Contribution magnitudes measure model sensitivity, not
real-world causation — the What-If Simulator repeats that caveat wherever a score
moves.

### Risk bands

| Band | Fraud probability |
|---|---|
| **Critical** | ≥ 0.80 |
| **High** | ≥ 0.55 |
| **Medium** | ≥ 0.30 |
| **Low** | below 0.30 |

These are fixed **display conventions** defined in `dashboard/analytics.py`, not
operating points tuned on the test split. "Flagged" or "suspicious" means the
probability is at or above **0.50** — the same threshold the evaluation uses, so
the dashboard and the stored report always agree.

---

## The synthetic dataset

`src/training/generate_synthetic_data.py` builds **10,000 transactions** with seed
42 across a 90-day window. It simulates ten behavioural archetypes with
deliberate overlap, so the classes are not trivially separable:

- **Legitimate** — retail, merchant, high-frequency trader, institutional whale.
- **Fraudulent** — large exit drain, smurfing/structuring, high-risk counterparty
  pair, mixer fan-out, and a low-and-slow "stealth" pattern.

Each row carries amount, frequency, sender and receiver risk scores, counterparty
count, average amount, velocity, network degree, a heuristic pattern score
computed from observable values only, a timestamp, and the ground-truth
`fraud_label`.

**Feature engineering.** `src/training/train_synthetic_model.py` derives 13
per-row features: the nine numeric columns, plus cyclical hour (sine and cosine),
day of week, and an off-peak flag. Nothing cross-row is computed, so there is no
leakage between the training and test splits.

**Derived transaction profile.** The dataset has no transaction-type column, so
the interface derives one from documented thresholds over amount, counterparty
count and frequency (High-value transfer, Fan-out distribution, High-frequency
activity, Micro-payment, Standard transfer). It is labelled as derived wherever
it appears and is never presented as a dataset field.

### How the network is generated

The Fraud Network Explorer graph is **synthetic**, and the app documents the
method on the page:

1. Every transaction is assigned to one of **180 cohorts** by a seeded RNG
   (seed **7**).
2. Inside a cohort, transactions are chained in timestamp order.
3. Each transaction also receives **2** extra links to later members of the same
   cohort, producing fan-out shapes.

No edge represents a real blockchain relationship. Only the node risk values are
genuine model output.

### How the alert stream works

`analytics.build_alert_pool` takes every flagged transaction, orders it by
timestamp and assigns a stable `ALR-####` ID. The Live Alert Center replays that
pool — no external streaming service, no simulated clock beyond the dataset's own
timestamps — and triage status lives in Streamlit session state for the browser
session.

---

## Running locally

**Requirements:** Python 3.12 and pip.

```bat
git clone https://github.com/SujaanBhalla/trustshield.git
cd trustshield

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt

python -m streamlit run dashboard/app.py
```

The app opens at <http://localhost:8501> and **works with an empty `data/` and
`models/` directory**: on first load it generates the 10,000 synthetic
transactions and trains the Random Forest in memory (roughly 10–20 seconds), then
keeps the result in `st.cache_resource` for the life of the process. Nothing is
written to disk.

To persist the artifacts instead — useful for inspection or for reproducible
reports — run the pipeline directly:

```bat
python -m src.training.generate_synthetic_data   :: writes data/processed/synthetic_bitcoin_transactions.csv
python -m src.training.train_synthetic_model     :: writes models/synthetic_random_forest.joblib + results/synthetic_model_results.txt
python -m src.training.validate_synthetic_data   :: audits the generated dataset
```

Both paths produce the same model: `dashboard/synthetic.py` calls the training
scripts' own generator, feature engineering, split and estimator configuration.

---

## Deploy on Streamlit Community Cloud

The repository is deployable exactly as committed. No dataset, model file or
secret is required — the app generates its own data and trains its own model at
startup.

1. Open <https://share.streamlit.io> and click **Create app**.
2. Select **Yup, I have an app**.
3. Repository `SujaanBhalla/trustshield`, branch `main`, main file path
   `dashboard/app.py`.
4. Optionally choose a subdomain, for example `trustshield`.
5. Click **Deploy**.

What happens on the platform:

- The first page load generates the dataset and trains the model in memory, then
  caches it for the life of the container. Subsequent interactions are instant.
- `requirements.txt` is the complete dependency set — no deep-learning framework,
  no GPU and no dataset download.
- `.streamlit/config.toml` at the repository root supplies the dark theme and
  server configuration.

---

## Tests

```bat
python -m tests.test_dashboard
```

A dependency-free runner (pytest is not required) covering the analytics layer,
the model pipeline and the running Streamlit application. It currently runs **23
checks**, including:

- stored evaluation versus the pipeline's own metrics, and exact reproduction of
  the saved artifact;
- risk band boundaries, score classification, and the training/test split;
- ROC and PR curves recomputed from the stored metrics;
- occlusion attribution measured against the real model;
- What-If determinism and responsiveness to input changes;
- network determinism, documented generation method, and neighbourhood limits;
- alert pool, filters and status transitions;
- case report contents and both download formats;
- transaction search and ID resolution;
- every navigation section rendered through Streamlit's `AppTest`;
- a full cold start with **no** `data/`, `models/` or saved artifacts.

---

## Project structure

```
dashboard/
  app.py                          Streamlit UI — six sections, single entry point
  analytics.py                    scoring, risk bands, explainability, network, alerts
  reports.py                      case report generation (CSV + Markdown)
  theme.py                        dark palette, CSS, shared Plotly layout
  synthetic.py                    the one synthetic pipeline (saved artifacts or rebuild)

src/training/
  generate_synthetic_data.py      synthetic dataset generator (seed 42)
  train_synthetic_model.py        feature engineering, split, fit, evaluate
  validate_synthetic_data.py      dataset quality audit

tests/
  test_dashboard.py               analytics, pipeline and application checks

.streamlit/config.toml            dark theme and Cloud configuration
requirements.txt                  deployed dependencies (7 pinned packages)
results/synthetic_model_results.txt   stored evaluation report
```

That is the whole repository. There is no research mode, no alternative dataset
and no second pipeline: every module under `src/` is imported by the application
and exercised by the test suite.

---

## Data and artifact policy

- `data/raw/`, `data/processed/` and `models/*.joblib`, `models/*.pt` are
  gitignored — nothing generated is committed.
- The repository contains **no third-party or licensed dataset**. All synthetic
  data is produced at runtime by committed source code.
- No credentials, tokens or `.env` files are used by this application.
- The deployed app reads only source-controlled Python and configuration files.

---

## Limitations

- **Synthetic only.** The dataset and its fraudulent scenarios were designed by
  the same project that trains the model. Performance here is not a forecast of
  real-world performance.
- **Bimodal scores.** With balanced class weights the forest is often extremely
  confident, so most scores sit near 0 or 1 and the High/Medium bands hold
  relatively few transactions (on the committed seed: 1,127 Critical, 123 High,
  117 Medium, 8,633 Low).
- **Occlusion is not causal.** Setting a feature to its median and re-scoring
  measures model sensitivity, not real-world cause.
- **The network is invented.** Cohort assignment is synthetic; only the node risk
  values are real model output.
- **Risk bands are display conventions**, not tuned operating points.
- **Alerts are a replay**, not a live monitor, and triage status lasts only for
  the browser session.
- **In-sample rows.** Scores are shown for all 10,000 transactions, including the
  8,000 the model was trained on. The investigation page states which split each
  transaction belongs to.
- **No persistence.** Investigation state, filters and triage are held in
  Streamlit session state; there is no database or user accounts.

---

<p align="center">
  <strong>ByteBloom · TrustShield</strong><br>
  <sub>AI-Powered Digital Fraud Intelligence — synthetic demonstration only</sub>
</p>
