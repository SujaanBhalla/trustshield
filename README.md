# TrustShield

Fraud intelligence on the [Elliptic Bitcoin dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set):
203,769 Bitcoin transactions (nodes), 234,355 payment flows (edges), 165
anonymised features per transaction, and a time-based train/test split.

Two models are trained and evaluated on that split:

| Model | Type | Test fraud F1 |
|---|---|---|
| Random Forest | tabular, 100 trees, `class_weight="balanced"` | **0.8055** |
| GraphSAGE | graph neural network, 2 × `SAGEConv` | 0.6107 |

A Streamlit dashboard (`dashboard/app.py`) turns the saved Random Forest, the
real payment graph and the stored evaluation reports into an interactive
fraud-intelligence interface. It runs in two independent modes:

| Mode | Needs | Where it runs |
|---|---|---|
| **Synthetic Demo** (default) | only the repository - the dataset and model are regenerated from `src/training` with seed 42 | anywhere, including Streamlit Community Cloud |
| **Elliptic Research** | the licensed Elliptic CSVs and the Random Forest trained on them | a local checkout that has those artifacts |

---

## Deploy on Streamlit Community Cloud

The repository is deployable as it stands - nothing has to be uploaded or
generated first.

1. Open <https://share.streamlit.io> and click **Create app**.
2. When asked "Do you already have an app?", click **Yup, I have an app**.
3. Repository `SujaanBhalla/trustshield`, branch `main`, main file path
   `dashboard/app.py`.
4. Optional: choose a subdomain, for example `trustshield`.
5. Click **Deploy**. The build installs `requirements.txt` (no PyTorch, so the
   first deploy takes about a minute).

What happens on the platform:

* The default **Synthetic Demo** generates the 10,000-row dataset and trains its
  Random Forest in memory on the first page load (about two seconds), then keeps
  it in `st.cache_resource` for the life of the container. Nothing is written to
  disk and no Elliptic artifact is read.
* **Elliptic Research** is not available there: the licensed dataset is not in
  the repository, so the mode lists the files it is missing and how to run it
  locally instead of failing.
* `requirements.txt` is the deployed dependency set;
  `requirements-elliptic.txt` adds PyTorch and PyTorch Geometric for local
  research work only.
* `.streamlit/config.toml` is read from the repository root.

---

## Quickstart

```bat
:: 1. environment
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt          :: dashboard + synthetic demo
pip install -r requirements-elliptic.txt :: optional: Elliptic Research mode

:: 2. data - place the three Elliptic CSV files here:
::    data\raw\elliptic\raw\elliptic_txs_features.csv
::    data\raw\elliptic\raw\elliptic_txs_edgelist.csv
::    data\raw\elliptic\raw\elliptic_txs_classes.csv

:: 3. train + save the Random Forest (writes models/random_forest.joblib,
::    models/rf_feature_importance.csv and results/baseline_results.txt)
python -m src.training.baseline

:: 4. optional: train GraphSAGE (writes models/graphsage.pt and results/graphsage_results.txt)
python -m src.graph.graphsage

:: 5. run the dashboard
python -m streamlit run dashboard/app.py
```

The dashboard opens at <http://localhost:8501>.

Two caches are built on first use and reused afterwards, so the 690 MB feature
CSV is never parsed again and the Random Forest never re-scores the graph:

```bat
:: build/reuse both caches and print what is available
python -m dashboard.loaders
```

* `data\processed\dashboard\tx_metadata.npz` - transaction id and time step per
  node (one scan of the feature CSV, ~90 s cold, ~0.3 s after that)
* `data\processed\dashboard\rf_scores.npy` - fraud score for all 203,769 nodes
  (~20 s to compute, instant afterwards)

## Tests

```bat
python -m tests.test_dashboard
```

Dependency-free test runner (pytest is not installed in this environment), 14
checks. It verifies the stored reports, the feature importances, the risk bands,
the node/transaction-id alignment, that the cached scores match the saved model,
that every displayed edge is a real dataset edge, and that occlusion attribution
is reproducible. It also exercises the app end to end:

* Synthetic Demo mode renders and shows the synthetic metrics,
* the regenerated synthetic model reproduces the saved artifact and
  `results/synthetic_model_results.txt` exactly,
* the Synthetic Demo still renders on a checkout with **no** Elliptic files and
  no saved synthetic artifacts - the deployment case,
* Elliptic Research mode lists the missing licensed files instead of crashing,
* scoring works for a real transaction id and rejects an invalid one.

---

## Project structure

```
src/preprocessing/prepare_data.py   dataset summary (counts, masks, dtypes)
src/training/baseline.py            Random Forest: train, evaluate, save
src/graph/graphsage.py              GraphSAGE: train, evaluate, save
src/training/generate_synthetic_data.py  synthetic dataset generator (seed 42)
src/training/train_synthetic_model.py    synthetic features, split, fit, evaluate
src/training/validate_synthetic_data.py  synthetic dataset quality audit
dashboard/loaders.py                cached Elliptic access (no Streamlit import)
dashboard/synthetic.py              synthetic demo: saved artifacts or deterministic rebuild
dashboard/app.py                    Streamlit dashboard (both modes)
tests/test_dashboard.py             checks for the dashboard and deployment paths
.streamlit/config.toml              theme + Cloud configuration
requirements.txt                    deployed dependencies (no PyTorch)
requirements-elliptic.txt           research extras (PyTorch, PyTorch Geometric)
models/                             trained artifacts (gitignored)
results/                            stored evaluation reports (committed)
data/raw/elliptic/                  Elliptic CSVs (gitignored)
```

---

## Methodology

### Dataset and split

* 203,769 transactions, 234,355 directed payment edges, 165 features.
* Labels: **42,019 licit**, **4,545 illicit**, **157,205 unknown**.
* The official time-based split is used unchanged: **time steps 1-34 train**
  (29,894 labelled transactions) and **time steps 35-49 test** (16,670 labelled
  transactions). The two masks do not overlap.
* Unknown-label transactions are never used as supervision. They are scored by
  the model in the dashboard but have no ground truth.

Node `i` in the PyG graph is row `i` of `elliptic_txs_features.csv`, which is
also row `i` of `elliptic_txs_classes.csv` (both files list the same ids in the
same order - verified, not assumed). That is what lets the dashboard map a real
transaction id back to a node.

### Random Forest (`src/training/baseline.py`)

* 100 trees, `class_weight="balanced"`, `random_state=42`, trained on the
  labelled training transactions only.
* Evaluated once on the labelled test transactions; the report is written to
  `results/baseline_results.txt`.
* Saved with `joblib` to `models/random_forest.joblib`; feature importances to
  `models/rf_feature_importance.csv`.

### GraphSAGE (`src/graph/graphsage.py`)

* 2 × `SAGEConv` (165 → 64 → 2), dropout 0.5, Adam, fixed 200 epochs,
  inverse-frequency class weights, fixed 0.5 threshold.
* **Transductive evaluation.** The whole graph - including test and unlabelled
  nodes - is used for message passing, which is the standard Elliptic benchmark
  protocol. Test *features and edges* are inputs; test *labels* are never used
  for training, early stopping or threshold tuning. Results therefore describe
  how well the model separates future labelled transactions inside a graph it
  has seen, not inductive generalisation to an unseen graph.

### No leakage

* No test label is used for training, early stopping, threshold selection or
  any dashboard calculation.
* The dashboard's risk bands (0.25 / 0.50 / 0.80) are display conventions fixed
  in `dashboard/loaders.py`, not thresholds tuned on the test period.

---

## Results (stored, not recomputed by the dashboard)

Both models were evaluated on the same 16,670 labelled test transactions
(1,083 illicit).

| Metric | Random Forest | GraphSAGE |
|---|---|---|
| Fraud precision | 0.9065 | 0.5647 |
| Fraud recall | 0.7248 | 0.6648 |
| Fraud F1 | 0.8055 | 0.6107 |
| Average precision | 0.7951 | 0.6699 |
| Accuracy | 0.9773 | 0.9449 |
| True negatives | 15,506 | 15,032 |
| False positives | 81 | 555 |
| False negatives | 298 | 363 |
| True positives | 785 | 720 |

The Random Forest is better on every metric, including average precision, which
is threshold-free - so this is not an artefact of the 0.5 decision threshold.

---

## Dashboard

Five tabs, all driven by real artifacts:

1. **Overview** - transaction and edge counts, licit/illicit/unknown
   distribution, the official split, and transactions per time step with the
   train/test boundary marked.
2. **Model performance** - the stored reports from `results/*.txt` as a
   comparison table, a grouped bar chart and both confusion matrices. Nothing
   is recomputed or adjusted here.
3. **Risk scoring** - enter a transaction id and get the saved Random Forest's
   fraud probability, risk band, the dataset label shown separately as ground
   truth, and an explanation of which features drove the score.
4. **Suspicious transactions** - top-scoring transactions, with transactions the
   model was trained on excluded so the list is not dominated by in-sample
   fits. Unlabelled entries are model hypotheses, not confirmed fraud.
5. **Network** - breadth-first neighbourhood of a focus transaction drawn from
   the real edgelist with NetworkX and Plotly. Nodes can be coloured by dataset
   label (ground truth) or by model risk band (prediction), and the subgraph is
   capped by depth and node count for performance.

### Explainability

SHAP is **not** installed and no SHAP values are shown. Alerts are explained in
two real steps:

1. **Global feature importance** - the Random Forest's own impurity-based
   importances (`models/rf_feature_importance.csv`). The most influential
   features are f47, f55, f49, f41 and f53.
2. **Occlusion attribution per transaction** - each top feature is set to its
   training median in turn and the fraud probability is recomputed. The drop in
   probability is that feature's contribution to *this* alert. It is a
   measurement from the saved model, not a causal claim.

The Elliptic features are anonymised by the dataset publishers (f1-f93 local
transaction features, f94-f165 aggregated neighbourhood features), so the
dashboard can say *which* feature drove a score and how unusual its value is,
but it cannot give a human-readable business reason - and does not invent one.

### Performance notes

* The graph, the model, the score vector, the adjacency index and the training
  reference are each loaded once per server process (`st.cache_resource`);
  DataFrames use `st.cache_data`. No retraining happens on a Streamlit rerun.
* The 690 MB feature CSV is read once, only for its first two columns, and
  cached as an `.npz`.
* Both modes degrade gracefully. The Synthetic Demo regenerates its dataset and
  model when the gitignored artifacts are absent, and Elliptic Research lists
  the missing licensed files - checked before anything is loaded - instead of
  failing. The default mode never imports PyTorch or reads the Elliptic data.

---

## Limitations

* **Transductive evaluation for GraphSAGE.** Message passing sees the whole
  graph, including test-period nodes. This is the standard benchmark protocol
  but it is optimistic compared with live deployment.
* **Temporal shift.** Train is time steps 1-34, test is 35-49, and illicit
  activity changes over time. The Random Forest has no temporal component at
  all - the time step is not even among its features.
* **Unknown labels are unknown.** 157,205 transactions have no ground truth, so
  their scores cannot be validated. High scores there are hypotheses.
* **Untuned GraphSAGE.** The configuration was not tuned (a CPU sweep exceeded
  30 minutes and was abandoned) and training loss was still falling at epoch
  200, so it is not converged.
* **Fixed risk bands.** The 0.25 / 0.50 / 0.80 bands are display choices; a real
  deployment would pick operating points from a validation split.
* **Anonymised features.** Explanations identify influential features and how
  unusual their values are, not business meaning.
* **Not a detection system.** This is an offline analysis of a historical
  dataset, not a live transaction monitor.

## Data and artifact policy

`data/raw/`, `data/processed/` and `models/*.pt` are gitignored; the trained
Random Forest (`models/*.joblib`) and its importances CSV are gitignored too, so
they are regenerated by `python -m src.training.baseline`. The stored evaluation
reports in `results/` are committed because the dashboard reads them.

Nothing restricted is in this repository. The Elliptic CSVs and every artifact
derived from them stay local; the deployed app therefore runs the Synthetic Demo
only. That demo is self-contained: when
`data/processed/synthetic_bitcoin_transactions.csv` or
`models/synthetic_random_forest.joblib` is missing, the dashboard regenerates
them with `src.training.generate_synthetic_data.build_synthetic_dataset` and
`src.training.train_synthetic_model.train_synthetic_model` - the same seed,
split and hyperparameters - and keeps the result in memory.
