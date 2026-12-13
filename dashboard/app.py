"""TrustShield - fraud intelligence dashboard.

Run with:  .venv\\Scripts\\python.exe -m streamlit run dashboard/app.py

Two independent modes:

* **Synthetic Demo** (the default) - a synthetic transaction dataset and its own
  Random Forest, rebuilt from ``src/training`` with the committed seed and split.
  It needs no Elliptic artifact at all, which is what makes it deployable on
  Streamlit Community Cloud. Its metrics are synthetic-only and say so.
* **Elliptic Research** - the licensed Elliptic Bitcoin dataset. Its artifacts
  are checked and loaded lazily, only when this mode is selected, so a
  deployment without the licensed files explains itself instead of crashing.

In research mode everything shown here comes from real artifacts on disk:

* the Elliptic graph itself (203,769 transactions, 234,355 payment edges),
* ``models/random_forest.joblib`` trained by ``src.training.baseline``,
* ``results/baseline_results.txt`` and ``results/graphsage_results.txt``, the
  evaluation reports those scripts wrote,
* ``models/rf_feature_importance.csv`` written alongside the model.

In research mode nothing is simulated: graph edges are real payment flows,
scores come from the saved forest, and dataset labels are always labelled as
ground truth, never as a model output. The GraphSAGE checkpoint is not loaded
or retrained here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ``streamlit run dashboard/app.py`` executes from the repository root, so put
# this file's directory on sys.path before importing the dashboard modules.
DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

import loaders  # noqa: E402 - needs the sys.path bootstrap above
import synthetic  # noqa: E402

# ---------------------------------------------------------------------------
# Presentation constants
# ---------------------------------------------------------------------------
LABEL_COLOURS = {
    loaders.LICIT: "#2f9e44",
    loaders.ILLICIT: "#c92a2a",
    loaders.UNKNOWN: "#868e96",
}
SPLIT_BOUNDARY = 35  # official split: time steps 1-34 train, 35-49 test
METRIC_ROWS = (
    ("precision", "Fraud precision"),
    ("recall", "Fraud recall"),
    ("f1", "Fraud F1"),
    ("average_precision", "Average precision"),
    ("accuracy", "Accuracy"),
)

st.set_page_config(
    page_title="TrustShield | Bitcoin Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Cached access to the real artifacts (one load per server process)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading Elliptic transaction graph...")
def get_graph():
    return loaders.load_graph()


@st.cache_resource(show_spinner="Loading transaction metadata...")
def get_metadata():
    return loaders.load_metadata()


@st.cache_resource(show_spinner="Loading Random Forest scores...")
def get_scores():
    return loaders.load_scores(get_graph())


@st.cache_resource(show_spinner="Loading saved Random Forest model...")
def get_model():
    return loaders.load_model()


@st.cache_resource(show_spinner="Indexing payment edges...")
def get_adjacency():
    return loaders.adjacency(get_graph())


@st.cache_resource(show_spinner=False)
def get_edge_arrays():
    return loaders.edge_arrays(get_graph())


@st.cache_resource(show_spinner="Preparing training reference...")
def get_training_reference():
    return loaders.training_reference(get_graph())


@st.cache_data(show_spinner=False)
def get_importances():
    try:
        return loaders.load_feature_importance()
    except FileNotFoundError:
        return pd.DataFrame(columns=["feature", "importance", "index", "kind"])


@st.cache_data(show_spinner=False)
def get_results():
    return loaders.load_stored_results()


@st.cache_resource(show_spinner="Preparing the synthetic demo model...")
def get_synthetic_evaluation():
    """Saved synthetic artifacts when present, deterministic rebuild otherwise.

    ``dashboard.synthetic`` reuses ``src.training``'s own generator, feature
    engineering, split and Random Forest configuration, so the model built in
    memory is the same one the training script saves - and it needs no Elliptic
    artifact at all. Caching keeps that work to once per server process instead
    of once per rerun.
    """
    return synthetic.load_or_build()


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def label_counts(y):
    return {label: int((y == label).sum()) for label in loaders.LABEL_NAMES}


def format_int(value):
    return f"{int(value):,}"


def split_name(node, train_mask, test_mask):
    if train_mask[node]:
        return "train (steps 1-34)"
    if test_mask[node]:
        return "test (steps 35-49)"
    return "unlabelled period"


def highlight_table(scores, y, time_steps, tx_ids, train_mask, test_mask, scope, limit):
    """Top-scoring transactions, excluding nodes the model was trained on."""
    eligible = ~train_mask
    if scope == "Unlabelled only":
        eligible = eligible & (y == loaders.UNKNOWN)
    elif scope == "Labelled only":
        eligible = eligible & (y != loaders.UNKNOWN)

    candidate_index = np.flatnonzero(eligible)
    if candidate_index.size == 0:
        return pd.DataFrame()

    order = candidate_index[np.argsort(-scores[candidate_index])][:limit]
    return pd.DataFrame(
        {
            "txId": tx_ids[order].astype("int64"),
            "node": order.astype("int64"),
            "time step": time_steps[order].astype("int16"),
            "fraud score": np.round(scores[order].astype(float), 4),
            "risk band": [loaders.risk_band(float(s))[0] for s in scores[order]],
            "dataset label": [loaders.LABEL_NAMES[int(y[i])] for i in order],
            "period": [split_name(int(i), train_mask, test_mask) for i in order],
        }
    )


def network_figure(order, edges, scores, y, time_steps, tx_ids, center, colour_mode):
    graph = nx.Graph()
    graph.add_nodes_from(order)
    graph.add_edges_from(edges)
    position = nx.spring_layout(graph, seed=42, k=1.4 / np.sqrt(max(len(order), 2)))

    fig = go.Figure()

    edge_x, edge_y = [], []
    for a, b in edges:
        edge_x += [position[a][0], position[b][0], None]
        edge_y += [position[a][1], position[b][1], None]
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=0.7, color="#ced4da"),
            hoverinfo="skip",
            showlegend=False,
            name="payment edge",
        )
    )

    if colour_mode == "Dataset label (ground truth)":
        categories = [(label, loaders.LABEL_NAMES[label], LABEL_COLOURS[label])
                      for label in (loaders.ILLICIT, loaders.LICIT, loaders.UNKNOWN)]
        node_colour = {node: LABEL_COLOURS[int(y[node])] for node in order}
        node_group = {node: loaders.LABEL_NAMES[int(y[node])] for node in order}
    else:
        categories = []
        node_colour, node_group = {}, {}
        for _, name, colour in loaders.RISK_BANDS:
            categories.append((name, f"Score: {name}", colour))
        for node in order:
            band, colour = loaders.risk_band(float(scores[node]))
            node_colour[node] = colour
            node_group[node] = f"Score: {band}"

    for _, name, colour in categories:
        nodes = [node for node in order if node_group[node] == name]
        if not nodes:
            continue
        fig.add_trace(
            go.Scatter(
                x=[position[n][0] for n in nodes],
                y=[position[n][1] for n in nodes],
                mode="markers",
                name=name,
                marker=dict(size=12, color=colour, line=dict(width=1, color="white")),
                customdata=[
                    [
                        format_int(tx_ids[n]),
                        loaders.LABEL_NAMES[int(y[n])],
                        f"{float(scores[n]):.4f}",
                        int(time_steps[n]),
                    ]
                    for n in nodes
                ],
                hovertemplate=(
                    "txId %{customdata[0]}<br>"
                    "dataset label: %{customdata[1]}<br>"
                    "model fraud score: %{customdata[2]}<br>"
                    "time step: %{customdata[3]}<extra></extra>"
                ),
            )
        )

    # Mark the focus transaction so the centre of the neighbourhood is obvious.
    fig.add_trace(
        go.Scatter(
            x=[position[center][0]],
            y=[position[center][1]],
            mode="markers+text",
            text=["focus"],
            textposition="top center",
            marker=dict(
                size=20,
                color=node_colour[center],
                line=dict(width=3, color="#1c1c1c"),
                symbol="diamond",
            ),
            name="focus transaction",
            hoverinfo="skip",
            showlegend=True,
        )
    )

    fig.update_layout(
        template="plotly_white",
        height=640,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
        dragmode="pan",
    )
    return fig


# ---------------------------------------------------------------------------
# Dashboard mode selector
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Dashboard mode")
    dashboard_mode = st.radio(
        "Choose a mode",
        ("Synthetic Demo", "Elliptic Research"),
        index=0,
        help="Synthetic Demo runs anywhere. Elliptic Research needs the licensed "
        "dataset and its trained model on this machine.",
    )

if dashboard_mode == "Synthetic Demo":
    st.title("🛡️ TrustShield")
    st.caption("Digital Fraud Intelligence · Synthetic Demo Mode")

    st.info(
        "This mode uses an independently generated synthetic transaction "
        "dataset and its separately trained Random Forest model. "
        "It does not load the Elliptic dataset or its restricted artifacts."
    )

    elliptic_missing = loaders.elliptic_missing_files()
    with st.sidebar:
        st.header("Elliptic Research")
        if elliptic_missing:
            st.caption(
                "Unavailable here: the licensed dataset and its derived "
                f"artifacts are not in this checkout ({len(elliptic_missing)} "
                "of 3 Elliptic data files missing). The Synthetic Demo above "
                "is unaffected."
            )
        else:
            st.caption("Available: the licensed Elliptic artifacts were found.")

    try:
        demo = get_synthetic_evaluation()
    except (FileNotFoundError, KeyError, ValueError, ImportError) as exc:
        st.error(f"Synthetic evaluation artifacts are unavailable: {exc}")
        st.stop()

    metrics = demo["metrics"]

    metric_columns = st.columns(5)
    metric_items = (
        ("Precision", metrics["precision"]),
        ("Recall", metrics["recall"]),
        ("F1-score", metrics["f1_score"]),
        ("PR-AUC", metrics["average_precision_pr_auc"]),
        ("ROC-AUC", metrics["roc_auc"]),
    )

    for column, (label, value) in zip(metric_columns, metric_items):
        column.metric(label, f"{value:.2%}")

    accuracy_col, sample_col, model_col = st.columns(3)
    accuracy_col.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    sample_col.metric(
        "Synthetic transactions", format_int(demo["total_rows"])
    )
    model_col.metric("Held-out test rows", format_int(demo["test_rows"]))

    left, right = st.columns(2)

    with left:
        matrix = demo["confusion_matrix"]
        fig = go.Figure(
            go.Heatmap(
                z=matrix,
                x=["Predicted legitimate", "Predicted fraud"],
                y=["Actually legitimate", "Actually fraud"],
                colorscale="Blues",
                text=[[format_int(v) for v in row] for row in matrix],
                texttemplate="%{text}",
                showscale=False,
            )
        )
        fig.update_layout(
            title="Synthetic test-set confusion matrix",
            template="plotly_white",
            height=320,
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig, width="stretch")

    with right:
        st.markdown("**Dataset composition**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Class": ["Legitimate", "Fraudulent"],
                    "Transactions": [
                        demo["legit_rows"],
                        demo["fraud_rows"],
                    ],
                    "Share": [
                        demo["legit_rows"] / demo["total_rows"],
                        demo["fraud_rows"] / demo["total_rows"],
                    ],
                }
            ).assign(
                Share=lambda table: table["Share"].map(
                    lambda value: f"{value:.2%}"
                )
            ),
            hide_index=True,
            width="stretch",
        )

        st.caption(
            f"Random Forest · {len(demo['bundle']['model'].estimators_)} "
            f"estimators · seed {demo['bundle']['random_seed']} · "
            f"{'saved artifact' if demo['source'] == 'disk' else 'regenerated in this session'} "
            f"· trained {demo['bundle']['trained_at_utc']}."
        )

    st.subheader("Feature importance")
    importance = demo["importance"].head(13).sort_values("importance")

    importance_figure = go.Figure(
        go.Bar(
            x=importance["importance"],
            y=importance["feature"],
            orientation="h",
            marker_color="#4c78a8",
            text=importance["importance"].map(lambda value: f"{value:.3f}"),
            textposition="outside",
        )
    )
    importance_figure.update_layout(
        template="plotly_white",
        height=480,
        margin=dict(l=10, r=55, t=25, b=10),
        xaxis_title="Feature importance",
        yaxis_title="",
    )
    st.plotly_chart(importance_figure, width="stretch")

    st.warning(
        "**Research/demo limitation:** These metrics describe performance "
        "on an artificially generated dataset with patterns designed into "
        "its class distributions. They do not establish real-world Bitcoin "
        "fraud detection accuracy or generalisation to live transactions."
    )

    st.caption("TrustShield · Synthetic Demo · Not a live fraud detection system.")

    st.stop()


# ---------------------------------------------------------------------------
# Elliptic Research: check the licensed artifacts before loading anything
# ---------------------------------------------------------------------------
missing_elliptic = loaders.elliptic_missing_artifacts()
if missing_elliptic:
    st.title("🛡️ TrustShield")
    st.caption("Digital Fraud Intelligence · Elliptic Research Mode")
    st.error(
        "**Elliptic Research mode is not available in this deployment.** "
        "It needs the licensed Elliptic Bitcoin dataset and the Random Forest "
        "trained on it. Neither is published with this repository: the dataset "
        "is distributed under its own licence, and the model and cache files "
        "are generated locally from it."
    )
    st.markdown("**Missing artifacts**")
    for item in missing_elliptic:
        st.markdown(f"- `{item}`")
    st.info(
        "To enable this mode, run TrustShield from a checkout that has the "
        "licensed files:\n\n"
        "```bat\n"
        "pip install -r requirements-elliptic.txt\n"
        "python -m src.training.baseline\n"
        "python -m streamlit run dashboard/app.py\n"
        "```\n\n"
        "Place `elliptic_txs_features.csv`, `elliptic_txs_classes.csv` and "
        "`elliptic_txs_edgelist.csv` in `data/raw/elliptic/raw/` first."
    )
    st.markdown(
        "The **Synthetic Demo** mode in the sidebar is fully functional here "
        "and needs none of these files."
    )
    st.stop()


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
try:
    data = get_graph()
    y = loaders.labels(data)
    train_mask = data.train_mask.cpu().numpy()
    test_mask = data.test_mask.cpu().numpy()
    tx_ids, time_steps, txid_lookup = get_metadata()
    scores = get_scores()
except (ImportError, OSError, RuntimeError) as exc:
    st.error(
        "The Elliptic artifacts could not be loaded, so this mode is disabled:"
        f"\n\n`{exc}`\n\nUse **Synthetic Demo** in the sidebar - it needs no "
        "licensed data."
    )
    st.stop()
counts = label_counts(y)

st.title("🛡️ TrustShield")
st.caption(
    "Bitcoin anti-money-laundering intelligence on the Elliptic dataset - "
    "203,769 transactions, 234,355 payment flows, Random Forest scoring."
)

headline = st.columns(4)
headline[0].metric("Transactions", format_int(data.num_nodes))
headline[1].metric("Payment flows", format_int(data.num_edges))
headline[2].metric(
    "Illicit (dataset label)",
    format_int(counts[loaders.ILLICIT]),
    f"{counts[loaders.ILLICIT] / data.num_nodes:.1%} of transactions",
    delta_color="inverse",
)
headline[3].metric(
    "Unlabelled",
    format_int(counts[loaders.UNKNOWN]),
    f"{counts[loaders.UNKNOWN] / data.num_nodes:.1%} of transactions",
)

with st.sidebar:
    st.header("Data & model status")
    st.write(
        f"**Graph** · {format_int(data.num_nodes)} nodes · "
        f"{format_int(data.num_edges)} edges · {data.num_node_features} features"
    )
    st.write(
        f"**Official split** · train steps 1-34 "
        f"({format_int(train_mask.sum())} labelled) · test steps 35-49 "
        f"({format_int(test_mask.sum())} labelled)"
    )
    model_ready = loaders.MODEL_PATH.exists()
    st.write(
        f"**Random Forest** · {'`models/random_forest.joblib`' if model_ready else 'model file missing'}"
    )
    st.write(
        f"**Score cache** · {'ready' if loaders.SCORES_PATH.exists() else 'built on demand'}"
    )
    st.divider()
    st.caption(
        "Scores are the saved Random Forest's probability of illicit. "
        "Dataset labels are ground truth from Elliptic and are never used to "
        "train the dashboard or to tune anything on the test period."
    )
    st.divider()
    st.caption(
        "Features are anonymised by the dataset publishers (f1-f165), so an "
        "alert can be explained by *which* feature drove it and how unusual "
        "its value is - not by a human-readable business reason."
    )


def confusion_figure(metrics, title):
    matrix = np.array(
        [
            [metrics["true_negatives"], metrics["false_positives"]],
            [metrics["false_negatives"], metrics["true_positives"]],
        ]
    )
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["predicted licit", "predicted illicit"],
            y=["actually licit", "actually illicit"],
            colorscale="Blues",
            text=[[format_int(v) for v in row] for row in matrix],
            texttemplate="%{text}",
            showscale=False,
            hovertemplate="%{y} / %{x}: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_white",
        title=title,
        height=280,
        margin=dict(l=10, r=10, t=50, b=10),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def score_distribution_figure(scores, y):
    fig = go.Figure()
    for label in (loaders.LICIT, loaders.ILLICIT, loaders.UNKNOWN):
        mask = y == label
        fig.add_trace(
            go.Histogram(
                x=scores[mask],
                name=loaders.LABEL_NAMES[label],
                marker_color=LABEL_COLOURS[label],
                opacity=0.75,
                nbinsx=50,
                histnorm="probability",
            )
        )
    fig.update_layout(
        template="plotly_white",
        barmode="overlay",
        height=360,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="Random Forest fraud score",
        yaxis_title="share of transactions",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
    )
    return fig


tabs = st.tabs(
    [
        "Overview",
        "Model performance",
        "Risk scoring",
        "Suspicious transactions",
        "Network",
        "Synthetic model evaluation",
    ]
)
(
    overview_tab,
    performance_tab,
    scoring_tab,
    suspicious_tab,
    network_tab,
    synthetic_tab,
) = tabs


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------
with overview_tab:
    st.subheader("Dataset overview")
    left, right = st.columns([3, 2])

    with left:
        names = [loaders.LABEL_NAMES[label] for label in (loaders.LICIT, loaders.ILLICIT, loaders.UNKNOWN)]
        values = [counts[label] for label in (loaders.LICIT, loaders.ILLICIT, loaders.UNKNOWN)]
        colours = [LABEL_COLOURS[label] for label in (loaders.LICIT, loaders.ILLICIT, loaders.UNKNOWN)]
        fig = go.Figure(
            go.Bar(
                x=values,
                y=names,
                orientation="h",
                marker_color=colours,
                text=[f"{v:,} ({v / data.num_nodes:.1%})" for v in values],
                textposition="outside",
            )
        )
        fig.update_layout(
            template="plotly_white",
            height=280,
            margin=dict(l=10, r=60, t=30, b=10),
            title="Licit / illicit / unknown distribution (dataset labels)",
            xaxis_title="transactions",
        )
        st.plotly_chart(fig)

    with right:
        st.markdown("**Official time-based split**")
        st.dataframe(
            pd.DataFrame(
                {
                    "period": ["train (time steps 1-34)", "test (time steps 35-49)"],
                    "labelled transactions": [
                        format_int(train_mask.sum()),
                        format_int(test_mask.sum()),
                    ],
                    "illicit": [
                        format_int(int((train_mask & (y == loaders.ILLICIT)).sum())),
                        format_int(int((test_mask & (y == loaders.ILLICIT)).sum())),
                    ],
                    "licit": [
                        format_int(int((train_mask & (y == loaders.LICIT)).sum())),
                        format_int(int((test_mask & (y == loaders.LICIT)).sum())),
                    ],
                }
            ),
            hide_index=True,
        )
        st.caption(
            "The 157,205 unknown-label transactions are never used as training "
            "signal. They are scored by the model but have no ground truth."
        )

    st.subheader("Transactions over time")
    frame = pd.DataFrame(
        {
            "time step": time_steps,
            "label": [loaders.LABEL_NAMES[int(v)] for v in y],
        }
    )
    pivot = (
        frame.groupby(["time step", "label"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["Licit", "Illicit", "Unknown"], fill_value=0)
    )
    fig = go.Figure()
    for name, colour in (("Licit", LABEL_COLOURS[0]), ("Illicit", LABEL_COLOURS[1]), ("Unknown", LABEL_COLOURS[2])):
        fig.add_trace(
            go.Bar(
                x=pivot.index,
                y=pivot[name],
                name=name,
                marker_color=colour,
                hovertemplate="time step %{x}<br>%{y:,} transactions<extra></extra>",
            )
        )
    fig.add_vline(
        x=SPLIT_BOUNDARY - 0.5,
        line=dict(color="#1c1c1c", dash="dash", width=1.5),
        annotation_text="train | test split",
        annotation_position="top",
    )
    fig.update_layout(
        template="plotly_white",
        barmode="stack",
        height=380,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis_title="time step (1 = earliest)",
        yaxis_title="transactions",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
    )
    st.plotly_chart(fig)
    st.caption(
        "Illicit volume changes sharply across time steps, which is why a "
        "time-based split matters: the model is always evaluated on later "
        "transactions than it was trained on."
    )


# ---------------------------------------------------------------------------
# Model performance (stored results only)
# ---------------------------------------------------------------------------
with performance_tab:
    st.subheader("Stored evaluation results")
    results = get_results()
    available = {name: m for name, m in results.items() if m is not None}

    if not available:
        st.error(
            "No stored results found. Generate them with "
            "`python -m src.training.baseline` and `python -m src.graph.graphsage`."
        )
    else:
        for name, metrics in results.items():
            if metrics is None:
                st.warning(f"No stored report for {name} (results file missing).")

        rows = []
        for key, label in METRIC_ROWS:
            row = {"metric": label}
            for name in ("Random Forest", "GraphSAGE"):
                metrics = results.get(name)
                row[name] = f"{metrics[key]:.2%}" if metrics else "n/a"
            if all(results.get(name) for name in ("Random Forest", "GraphSAGE")):
                row["difference"] = (
                    f"{(results['Random Forest'][key] - results['GraphSAGE'][key]) * 100:+.1f} pts"
                )
            else:
                row["difference"] = "n/a"
            rows.append(row)

        comparison = pd.DataFrame(rows)
        st.dataframe(comparison, hide_index=True)

        fig = go.Figure()
        for name, colour in (("Random Forest", "#1c7ed6"), ("GraphSAGE", "#f08c00")):
            if name not in available:
                continue
            fig.add_trace(
                go.Bar(
                    name=name,
                    x=[label for _, label in METRIC_ROWS],
                    y=[available[name][key] for key, _ in METRIC_ROWS],
                    marker_color=colour,
                    text=[f"{available[name][key]:.1%}" for key, _ in METRIC_ROWS],
                    textposition="outside",
                )
            )
        fig.update_layout(
            template="plotly_white",
            barmode="group",
            height=380,
            margin=dict(l=10, r=10, t=30, b=10),
            yaxis=dict(title="score", range=[0, 1.05]),
            legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
        )
        st.plotly_chart(fig)

        columns = st.columns(max(len(available), 1))
        for column, (name, metrics) in zip(columns, available.items()):
            with column:
                st.plotly_chart(confusion_figure(metrics, f"{name} (test period)"))

        st.caption(
            "Both models were evaluated on the same 16,670 labelled test "
            "transactions (time steps 35-49). These numbers are read from "
            "`results/baseline_results.txt` and `results/graphsage_results.txt`; "
            "the dashboard does not recompute or adjust them."
        )
        if available:
            test_n = sum(
                available[name].get("true_positives", 0)
                + available[name].get("false_positives", 0)
                + available[name].get("false_negatives", 0)
                + available[name].get("true_negatives", 0)
                for name in available
            )
            st.caption(f"Confusion matrices above contain {format_int(test_n // max(len(available), 1))} test transactions per model.")


# ---------------------------------------------------------------------------
# Risk scoring
# ---------------------------------------------------------------------------
with scoring_tab:
    st.subheader("Transaction risk scoring")
    st.caption(
        "The saved Random Forest (`models/random_forest.joblib`) scores the "
        "165 anonymised transaction features. The dataset label, when it "
        "exists, is shown separately as ground truth - it is never an input."
    )

    if not loaders.MODEL_PATH.exists():
        st.error(
            "`models/random_forest.joblib` is missing, so scoring is disabled. "
            "Create it with:\n\n```\npython -m src.training.baseline\n```"
        )
    else:
        raw_txid = st.text_input(
            "Transaction id",
            placeholder="e.g. 230425980",
            help="Any of the 203,769 transaction ids in the Elliptic dataset. "
            "Press Enter to score it.",
        )

        node = None
        if raw_txid.strip():
            node, error = loaders.resolve_txid(raw_txid, txid_lookup)
            if error:
                st.error(error)

        if node is None:
            st.info(
                "Enter a transaction id above, or pick one from the "
                "**Suspicious transactions** tab and paste its id here."
            )
        else:
            model = get_model()
            transaction = data.x[node].cpu().numpy().reshape(1, -1)
            probability = float(model.predict_proba(transaction)[0, loaders.ILLICIT])
            band, band_colour = loaders.risk_band(probability)
            observed = int(y[node])

            left, mid, right, far = st.columns(4)
            left.metric("Fraud score", f"{probability:.4f}")
            mid.metric("Risk band", band)
            right.metric("Dataset label", loaders.LABEL_NAMES[observed])
            far.metric("Time step", f"{int(time_steps[node])}")

            if observed == loaders.UNKNOWN:
                st.caption(
                    f"txId `{format_int(tx_ids[node])}` has **no ground-truth label** "
                    "in the Elliptic dataset. The score is the model's estimate only."
                )
            else:
                st.caption(
                    f"txId `{format_int(tx_ids[node])}` is labelled "
                    f"**{loaders.LABEL_NAMES[observed]}** by the dataset publishers "
                    f"({split_name(node, train_mask, test_mask)})."
                )

            st.markdown(
                f"<div style='padding:0.6rem 0.9rem;border-left:6px solid {band_colour};"
                f"background:rgba(0,0,0,0.03);border-radius:4px;'>"
                f"<strong>{band} risk</strong> &nbsp;·&nbsp; fraud probability "
                f"{probability:.2%} &nbsp;·&nbsp; degree "
                f"{len(get_adjacency().get(node, ()))} payment connections</div>",
                unsafe_allow_html=True,
            )

            st.subheader("Why this transaction was flagged")
            st.caption(
                "Start from the Random Forest's global feature importance, then "
                "measure how much each of those features moves *this* score: the "
                "feature is set to its training median and the probability is "
                "recomputed. This is an occlusion attribution computed from the "
                "saved model - SHAP is not installed, so no SHAP values are shown."
            )

            importances = get_importances()
            top_features = importances.head(6)["index"].tolist()
            train_x, _ = get_training_reference()
            medians = np.median(train_x, axis=0)

            attribution = loaders.occlusion_attribution(
                model, transaction, medians, top_features
            )
            attribution["kind"] = [
                loaders.feature_kind(int(name[1:]) - 1) for name in attribution["feature"]
            ]
            attribution["value"] = [float(transaction[0, i]) for i in top_features]
            attribution["training median"] = [float(medians[i]) for i in top_features]
            attribution["percentile in training"] = [
                f"{loaders.feature_percentile(train_x[:, i], float(transaction[0, i])):.1%}"
                for i in top_features
            ]
            attribution["effect"] = np.where(
                attribution["delta"] > 0.01,
                "pushes score up",
                np.where(attribution["delta"] < -0.01, "pushes score down", "little effect"),
            )
            attribution = attribution.rename(
                columns={
                    "feature": "feature",
                    "delta": "score drop if neutralised",
                    "neutralised_score": "score with feature at median",
                }
            )
            if attribution.empty:
                st.warning(
                    "`models/rf_feature_importance.csv` is missing, so per-feature "
                    "attribution is unavailable. Regenerate it with "
                    "`python -m src.training.baseline`."
                )
            st.dataframe(
                attribution[
                    [
                        "feature",
                        "kind",
                        "value",
                        "percentile in training",
                        "score drop if neutralised",
                        "effect",
                    ]
                ].round(4),
                hide_index=True,
            )

            st.info(
                "The Elliptic features are anonymised by the dataset publishers "
                f"({loaders.NUM_LOCAL_FEATURES} local transaction features, "
                f"{loaders.NUM_FEATURES - loaders.NUM_LOCAL_FEATURES} aggregated "
                "neighbourhood features). This explains *which* feature drove the "
                "alert and how unusual its value is - it does not tell you a "
                "business reason, and the dataset does not provide one."
            )


# ---------------------------------------------------------------------------
# Suspicious transactions
# ---------------------------------------------------------------------------
with suspicious_tab:
    st.subheader("Suspicious transaction highlights")
    st.caption(
        "Ranked by the saved Random Forest's fraud score. Transactions the model "
        "was trained on (labelled, time steps 1-34) are excluded so the list is "
        "not dominated by in-sample fits."
    )

    controls = st.columns([2, 2, 2])
    scope = controls[0].radio(
        "Scope",
        ("Unlabelled only", "Labelled only", "All non-training transactions"),
        index=0,
    )
    limit = controls[1].slider("Transactions to show", 10, 50, 20, step=5)
    sort_choice = controls[2].radio("Order", ("Highest score", "Lowest score"), index=0)

    highlights = highlight_table(
        scores, y, time_steps, tx_ids, train_mask, test_mask, scope, limit
    )

    if highlights.empty:
        st.warning("No transactions match this scope.")
    else:
        if sort_choice == "Lowest score":
            highlights = highlights.sort_values("fraud score").reset_index(drop=True)

        st.dataframe(
            highlights,
            hide_index=True,
            column_config={
                "fraud score": st.column_config.ProgressColumn(
                    "fraud score", min_value=0.0, max_value=1.0, format="%.4f"
                ),
            },
        )

        high_risk = int((highlights["risk band"] == "Critical").sum())
        labelled = highlights[highlights["dataset label"] != "Unknown"]
        st.caption(
            f"{high_risk} of these {len(highlights)} transactions fall in the "
            "Critical band (score ≥ 0.80). "
            + (
                f"{len(labelled)} of them carry a dataset label; the rest are "
                "unlabelled and are model hypotheses, not confirmed fraud."
                if len(labelled) < len(highlights)
                else "All of them carry a dataset label."
            )
        )

    st.subheader("Score distribution across the whole graph")
    st.plotly_chart(score_distribution_figure(scores, y))
    st.caption(
        "Scores are computed for every transaction, including unlabelled ones. "
        "The overlap between the green and red curves is where false positives "
        "and missed fraud come from."
    )


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
with network_tab:
    st.subheader("Transaction network")
    st.caption(
        "Neighbourhood built from the real Elliptic payment edges around a focus "
        "transaction. No edge is invented: every line is a payment flow that "
        "exists in `elliptic_txs_edgelist.csv`."
    )

    candidates = highlight_table(
        scores, y, time_steps, tx_ids, train_mask, test_mask,
        "All non-training transactions", 25,
    )

    left, right = st.columns([3, 2])
    with left:
        options = candidates["node"].tolist() if not candidates.empty else []
        labels = [
            f"{format_int(row['txId'])} · score {row['fraud score']:.3f} · "
            f"{row['dataset label'].lower()} · step {row['time step']}"
            for _, row in candidates.iterrows()
        ]
        if options:
            choice = st.selectbox(
                "Focus transaction (top-scoring non-training transactions)",
                options=options,
                format_func=lambda node: labels[options.index(node)],
            )
        else:
            choice = 0
            st.warning("No candidate transactions available.")

        custom = st.text_input(
            "…or enter a transaction id",
            placeholder="230425980",
            key="network_txid",
        )
        if custom.strip():
            custom_node, custom_error = loaders.resolve_txid(custom, txid_lookup)
            if custom_error:
                st.error(custom_error)
            else:
                choice = custom_node

        depth = st.slider("Neighbourhood depth", 1, 3, 2)
        max_nodes = st.slider("Maximum nodes displayed", 20, 150, 60, step=10)

    with right:
        colour_mode = st.radio(
            "Colour nodes by",
            ("Dataset label (ground truth)", "Model risk band (prediction)"),
            index=0,
        )
        st.markdown(
            "**Reading the graph**\n"
            "- Edges are real payment flows; direction is not drawn, the layout "
            "is undirected.\n"
            "- Dataset-label colours are the publishers' ground truth.\n"
            "- Model colours are the Random Forest's estimate, including for "
            "unlabelled transactions.\n"
            "- The layout is a deterministic spring layout of the shown "
            "subgraph - node positions carry no meaning."
        )

    edge_src, edge_dst = get_edge_arrays()
    order, edges, truncated = loaders.ego_subgraph(
        get_adjacency(), edge_src, edge_dst, int(choice), depth, max_nodes
    )
    st.plotly_chart(
        network_figure(
            order, edges, scores, y, time_steps, tx_ids, int(choice), colour_mode
        )
    )

    stats = st.columns(4)
    stats[0].metric("Nodes shown", format_int(len(order)))
    stats[1].metric("Edges shown", format_int(len(edges)))
    stats[2].metric("Graph nodes", format_int(data.num_nodes))
    stats[3].metric("Graph edges", format_int(data.num_edges))
    if truncated:
        st.warning(
            f"The neighbourhood was cut at {max_nodes} nodes. Reduce depth or "
            "raise the node limit to see more of it."
        )

    st.caption(
        "Subgraph limited for performance: breadth-first search from the focus "
        "transaction, capped by depth and node count."
    )

    with st.expander("Transactions in the current view"):
        view = pd.DataFrame(
            {
                "txId": tx_ids[order].astype("int64"),
                "node": np.asarray(order, dtype="int64"),
                "time step": time_steps[order].astype("int16"),
                "dataset label": [loaders.LABEL_NAMES[int(y[n])] for n in order],
                "fraud score": np.round(scores[order].astype(float), 4),
                "risk band": [loaders.risk_band(float(scores[n]))[0] for n in order],
                "focus": ["yes" if n == int(choice) else "" for n in order],
            }
        )
        st.dataframe(view, hide_index=True)

# ---------------------------------------------------------------------------
# Synthetic model evaluation (separate from the Elliptic model)
# ---------------------------------------------------------------------------
with synthetic_tab:
    st.subheader("Synthetic fraud model evaluation")
    st.caption(
        "A separate Random Forest trained and evaluated on TrustShield's "
        "synthetic transaction dataset. These results are not comparable to "
        "the Elliptic model results above."
    )

    try:
        demo = get_synthetic_evaluation()
    except (FileNotFoundError, KeyError, ValueError, ImportError) as exc:
        st.error(
            f"Synthetic evaluation artifacts are unavailable: {exc}\n\n"
            "Generate the synthetic dataset and model locally using the "
            "scripts in `src/training/`."
        )
    else:
        metrics = demo["metrics"]
        metric_columns = st.columns(5)
        metric_items = (
            ("Precision", metrics["precision"]),
            ("Recall", metrics["recall"]),
            ("F1-score", metrics["f1_score"]),
            ("PR-AUC", metrics["average_precision_pr_auc"]),
            ("ROC-AUC", metrics["roc_auc"]),
        )
        for column, (label, value) in zip(metric_columns, metric_items):
            column.metric(label, f"{value:.2%}")

        accuracy_col, sample_col, model_col = st.columns(3)
        accuracy_col.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        sample_col.metric("Synthetic transactions", format_int(demo["total_rows"]))
        model_col.metric("Held-out test rows", format_int(demo["test_rows"]))

        left, right = st.columns(2)
        with left:
            st.plotly_chart(
                confusion_figure(
                    {
                        "true_negatives": int(demo["confusion_matrix"][0, 0]),
                        "false_positives": int(demo["confusion_matrix"][0, 1]),
                        "false_negatives": int(demo["confusion_matrix"][1, 0]),
                        "true_positives": int(demo["confusion_matrix"][1, 1]),
                    },
                    "Synthetic test-set confusion matrix",
                ),
                width="stretch",
            )
        with right:
            st.markdown("**Dataset composition**")
            st.dataframe(
                pd.DataFrame(
                    {
                        "Class": ["Legitimate", "Fraudulent"],
                        "Transactions": [
                            demo["legit_rows"],
                            demo["fraud_rows"],
                        ],
                        "Share": [
                            demo["legit_rows"] / demo["total_rows"],
                            demo["fraud_rows"] / demo["total_rows"],
                        ],
                    }
                ).assign(Share=lambda table: table["Share"].map(lambda value: f"{value:.2%}")),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                f"Random Forest · {len(demo['bundle']['model'].estimators_)} "
                f"estimators · seed {demo['bundle']['random_seed']} · "
                f"{'saved artifact' if demo['source'] == 'disk' else 'regenerated in this session'} "
                f"· trained {demo['bundle']['trained_at_utc']}."
            )

        st.subheader("Feature importance")
        importance = demo["importance"].head(13).sort_values("importance")
        importance_figure = go.Figure(
            go.Bar(
                x=importance["importance"],
                y=importance["feature"],
                orientation="h",
                marker_color="#4c78a8",
                text=importance["importance"].map(lambda value: f"{value:.3f}"),
                textposition="outside",
            )
        )
        importance_figure.update_layout(
            template="plotly_white",
            height=480,
            margin=dict(l=10, r=55, t=25, b=10),
            xaxis_title="Feature importance",
            yaxis_title="",
        )
        st.plotly_chart(importance_figure, width="stretch")

        st.warning(
            "**Research/demo limitation:** These metrics describe performance "
            "on an artificially generated dataset with patterns designed into "
            "its class distributions. They do not establish real-world Bitcoin "
            "fraud detection accuracy or generalisation to live transactions."
        )


st.divider()
st.caption(
    "TrustShield · Elliptic Bitcoin dataset · Random Forest trained by "
    "`src/training/baseline.py` · GraphSAGE results read from stored reports, "
    "never retrained here · transductive evaluation, not a live detection system."
)
