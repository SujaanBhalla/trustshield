"""Streamlit-free analytics behind the TrustShield fraud intelligence platform.

Everything the interface displays is computed here from the one synthetic
pipeline in ``dashboard.synthetic`` (which itself calls ``src.training``), so the
UI contains no numbers of its own and this module can be tested from a plain
Python process.

Three deliberate rules:

* **No fabricated evaluation data.** Metrics, the confusion matrix, the ROC and
  PR curves and the feature importances all come from the fitted model and its
  held-out split.
* **Risk bands are display conventions**, documented in :data:`RISK_BANDS` and
  never tuned on the test split.
* **Explanations are measurements.** Feature contributions are occlusion deltas
  from the saved model - not SHAP, not causal claims.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

# scikit-learn 1.10 emits this once per tree when a forest with ``n_jobs=-1``
# predicts outside a Parallel context. It is an internal notice about thread
# configuration, not a problem with this application, and it fires hundreds of
# times per page load. The filter is scoped to that exact message.
warnings.filterwarnings(
    "ignore",
    message=r"`sklearn\.utils\.parallel\.delayed` should be used with",
    category=UserWarning,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # `src` is a package at the project root
    sys.path.insert(0, str(ROOT))

import synthetic  # noqa: E402 - needs the sys.path bootstrap above
from src.training.train_synthetic_model import (  # noqa: E402
    extract_row_level_features,
    split_features,
)

# ---------------------------------------------------------------------------
# Display conventions
# ---------------------------------------------------------------------------
# The decision threshold the trained model uses in ``evaluate_model``
# (``model.predict``), reused here so "flagged" means the same thing in the
# interface as it does in the stored evaluation report.
DECISION_THRESHOLD = 0.50

# Risk severity bands. Fixed display conventions, not operating points tuned on
# the test split. A real deployment would choose these on validation data.
RISK_BANDS = (
    ("Critical", 0.80),
    ("High", 0.55),
    ("Medium", 0.30),
)
RISK_CATEGORIES = ("Critical", "High", "Medium", "Low")

ALERT_STATUSES = ("New", "Under Investigation", "Resolved")

# Network generation parameters. Documented in ``build_network``.
NETWORK_SEED = 7
NETWORK_COHORTS = 180
NETWORK_FANOUT = 2

# Human-readable names for the model's features.
FEATURE_LABELS = {
    "transaction_amount": "Transaction amount",
    "transaction_frequency": "Transaction frequency",
    "sender_risk_score": "Sender risk score",
    "receiver_risk_score": "Receiver risk score",
    "unique_counterparty_count": "Unique counterparties",
    "average_transaction_amount": "Average transaction amount",
    "transaction_velocity": "Transaction velocity",
    "network_degree": "Network degree",
    "suspicious_pattern_score": "Heuristic pattern score",
    "tx_hour_sin": "Time of day",
    "tx_hour_cos": "Time of day",
    "is_off_peak_utc": "Time of day",
    "tx_day_of_week": "Day of week",
}

# Attribution units. Time-of-day is three features that only make sense
# together, so they are occluded as one group rather than individually.
ATTRIBUTION_GROUPS = (
    ("Transaction amount", ("transaction_amount",)),
    ("Transaction frequency", ("transaction_frequency",)),
    ("Sender risk score", ("sender_risk_score",)),
    ("Receiver risk score", ("receiver_risk_score",)),
    ("Unique counterparties", ("unique_counterparty_count",)),
    ("Average transaction amount", ("average_transaction_amount",)),
    ("Transaction velocity", ("transaction_velocity",)),
    ("Network degree", ("network_degree",)),
    ("Heuristic pattern score", ("suspicious_pattern_score",)),
    ("Time of day", ("tx_hour_sin", "tx_hour_cos", "is_off_peak_utc")),
    ("Day of week", ("tx_day_of_week",)),
)

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


# ---------------------------------------------------------------------------
# Risk classification
# ---------------------------------------------------------------------------
def risk_category(probability: float) -> str:
    """Map a fraud probability onto one of the four display categories."""
    for category, lower in RISK_BANDS:
        if probability >= lower:
            return category
    return "Low"


def risk_score(probability: float) -> float:
    """0-100 risk score shown next to the probability."""
    return round(float(probability) * 100.0, 1)


# ---------------------------------------------------------------------------
# Transaction profiles (a derived display label, not a dataset field)
# ---------------------------------------------------------------------------
PROFILE_RULES = (
    ("High-value transfer", "amount >= 4 BTC"),
    ("Fan-out distribution", ">= 20 unique counterparties"),
    ("High-frequency activity", ">= 20 transactions in the window"),
    ("Micro-payment", "amount < 0.15 BTC"),
    ("Standard transfer", "everything else"),
)


def derive_transaction_profile(frame: pd.DataFrame) -> pd.Series:
    """Label each transaction from its observable values.

    The synthetic dataset has no transaction-type column, so this is a
    *derived* description - documented thresholds over amount, counterparty
    count and frequency. It is presented as a derived profile, never as a
    dataset field.
    """
    profile = pd.Series("Standard transfer", index=frame.index, dtype=object)
    profile[frame["transaction_amount"] < 0.15] = "Micro-payment"
    profile[frame["transaction_frequency"] >= 20] = "High-frequency activity"
    profile[frame["unique_counterparty_count"] >= 20] = "Fan-out distribution"
    profile[frame["transaction_amount"] >= 4.0] = "High-value transfer"
    return profile


# ---------------------------------------------------------------------------
# Platform payload
# ---------------------------------------------------------------------------
def normalise_importance(importance) -> pd.Series:
    """Feature importances as a descending ``feature -> weight`` Series.

    ``dashboard.synthetic`` returns a two-column DataFrame while
    ``train_synthetic_model.evaluate_model`` returns a Series; the interface
    only wants one shape.
    """
    if isinstance(importance, pd.DataFrame):
        series = importance.set_index("feature")["importance"].astype(float)
    else:
        series = importance.astype(float)
    return series.sort_values(ascending=False)


def build_platform() -> dict:
    """Score every synthetic transaction and assemble the analytics payload.

    The model, the split and the metrics come from ``dashboard.synthetic``, so
    this function adds analysis but never trains anything of its own.
    """
    demo = synthetic.load_or_build()
    frame = demo["frame"].copy().reset_index(drop=True)
    bundle = demo["bundle"]
    model = bundle["model"]
    feature_columns = list(bundle["feature_columns"])
    seed = int(bundle["random_seed"])

    all_features = extract_row_level_features(frame)[feature_columns]
    probabilities = model.predict_proba(all_features)[:, 1]

    # The exact split the training run used: same seed, same stratification.
    train_x, test_x, train_y, test_y = split_features(frame, seed)
    test_probabilities = model.predict_proba(test_x[feature_columns])[:, 1]

    frame["fraud_probability"] = probabilities
    frame["risk_score"] = np.round(probabilities * 100.0, 1)
    frame["risk_category"] = pd.Categorical(
        [risk_category(p) for p in probabilities],
        categories=list(RISK_CATEGORIES),
        ordered=True,
    )
    frame["flagged"] = probabilities >= DECISION_THRESHOLD
    frame["split"] = "train"
    frame.loc[test_x.index, "split"] = "test"
    frame["dataset_label"] = frame["fraud_label"].map({0: "Legitimate", 1: "Fraudulent"})
    frame["transaction_profile"] = derive_transaction_profile(frame)

    metrics = dict(demo["metrics"])
    confusion = demo["confusion_matrix"]
    importance = normalise_importance(demo["importance"])

    # ROC / PR curves from the same held-out predictions the metrics describe.
    fpr, tpr, _ = roc_curve(test_y, test_probabilities)
    precision_curve, recall_curve, _ = precision_recall_curve(test_y, test_probabilities)

    return {
        "demo": demo,
        "frame": frame,
        "model": model,
        "bundle": bundle,
        "feature_columns": feature_columns,
        "features": all_features,
        "training_reference": train_x.median(),
        "metrics": metrics,
        "confusion_matrix": confusion,
        "importance": importance,
        "test_targets": test_y,
        "test_probabilities": test_probabilities,
        "test_index": test_x.index.to_numpy(),
        "roc": {"fpr": fpr, "tpr": tpr},
        "pr": {"precision": precision_curve, "recall": recall_curve},
        "total_rows": int(demo["total_rows"]),
        "fraud_rows": int(demo["fraud_rows"]),
        "legit_rows": int(demo["legit_rows"]),
        "test_rows": int(demo["test_rows"]),
        "train_rows": int(demo["total_rows"] - demo["test_rows"]),
        "source": demo["source"],
        "risk_counts": frame["risk_category"].value_counts().reindex(
            list(RISK_CATEGORIES), fill_value=0
        ),
        "kpis": command_kpis(frame, metrics),
        "timeline": build_timeline(frame),
        "network": build_network(frame),
        "alert_pool": build_alert_pool(frame),
    }


def command_kpis(frame: pd.DataFrame, metrics: dict) -> dict:
    """The command-centre numbers, all counted from the scored frame."""
    flagged = frame["flagged"]
    high_risk = frame["risk_category"].isin(["High", "Critical"])
    return {
        "total_transactions": int(len(frame)),
        "suspicious": int(flagged.sum()),
        "suspicious_share": float(flagged.mean()),
        "high_risk": int(high_risk.sum()),
        "critical": int((frame["risk_category"] == "Critical").sum()),
        "average_risk_score": float(frame["risk_score"].mean()),
        "detection_rate": float(metrics["recall"]),
        "precision": float(metrics["precision"]),
        "f1": float(metrics["f1_score"]),
        "pr_auc": float(metrics["average_precision_pr_auc"]),
        "roc_auc": float(metrics["roc_auc"]),
        "accuracy": float(metrics["accuracy"]),
    }


def build_timeline(frame: pd.DataFrame) -> pd.DataFrame:
    """Daily transaction volume, flagged count and value from real timestamps."""
    days = pd.to_datetime(frame["transaction_time"], utc=True).dt.floor("D")
    table = pd.DataFrame(
        {
            "date": days,
            "flagged": frame["flagged"].astype(int),
            "high_risk": frame["risk_category"].isin(["High", "Critical"]).astype(int),
            "amount": frame["transaction_amount"],
        }
    )
    grouped = (
        table.groupby("date")
        .agg(
            transactions=("amount", "size"),
            flagged=("flagged", "sum"),
            high_risk=("high_risk", "sum"),
            volume_btc=("amount", "sum"),
        )
        .reset_index()
        .sort_values("date")
    )
    return grouped.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Explainability: occlusion attribution
# ---------------------------------------------------------------------------
def feature_attribution(
    platform: dict,
    position: int,
    top_k: int = 6,
) -> pd.DataFrame:
    """How much each feature group moves this transaction's score.

    Each group is set to its training-split median in turn and the probability
    is recomputed. ``contribution`` is the drop caused by neutralising the
    group: positive means the feature pushed the transaction towards fraud.
    This is a measurement from the fitted model, not a causal claim and not
    SHAP.
    """
    model = platform["model"]
    feature_columns = platform["feature_columns"]
    reference = platform["training_reference"]
    frame = platform["frame"]

    row = extract_row_level_features(frame.iloc[[position]])[feature_columns]
    baseline = float(model.predict_proba(row)[0, 1])
    timestamp = pd.Timestamp(frame.iloc[position]["transaction_time"])

    records = []
    for label, columns in ATTRIBUTION_GROUPS:
        perturbed = row.copy()
        for column in columns:
            perturbed[column] = reference[column]
        occluded = float(model.predict_proba(perturbed)[0, 1])
        records.append(
            {
                "feature": label,
                "columns": columns,
                "value": float(row.iloc[0][columns[0]]),
                "value_text": _describe_value(label, row.iloc[0], timestamp),
                "reference": float(reference[columns[0]]),
                "contribution": baseline - occluded,
                "percentile": float(
                    (platform["features"][columns[0]] < row.iloc[0][columns[0]]).mean()
                ),
            }
        )

    table = pd.DataFrame(records)
    table["abs_contribution"] = table["contribution"].abs()
    table = table.sort_values("abs_contribution", ascending=False).head(top_k)
    return table.drop(columns=["abs_contribution", "columns"]).reset_index(drop=True)


def _describe_value(label: str, row: pd.Series, timestamp: pd.Timestamp) -> str:
    """Readable rendering of a feature group's value."""
    if label == "Time of day":
        return f"{timestamp.hour:02d}:00 UTC"
    if label == "Day of week":
        return WEEKDAYS[int(row["tx_day_of_week"]) % 7]
    if label in {"Unique counterparties", "Network degree", "Transaction frequency"}:
        return f"{int(round(float(row[ATTRIBUTION_GROUPS_BY_LABEL[label][0]]))):,}"
    return f"{float(row[ATTRIBUTION_GROUPS_BY_LABEL[label][0]]):.3f}"


ATTRIBUTION_GROUPS_BY_LABEL = {label: columns for label, columns in ATTRIBUTION_GROUPS}


def explain_transaction(platform: dict, position: int, top_k: int = 5) -> dict:
    """Probability, category and a plain-English reading of the attribution."""
    frame = platform["frame"]
    probability = float(frame.iloc[position]["fraud_probability"])
    category = risk_category(probability)
    attribution = feature_attribution(platform, position, top_k=top_k)

    raising = attribution[attribution["contribution"] > 0].head(3)
    lowering = attribution[attribution["contribution"] < 0].head(2)

    parts = [
        f"The model assigns this transaction a {probability:.1%} probability of "
        f"being fraudulent, which places it in the {category} band."
    ]
    if len(raising):
        drivers = ", ".join(
            f"{row.feature.lower()} ({row.value_text}, +{row.contribution * 100:.1f} pts)"
            for row in raising.itertuples()
        )
        parts.append(f"Compared with a typical training transaction, these pushed the score up: {drivers}.")
    else:
        parts.append(
            "No feature group raised the score above the neutral reference - the "
            "transaction sits near the model's baseline behaviour."
        )
    if len(lowering):
        brakes = ", ".join(
            f"{row.feature.lower()} ({row.value_text}, {row.contribution * 100:.1f} pts)"
            for row in lowering.itertuples()
        )
        parts.append(f"These pulled it back down: {brakes}.")
    parts.append(
        "Contributions are measured by neutralising each feature group to its "
        "training median and re-scoring, so they describe this model's behaviour "
        "rather than a real-world cause."
    )

    return {
        "position": position,
        "transaction_id": frame.iloc[position]["transaction_id"],
        "probability": probability,
        "risk_score": risk_score(probability),
        "category": category,
        "attribution": attribution,
        "narrative": " ".join(parts),
    }


# ---------------------------------------------------------------------------
# What-if simulation
# ---------------------------------------------------------------------------
SIMULATABLE_FIELDS = (
    "transaction_amount",
    "transaction_frequency",
    "sender_risk_score",
    "receiver_risk_score",
    "unique_counterparty_count",
    "average_transaction_amount",
    "transaction_velocity",
    "network_degree",
    "suspicious_pattern_score",
)


def score_row(
    platform: dict,
    position: int,
    overrides: dict | None = None,
) -> float:
    """Score one dataset row with optional raw-column overrides.

    The synthetic generator guarantees ``network_degree >=
    unique_counterparty_count``; that invariant is re-applied here so a
    simulated row can never be one the generator could not produce.
    """
    frame = platform["frame"]
    row = frame.iloc[[position]].copy()
    if overrides:
        for column, value in overrides.items():
            if column == "hour":
                row["transaction_time"] = _at_hour(row["transaction_time"].iloc[0], value)
            else:
                row[column] = value

    row["network_degree"] = max(
        float(row["network_degree"].iloc[0]),
        float(row["unique_counterparty_count"].iloc[0]),
    )
    features = extract_row_level_features(row)[platform["feature_columns"]]
    return float(platform["model"].predict_proba(features)[0, 1])


def _at_hour(timestamp: str, hour: int) -> str:
    """Move a timestamp to the start of a given UTC hour, same date."""
    parsed = pd.Timestamp(timestamp)
    return parsed.replace(hour=int(hour), minute=0, second=0, microsecond=0).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def simulate_what_if(
    platform: dict,
    position: int,
    overrides: dict,
) -> dict:
    """Compare a transaction's score before and after the user's edits.

    ``isolated_effect`` is the change attributable to one field on its own:
    the probability with every edit applied, minus the probability with only
    that field reverted. It is a model measurement under the simulated inputs,
    not evidence that the field causes fraud.
    """
    frame = platform["frame"]
    original = float(frame.iloc[position]["fraud_probability"])
    simulated = score_row(platform, position, overrides)

    drivers = []
    for field, value in overrides.items():
        if field == "hour":
            continue
        without = dict(overrides)
        without.pop(field)
        counterfactual = score_row(platform, position, without)
        drivers.append(
            {
                "field": field,
                "label": FEATURE_LABELS.get(field, field),
                "original": float(frame.iloc[position][field]),
                "simulated": float(value),
                "isolated_effect": simulated - counterfactual,
            }
        )
    if "hour" in overrides:
        without = dict(overrides)
        without.pop("hour")
        counterfactual = score_row(platform, position, without)
        drivers.append(
            {
                "field": "hour",
                "label": "Time of day",
                "original": float(pd.Timestamp(frame.iloc[position]["transaction_time"]).hour),
                "simulated": float(overrides["hour"]),
                "isolated_effect": simulated - counterfactual,
            }
        )

    driver_table = pd.DataFrame(drivers)
    if len(driver_table):
        driver_table = driver_table.sort_values(
            "isolated_effect", key=lambda s: s.abs(), ascending=False
        ).reset_index(drop=True)

    return {
        "original_probability": original,
        "simulated_probability": simulated,
        "original_category": risk_category(original),
        "simulated_category": risk_category(simulated),
        "delta_points": (simulated - original) * 100.0,
        "drivers": driver_table,
        "narrative": _what_if_narrative(original, simulated, driver_table),
    }


def _what_if_narrative(original: float, simulated: float, drivers: pd.DataFrame) -> str:
    """Plain-English summary of a simulation run."""
    delta = (simulated - original) * 100.0
    before, after = risk_category(original), risk_category(simulated)
    direction = "rose" if delta > 0.05 else "fell" if delta < -0.05 else "barely moved"
    text = (
        f"Under the simulated inputs the model's fraud probability {direction} "
        f"from {original:.1%} to {simulated:.1%} ({delta:+.1f} points), moving the "
        f"transaction from {before} to {after}."
    )
    if len(drivers):
        top = drivers.iloc[0]
        text += (
            f" The largest single contributor was {top['label'].lower()} "
            f"({top['original']:.3g} -> {top['simulated']:.3g}, "
            f"{top['isolated_effect'] * 100:+.1f} points on its own)."
        )
    text += (
        " This is the model's response to changed inputs, not proof that any "
        "one characteristic causes fraud."
    )
    return text


# ---------------------------------------------------------------------------
# Fraud network explorer
# ---------------------------------------------------------------------------
def build_network(
    frame: pd.DataFrame,
    seed: int = NETWORK_SEED,
    cohorts: int = NETWORK_COHORTS,
    fanout: int = NETWORK_FANOUT,
) -> nx.Graph:
    """Build the synthetic transaction relationship graph.

    Generation method, documented so nothing about it is mysterious:

    1. every transaction is assigned to one of ``cohorts`` groups by a seeded
       RNG (seed ``seed``), which is what gives the graph its clusters;
    2. inside a cohort, transactions are chained in timestamp order - each one
       links to the next, like a sequence of transfers;
    3. each transaction also gets ``fanout`` extra links to later members of
       the same cohort, which is what produces fan-out shapes.

    The graph is **synthetic**: the cohort assignment is invented for the
    demonstration, and no edge represents a real blockchain relationship.
    Node attributes (risk score, category, amount, timestamp) are the real
    values of that synthetic transaction.
    """
    rng = np.random.default_rng(seed)
    graph = nx.Graph()

    ids = frame["transaction_id"].tolist()
    assignment = rng.integers(0, cohorts, size=len(ids))
    timestamps = pd.to_datetime(frame["transaction_time"], utc=True)

    # Column arrays rather than per-row ``frame.iloc[i]``: the row lookup is
    # O(rows) per access and dominated the build time.
    scores = frame["risk_score"].to_numpy(dtype=float)
    categories = frame["risk_category"].astype(str).to_numpy()
    flags = frame["flagged"].to_numpy(dtype=bool)
    amounts = frame["transaction_amount"].to_numpy(dtype=float)
    time_text = frame["transaction_time"].astype(str).to_numpy()

    graph.add_nodes_from(
        (
            node,
            {
                "cohort": int(assignment[position]),
                "risk_score": float(scores[position]),
                "risk_category": str(categories[position]),
                "flagged": bool(flags[position]),
                "amount": float(amounts[position]),
                "timestamp": str(time_text[position]),
            },
        )
        for position, node in enumerate(ids)
    )

    members: dict[int, list[str]] = {}
    for position in np.argsort(timestamps.to_numpy(), kind="stable"):
        members.setdefault(int(assignment[position]), []).append(ids[position])

    for cohort_members in members.values():
        for earlier, later in zip(cohort_members, cohort_members[1:]):
            graph.add_edge(earlier, later, kind="sequence")
        for index, node in enumerate(cohort_members[:-1]):
            for _ in range(fanout):
                target = cohort_members[int(rng.integers(index + 1, len(cohort_members)))]
                graph.add_edge(node, target, kind="fan-out")

    return graph


def neighbourhood(graph: nx.Graph, focus: str, depth: int = 2, max_nodes: int = 60) -> nx.Graph:
    """Breadth-first neighbourhood of one transaction, capped by size."""
    if focus not in graph:
        raise KeyError(f"{focus} is not in the network")
    distances = nx.single_source_shortest_path_length(graph, focus, cutoff=max(depth, 0))
    ordered = sorted(
        distances,
        key=lambda node: (distances[node], -graph.nodes[node]["risk_score"], node),
    )[:max_nodes]
    return graph.subgraph(ordered).copy()


def suspicious_clusters(graph: nx.Graph, min_flagged: int = 3, limit: int = 8) -> pd.DataFrame:
    """Cohorts that concentrate the most flagged transactions.

    A cluster is one generated cohort; the ranking is computed from the model's
    own flags, so it is a view of the synthetic graph rather than a claim about
    organised crime.
    """
    rows = []
    for cohort, members in _cohort_members(graph).items():
        flagged = [node for node in members if graph.nodes[node]["flagged"]]
        if len(flagged) < min_flagged:
            continue
        scores = [graph.nodes[node]["risk_score"] for node in members]
        rows.append(
            {
                "cluster": f"CL-{cohort:03d}",
                "transactions": len(members),
                "flagged": len(flagged),
                "flagged_share": len(flagged) / len(members),
                "mean_risk_score": float(np.mean(scores)),
                "peak_risk_score": float(np.max(scores)),
            }
        )
    table = pd.DataFrame(rows)
    if not len(table):
        return table
    return table.sort_values(
        ["flagged", "mean_risk_score"], ascending=False
    ).head(limit).reset_index(drop=True)


def _cohort_members(graph: nx.Graph) -> dict[int, list[str]]:
    members: dict[int, list[str]] = {}
    for node, attributes in graph.nodes(data=True):
        members.setdefault(int(attributes["cohort"]), []).append(node)
    return members


def network_summary(graph: nx.Graph) -> dict:
    """Headline counts for the explorer."""
    flagged = [node for node, data in graph.nodes(data=True) if data["flagged"]]
    critical = [
        node
        for node, data in graph.nodes(data=True)
        if data["risk_category"] == "Critical"
    ]
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "cohorts": len(_cohort_members(graph)),
        "flagged_nodes": len(flagged),
        "critical_nodes": len(critical),
        "average_degree": float(
            np.mean([degree for _, degree in graph.degree()])
        )
        if graph.number_of_nodes()
        else 0.0,
    }


def node_focus_default(platform: dict) -> str:
    """Highest-scoring transaction, used as the explorer's starting point."""
    frame = platform["frame"]
    return str(frame.loc[frame["fraud_probability"].idxmax(), "transaction_id"])


# ---------------------------------------------------------------------------
# Alert centre
# ---------------------------------------------------------------------------
def build_alert_pool(frame: pd.DataFrame) -> pd.DataFrame:
    """Flagged transactions in replay order, each with a stable alert id.

    The feed replays synthetic transactions in timestamp order. ``alert_id`` is
    derived from the position in that replay, so it is stable across reruns.
    """
    flagged = frame[frame["flagged"]].sort_values("transaction_time").reset_index(drop=True)
    pool = pd.DataFrame(
        {
            "alert_id": [f"ALR-{index + 1:04d}" for index in range(len(flagged))],
            "transaction_id": flagged["transaction_id"].to_numpy(),
            "alert_time": pd.to_datetime(flagged["transaction_time"], utc=True),
            "amount_btc": flagged["transaction_amount"].to_numpy(),
            "probability": flagged["fraud_probability"].to_numpy(),
            "risk_score": flagged["risk_score"].to_numpy(),
            "severity": flagged["risk_category"].astype(str).to_numpy(),
            "transaction_profile": flagged["transaction_profile"].to_numpy(),
            "dataset_label": flagged["dataset_label"].to_numpy(),
        }
    )
    return pool


def visible_alerts(pool: pd.DataFrame, cursor: int) -> pd.DataFrame:
    """The slice of the replay that has "arrived" so far, newest first."""
    cursor = max(0, min(int(cursor), len(pool)))
    return pool.iloc[:cursor].iloc[::-1].reset_index(drop=True)


def filter_alerts(
    alerts: pd.DataFrame,
    severities: list[str] | None,
    statuses: list[str] | None,
    status_map: dict[str, str],
) -> pd.DataFrame:
    """Apply the severity and status filters to the visible alerts."""
    if not len(alerts):
        return alerts
    table = alerts.copy()
    table["status"] = table["alert_id"].map(
        lambda alert_id: status_map.get(alert_id, ALERT_STATUSES[0])
    )
    if severities:
        table = table[table["severity"].isin(severities)]
    if statuses:
        table = table[table["status"].isin(statuses)]
    return table.reset_index(drop=True)


def alert_counts(alerts: pd.DataFrame, status_map: dict[str, str]) -> dict:
    """Counts used by the alert summary cards."""
    if not len(alerts):
        return {
            "total": 0,
            "critical": 0,
            "high": 0,
            "new": 0,
            "under_investigation": 0,
            "resolved": 0,
        }
    statuses = alerts["alert_id"].map(
        lambda alert_id: status_map.get(alert_id, ALERT_STATUSES[0])
    )
    return {
        "total": int(len(alerts)),
        "critical": int((alerts["severity"] == "Critical").sum()),
        "high": int((alerts["severity"] == "High").sum()),
        "new": int((statuses == "New").sum()),
        "under_investigation": int((statuses == "Under Investigation").sum()),
        "resolved": int((statuses == "Resolved").sum()),
    }


# ---------------------------------------------------------------------------
# Small formatting helpers shared by the UI
# ---------------------------------------------------------------------------
def format_int(value) -> str:
    return f"{int(value):,}"


def format_btc(value: float) -> str:
    return f"{float(value):,.4f} BTC"


def format_timestamp(value) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M UTC")


# ---------------------------------------------------------------------------
# Transaction lookup
# ---------------------------------------------------------------------------
def position_for(frame: pd.DataFrame, transaction_id: str) -> int | None:
    """Row position of a transaction id, or ``None`` when it is unknown."""
    if not transaction_id:
        return None
    matches = np.flatnonzero(
        frame["transaction_id"].to_numpy() == str(transaction_id).strip().upper()
    )
    return int(matches[0]) if len(matches) else None


def search_transactions(
    frame: pd.DataFrame,
    query: str = "",
    categories: list[str] | None = None,
    flagged_only: bool = False,
    limit: int = 200,
) -> pd.DataFrame:
    """Filter the transaction table for the investigation studio.

    ``query`` matches a transaction id or a generated cluster-agnostic prefix,
    so typing ``18`` finds ``BTC_SYN_000018`` as well as any id containing it.
    """
    table = frame
    if query:
        needle = str(query).strip().upper()
        table = table[
            table["transaction_id"].str.upper().str.contains(needle, regex=False)
        ]
    if categories:
        table = table[table["risk_category"].astype(str).isin(categories)]
    if flagged_only:
        table = table[table["flagged"]]

    table = table.sort_values("fraud_probability", ascending=False).head(limit)
    return table.reset_index(drop=True)
