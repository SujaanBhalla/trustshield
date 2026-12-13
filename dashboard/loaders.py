"""Cached data access for the TrustShield dashboard.

Everything the Streamlit app needs, with no Streamlit import, so it can be
exercised and tested from a plain Python process:

    .venv\\Scripts\\python.exe -m dashboard.loaders

That command builds (or reuses) the two small on-disk caches and prints what
it found:

* ``data/processed/dashboard/tx_metadata.npz`` - transaction id and time step
  per node, extracted once from the 690 MB feature CSV by reading only its
  first two columns.
* ``data/processed/dashboard/rf_scores.npy`` - Random Forest fraud score for
  every node, computed once instead of on every dashboard rerun.

Node index alignment: ``EllipticBitcoinDataset`` builds ``x`` from the feature
CSV in file order and ``y`` from the classes CSV in file order. Both files list
the same 203,769 transaction ids in the same order (verified), so node ``i`` in
the graph is row ``i`` of either CSV. ``tx_ids[i]`` is therefore the real
Bitcoin transaction id of node ``i``.
"""

from __future__ import annotations

import re
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ELLIPTIC_ROOT = ROOT / "data" / "raw" / "elliptic"
RAW_DIR = ELLIPTIC_ROOT / "raw"
FEATURES_CSV = RAW_DIR / "elliptic_txs_features.csv"
CLASSES_CSV = RAW_DIR / "elliptic_txs_classes.csv"
EDGELIST_CSV = RAW_DIR / "elliptic_txs_edgelist.csv"

CACHE_DIR = ROOT / "data" / "processed" / "dashboard"
META_PATH = CACHE_DIR / "tx_metadata.npz"
SCORES_PATH = CACHE_DIR / "rf_scores.npy"

MODEL_PATH = ROOT / "models" / "random_forest.joblib"
IMPORTANCE_PATH = ROOT / "models" / "rf_feature_importance.csv"
BASELINE_RESULTS_PATH = ROOT / "results" / "baseline_results.txt"
GRAPHSAGE_RESULTS_PATH = ROOT / "results" / "graphsage_results.txt"

# Elliptic label encoding used by torch_geometric.datasets.EllipticBitcoinDataset
LICIT = 0
ILLICIT = 1
UNKNOWN = 2
LABEL_NAMES = {LICIT: "Licit", ILLICIT: "Illicit", UNKNOWN: "Unknown"}

# PyG drops the txId and time_step columns, so x[:, i] is feature f{i+1}.
# f1..f93 are local transaction features, f94..f165 are aggregated
# neighbourhood features (Elliptic paper, "Anti-Money Laundering in Bitcoin").
NUM_FEATURES = 165
NUM_LOCAL_FEATURES = 93

# Score bands are display conventions for the dashboard. They are NOT tuned on
# the test set; 0.5 matches the classifier's own default decision boundary.
RISK_BANDS = (
    (0.80, "Critical", "#b3121b"),
    (0.50, "High", "#e8590c"),
    (0.25, "Medium", "#e0a800"),
    (0.00, "Low", "#2b8a3e"),
)

# Recognised keys in results/*.txt
_METRIC_PATTERNS = {
    "precision": r"^Fraud Precision:\s*([0-9.]+)",
    "recall": r"^Fraud Recall:\s*([0-9.]+)",
    "f1": r"^Fraud F1 Score:\s*([0-9.]+)",
    "average_precision": r"^Average Precision:\s*([0-9.]+)",
    "accuracy": r"^Accuracy:\s*([0-9.]+)",
    "true_negatives": r"^True Negatives:\s*([0-9]+)",
    "false_positives": r"^False Positives:\s*([0-9]+)",
    "false_negatives": r"^False Negatives:\s*([0-9]+)",
    "true_positives": r"^True Positives:\s*([0-9]+)",
}
_COUNT_KEYS = {"true_negatives", "false_positives", "false_negatives", "true_positives"}


# --------------------------------------------------------------------------
# Preflight: what Elliptic Research mode needs before anything is loaded
# --------------------------------------------------------------------------
def elliptic_missing_files() -> list[str]:
    """The licensed Elliptic files this checkout does not contain."""
    required = (
        (FEATURES_CSV, "data/raw/elliptic/raw/elliptic_txs_features.csv"),
        (CLASSES_CSV, "data/raw/elliptic/raw/elliptic_txs_classes.csv"),
        (EDGELIST_CSV, "data/raw/elliptic/raw/elliptic_txs_edgelist.csv"),
    )
    return [name for path, name in required if not path.exists()]


def elliptic_missing_artifacts() -> list[str]:
    """Everything Elliptic Research mode needs before it can render.

    Checked before the graph is loaded, so a deployment without the licensed
    dataset explains itself instead of crashing. ``MODEL_PATH`` is read from the
    module global so tests and local setups can point it elsewhere.
    """
    missing = elliptic_missing_files()
    if not MODEL_PATH.exists():
        missing.append("models/random_forest.joblib")
    # find_spec only checks that the package exists: torch is never imported
    # just to render a status message.
    if find_spec("torch") is None or find_spec("torch_geometric") is None:
        missing.append(
            "torch + torch-geometric (pip install -r requirements-elliptic.txt)"
        )
    return missing


# --------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------
def load_graph():
    """Load the Elliptic graph (203,769 nodes, 234,355 edges) from disk."""
    missing = elliptic_missing_files()
    if missing:
        raise FileNotFoundError("Elliptic raw files are missing: " + ", ".join(missing))

    from torch_geometric.datasets import EllipticBitcoinDataset

    return EllipticBitcoinDataset(root=str(ELLIPTIC_ROOT))[0]


def labels(data) -> np.ndarray:
    return data.y.cpu().numpy()


def adjacency(data):
    """Undirected neighbour lists keyed by node index, from the real edgelist."""
    src = data.edge_index[0].cpu().numpy()
    dst = data.edge_index[1].cpu().numpy()
    neighbours: dict[int, list[int]] = {}
    for a, b in zip(src, dst):
        neighbours.setdefault(int(a), []).append(int(b))
        neighbours.setdefault(int(b), []).append(int(a))
    return neighbours


def edge_arrays(data):
    """The real payment edges as two numpy arrays (source, destination)."""
    return data.edge_index[0].cpu().numpy(), data.edge_index[1].cpu().numpy()


def ego_subgraph(neighbours, edge_src, edge_dst, center, depth, max_nodes):
    """Breadth-first neighbourhood of ``center`` using only real edges.

    Returns ``(nodes, edges, truncated)``. ``edges`` contains only edges that
    exist in the dataset and whose two endpoints are both in ``nodes``; nothing
    is invented and no node is connected that is not connected in the graph.
    """
    order = [int(center)]
    seen = {int(center)}
    frontier = [int(center)]
    truncated = False

    for _ in range(depth):
        next_frontier = []
        for node in frontier:
            for neighbour in neighbours.get(node, ()):
                if neighbour in seen:
                    continue
                if len(order) >= max_nodes:
                    truncated = True
                    break
                seen.add(neighbour)
                order.append(int(neighbour))
                next_frontier.append(int(neighbour))
            if truncated:
                break
        frontier = next_frontier
        if truncated or not frontier:
            break

    nodes = np.asarray(order, dtype=np.int64)
    keep = np.isin(edge_src, nodes) & np.isin(edge_dst, nodes)
    edges = list(zip(edge_src[keep].tolist(), edge_dst[keep].tolist()))
    return order, edges, truncated


def resolve_txid(raw, lookup):
    """Turn user input into a node index, or explain why it cannot be used."""
    cleaned = str(raw).strip().replace(",", "").replace(" ", "")
    if not cleaned:
        return None, "Enter a transaction id, for example 230425980."
    if not cleaned.isdigit():
        return None, f"`{str(raw).strip()}` is not a numeric transaction id."
    txid = int(cleaned)
    if txid not in lookup:
        return None, f"Transaction `{txid:,}` is not part of the Elliptic dataset."
    return lookup[txid], None


# --------------------------------------------------------------------------
# Metadata cache: transaction ids + time steps, without touching 690 MB twice
# --------------------------------------------------------------------------
def build_metadata(path: Path = META_PATH) -> Path:
    """Scan the feature CSV once, keeping only the txId and time_step columns."""
    if not FEATURES_CSV.exists():
        raise FileNotFoundError(f"Elliptic feature CSV not found: {FEATURES_CSV}")

    tx_ids: list[int] = []
    time_steps: list[int] = []
    with open(FEATURES_CSV, "r", encoding="utf-8") as handle:
        for line in handle:
            head, _, tail = line.partition(",")
            if not head:
                continue
            tx_ids.append(int(head))
            time_steps.append(int(tail.partition(",")[0]))

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        tx_ids=np.asarray(tx_ids, dtype=np.int64),
        time_steps=np.asarray(time_steps, dtype=np.int16),
    )
    return path


def load_metadata(path: Path = META_PATH):
    """Return (tx_ids, time_steps, txid -> node index). Builds the cache if absent."""
    if not path.exists():
        build_metadata(path)
    with np.load(path) as cache:
        tx_ids = cache["tx_ids"]
        time_steps = cache["time_steps"]
    lookup = {int(tx): index for index, tx in enumerate(tx_ids)}
    return tx_ids, time_steps, lookup


# --------------------------------------------------------------------------
# Random Forest model, importances and stored results
# --------------------------------------------------------------------------
def load_model(path: Path = MODEL_PATH):
    """Load the joblib-persisted RandomForestClassifier."""
    import joblib

    if not path.exists():
        raise FileNotFoundError(
            f"Random Forest model not found: {path}\n"
            "Train and save it first:  python -m src.training.baseline"
        )
    return joblib.load(path)


def load_feature_importance(path: Path = IMPORTANCE_PATH) -> pd.DataFrame:
    """Global Random Forest feature importances as a DataFrame."""
    if not path.exists():
        raise FileNotFoundError(
            f"Feature importances not found: {path}\n"
            "Regenerate them first:  python -m src.training.baseline"
        )
    frame = pd.read_csv(path)
    frame["index"] = frame["feature"].str.removeprefix("f").astype(int) - 1
    frame["kind"] = np.where(
        frame["index"] < NUM_LOCAL_FEATURES, "local", "aggregated"
    )
    return frame.sort_values("importance", ascending=False).reset_index(drop=True)


def parse_results_file(path: Path) -> dict | None:
    """Parse a results/*.txt report into a metric dict (None if unreadable)."""
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    metrics: dict[str, float | int] = {}
    for key, pattern in _METRIC_PATTERNS.items():
        match = re.search(pattern, text, flags=re.MULTILINE)
        if match:
            value = match.group(1)
            metrics[key] = int(value) if key in _COUNT_KEYS else float(value)
    if not metrics:
        return None
    header = text.splitlines()[0].strip()
    metrics["report"] = header
    return metrics


def load_stored_results() -> dict[str, dict]:
    """Both stored evaluation reports, keyed by display name."""
    return {
        "Random Forest": parse_results_file(BASELINE_RESULTS_PATH),
        "GraphSAGE": parse_results_file(GRAPHSAGE_RESULTS_PATH),
    }


# --------------------------------------------------------------------------
# Scores for every node (cached; 20 s to compute, instant to reload)
# --------------------------------------------------------------------------
def build_scores(data=None, path: Path = SCORES_PATH, batch_size: int = 50_000) -> Path:
    """Score every transaction once and cache the fraud probabilities."""
    model = load_model()
    if data is None:
        data = load_graph()

    x = data.x.cpu().numpy()
    scores = np.empty(x.shape[0], dtype=np.float32)
    for start in range(0, x.shape[0], batch_size):
        stop = min(start + batch_size, x.shape[0])
        scores[start:stop] = model.predict_proba(x[start:stop])[:, ILLICIT]

    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, scores)
    return path


def load_scores(data=None, path: Path = SCORES_PATH) -> np.ndarray:
    """Per-node fraud scores, computed and cached on first use."""
    if not path.exists():
        build_scores(data, path)
    return np.load(path)


def risk_band(score: float) -> tuple[str, str]:
    """Map a probability to a display band (label, colour)."""
    for threshold, label, colour in RISK_BANDS:
        if score >= threshold:
            return label, colour
    return RISK_BANDS[-1][1], RISK_BANDS[-1][2]


# --------------------------------------------------------------------------
# Explainability helpers (feature importance + occlusion, no SHAP)
# --------------------------------------------------------------------------
def training_reference(data) -> tuple[np.ndarray, np.ndarray]:
    """Training-period features and labels (known labels only)."""
    y = labels(data)
    train_mask = data.train_mask.cpu().numpy() & (y != UNKNOWN)
    return data.x.cpu().numpy()[train_mask], y[train_mask]


def occlusion_attribution(model, transaction, baseline_values, feature_indices):
    """Measure how much each feature pushed this transaction's score up.

    Each listed feature is set to its training median in turn and the fraud
    probability is recomputed. ``delta`` is the drop in probability when the
    feature is neutralised, so a larger delta means the feature contributed
    more to the alert. This is an occlusion attribution computed from the saved
    model, not SHAP, and it describes model behaviour rather than real-world
    cause.
    """
    transaction = np.asarray(transaction, dtype=np.float32).reshape(1, -1)
    rows = []
    for index in feature_indices:
        probe = transaction.copy()
        probe[0, index] = baseline_values[index]
        rows.append(probe[0])
    if not rows:
        return pd.DataFrame(columns=["feature", "delta", "neutralised_score"])

    original = float(model.predict_proba(transaction)[0, ILLICIT])
    probed = model.predict_proba(np.vstack(rows))[:, ILLICIT]
    return pd.DataFrame(
        {
            "feature": [feature_name(i) for i in feature_indices],
            "delta": [original - float(p) for p in probed],
            "neutralised_score": probed.astype(float),
        }
    )


def feature_name(index: int) -> str:
    """Dataset feature label; the Elliptic features are anonymised (f1..f165)."""
    return f"f{index + 1}"


def feature_kind(index: int) -> str:
    return "local" if index < NUM_LOCAL_FEATURES else "aggregated"


def feature_percentile(column: np.ndarray, value: float) -> float:
    """Share of training transactions with a lower value for this feature."""
    return float((column < value).mean())


# --------------------------------------------------------------------------
# CLI: build caches and report what is available
# --------------------------------------------------------------------------
def main() -> None:
    import time

    started = time.time()

    data = load_graph()
    y = labels(data)
    print(f"Graph: {data.num_nodes:,} nodes, {data.num_edges:,} edges, "
          f"{data.num_node_features} features")
    for label, name in LABEL_NAMES.items():
        print(f"  {name:<8}: {int((y == label).sum()):>7,}")
    print(f"  train mask: {int(data.train_mask.sum()):,} | "
          f"test mask: {int(data.test_mask.sum()):,}")

    tick = time.time()
    had_metadata = META_PATH.exists()
    tx_ids, time_steps, lookup = load_metadata()
    print(f"\nMetadata cache: {META_PATH} "
          f"({'reused' if had_metadata else 'built'}, {time.time() - tick:.1f}s)")
    print(f"  transactions: {len(tx_ids):,} | time steps: "
          f"{int(time_steps.min())}-{int(time_steps.max())}")
    print(f"  sample id: {int(tx_ids[0])} -> node {lookup[int(tx_ids[0])]}")

    tick = time.time()
    had_scores = SCORES_PATH.exists()
    scores = load_scores(data)
    print(f"\nScore cache: {SCORES_PATH} "
          f"({'reused' if had_scores else 'built'}, {time.time() - tick:.1f}s)")
    for label, name in LABEL_NAMES.items():
        mask = y == label
        print(f"  {name:<8} mean score: {float(scores[mask].mean()):.3f}")

    model = load_model()
    print(f"\nRandom Forest: {len(model.estimators_)} trees, "
          f"{model.n_features_in_} features")
    importances = load_feature_importance()
    print(f"Top features: {', '.join(importances['feature'].head(5))}")

    results = load_stored_results()
    for name, metrics in results.items():
        if metrics is None:
            print(f"\n{name}: results file missing")
        else:
            print(f"\n{name}: F1 {metrics['f1']:.4f} | precision {metrics['precision']:.4f}"
                  f" | recall {metrics['recall']:.4f} | AP {metrics['average_precision']:.4f}")

    print(f"\nDone in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
