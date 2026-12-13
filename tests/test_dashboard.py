"""Basic tests for the TrustShield dashboard.

Dependency-free on purpose (no pytest in this environment): run it directly.

    .venv\\Scripts\\python.exe -m tests.test_dashboard

Each check prints PASS/FAIL and the process exits non-zero if anything fails.
The checks assert against real artifacts on disk - the saved model, the cached
scores and the stored evaluation reports - so a stale or wrong cache fails.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np

DASHBOARD_DIR = Path(__file__).resolve().parents[1] / "dashboard"
sys.path.insert(0, str(DASHBOARD_DIR))

import loaders  # noqa: E402 - needs the dashboard directory on sys.path
import synthetic  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name):
    """Decorator that runs a test function and records the outcome."""

    def wrapper(func):
        try:
            detail = func() or ""
            RESULTS.append((name, True, str(detail)))
        except Exception as exc:  # noqa: BLE001 - report, do not abort the run
            RESULTS.append((name, False, f"{type(exc).__name__}: {exc}"))
            traceback.print_exc()
        return func

    return wrapper


@check("stored results parse and match the reports on disk")
def test_stored_results():
    results = loaders.load_stored_results()
    baseline, graphsage = results["Random Forest"], results["GraphSAGE"]
    assert baseline is not None, "results/baseline_results.txt missing or unparseable"
    assert graphsage is not None, "results/graphsage_results.txt missing or unparseable"
    assert abs(baseline["f1"] - 0.8055) < 1e-9, baseline["f1"]
    assert abs(graphsage["f1"] - 0.6107) < 1e-9, graphsage["f1"]
    for name, metrics in results.items():
        total = (
            metrics["true_negatives"]
            + metrics["false_positives"]
            + metrics["false_negatives"]
            + metrics["true_positives"]
        )
        assert total == 16670, f"{name} confusion matrix sums to {total}, expected 16670"
    return f"RF F1 {baseline['f1']:.4f}, GraphSAGE F1 {graphsage['f1']:.4f}, 16,670 test nodes each"


@check("feature importance file has 165 rows and sums to 1")
def test_feature_importance():
    frame = loaders.load_feature_importance()
    assert len(frame) == loaders.NUM_FEATURES, len(frame)
    assert abs(frame["importance"].sum() - 1.0) < 1e-4, frame["importance"].sum()
    assert frame["index"].is_unique
    return f"top feature {frame.iloc[0]['feature']} ({frame.iloc[0]['importance']:.4f})"


@check("risk bands follow the documented thresholds")
def test_risk_bands():
    assert loaders.risk_band(0.95)[0] == "Critical"
    assert loaders.risk_band(0.80)[0] == "Critical"
    assert loaders.risk_band(0.79)[0] == "High"
    assert loaders.risk_band(0.50)[0] == "High"
    assert loaders.risk_band(0.30)[0] == "Medium"
    assert loaders.risk_band(0.10)[0] == "Low"
    return "0.80/0.50/0.25 boundaries respected"


@check("transaction id metadata aligns with graph node order")
def test_metadata_alignment():
    data = loaders.load_graph()
    tx_ids, time_steps, lookup = loaders.load_metadata()
    assert len(tx_ids) == data.num_nodes, (len(tx_ids), data.num_nodes)
    assert len(lookup) == data.num_nodes
    assert int(time_steps.min()) == 1 and int(time_steps.max()) == 49
    # Round-trip a handful of ids through the lookup.
    for index in (0, 1, 1000, data.num_nodes - 1):
        assert lookup[int(tx_ids[index])] == index
    return f"{len(tx_ids):,} ids, time steps 1-49, lookup round-trips"


@check("cached scores agree with the saved model")
def test_scores_match_model():
    data = loaders.load_graph()
    scores = loaders.load_scores(data)
    assert scores.shape[0] == data.num_nodes
    assert float(scores.min()) >= 0.0 and float(scores.max()) <= 1.0

    model = loaders.load_model()
    y = loaders.labels(data)
    test_nodes = np.flatnonzero(data.test_mask.cpu().numpy())[:25]
    fresh = model.predict_proba(data.x[test_nodes].cpu().numpy())[:, loaders.ILLICIT]
    delta = float(np.abs(fresh - scores[test_nodes]).max())
    assert delta < 1e-6, f"cached scores differ from the model by {delta}"

    illicit = float(scores[y == loaders.ILLICIT].mean())
    licit = float(scores[y == loaders.LICIT].mean())
    assert illicit > licit, (illicit, licit)
    return f"max |cache - model| = {delta:.2e}; mean score illicit {illicit:.3f} vs licit {licit:.3f}"


@check("neighbourhood edges are real edges from the dataset")
def test_ego_subgraph_uses_real_edges():
    data = loaders.load_graph()
    neighbours = loaders.adjacency(data)
    edge_src, edge_dst = loaders.edge_arrays(data)
    real_edges = set(zip(edge_src.tolist(), edge_dst.tolist()))

    center = 0
    order, edges, truncated = loaders.ego_subgraph(neighbours, edge_src, edge_dst, center, 2, 60)
    assert order[0] == center
    assert len(order) <= 60
    assert not truncated or len(order) <= 60
    for a, b in edges:
        assert a in order and b in order
        assert (a, b) in real_edges, f"edge {a}->{b} is not in the dataset"
    return f"{len(order)} nodes, {len(edges)} real edges around node {center}"


@check("occlusion attribution reproduces the reported deltas")
def test_occlusion_attribution():
    data = loaders.load_graph()
    model = loaders.load_model()
    train_x, _ = loaders.training_reference(data)
    medians = np.median(train_x, axis=0)
    top = loaders.load_feature_importance().head(3)["index"].tolist()

    y = loaders.labels(data)
    node = int(np.flatnonzero((data.test_mask.cpu().numpy()) & (y == loaders.ILLICIT))[0])
    transaction = data.x[node].cpu().numpy()

    attribution = loaders.occlusion_attribution(model, transaction, medians, top)
    assert len(attribution) == len(top)
    assert np.isfinite(attribution["delta"]).all()

    # Independently recompute the first row and compare.
    probe = transaction.copy()
    probe[top[0]] = medians[top[0]]
    expected_delta = float(
        model.predict_proba(transaction.reshape(1, -1))[0, loaders.ILLICIT]
        - model.predict_proba(probe.reshape(1, -1))[0, loaders.ILLICIT]
    )
    assert abs(expected_delta - attribution["delta"].iloc[0]) < 1e-9
    return f"node {node}: {attribution['feature'].iloc[0]} delta {attribution['delta'].iloc[0]:+.4f}"


@check("invalid transaction ids are rejected with a message")
def test_resolve_txid():
    _, _, lookup = loaders.load_metadata()
    valid = int(next(iter(lookup)))
    node, error = loaders.resolve_txid(f" {valid} ", lookup)
    assert error is None and node == lookup[valid], (node, error)

    for bad in ("", "   ", "abc", "12.5", "-3", "999999999999"):
        node, error = loaders.resolve_txid(bad, lookup)
        assert node is None and error, f"{bad!r} was accepted"
    return "valid id resolves, blank/text/negative/unknown ids rejected"


@check("streamlit app runs without raising")
def test_app_smoke():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(DASHBOARD_DIR / "app.py"), default_timeout=900)
    app.run()
    if app.exception:
        raise AssertionError(f"app raised: {app.exception[0].value}")
    assert app.title, "app rendered no title"
    return f"title '{app.title[0].value}', {len(app.dataframe)} dataframes rendered"


@check("risk-scoring form scores a real transaction and rejects a bad id")
def test_scoring_form():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(DASHBOARD_DIR / "app.py"), default_timeout=900)
    app.run()
    app.sidebar.radio[0].set_value("Elliptic Research").run()
    if app.exception:
        raise AssertionError(f"Elliptic mode raised: {app.exception[0].value}")

    app.text_input[0].set_value("230425980").run()
    if app.exception:
        raise AssertionError(f"scoring a valid id raised: {app.exception[0].value}")
    values = {m.label: m.value for m in app.metric}
    assert "Fraud score" in values, list(values)
    score = float(values["Fraud score"])
    assert 0.0 <= score <= 1.0, score

    app.text_input[0].set_value("not-a-txid").run()
    if app.exception:
        raise AssertionError(f"scoring an invalid id raised: {app.exception[0].value}")
    assert app.error, "invalid transaction id produced no error message"
    return f"valid id -> score {score:.4f}, band {values.get('Risk band')}; invalid id -> error shown"


@check("dashboard degrades gracefully when the model file is missing")
def test_missing_model():
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    original = loaders.MODEL_PATH
    loaders.MODEL_PATH = Path("models/this_model_does_not_exist.joblib")
    try:
        st.cache_resource.clear()
        app = AppTest.from_file(str(DASHBOARD_DIR / "app.py"), default_timeout=900)
        app.run()
        app.sidebar.radio[0].set_value("Elliptic Research").run()
    finally:
        loaders.MODEL_PATH = original
        st.cache_resource.clear()

    if app.exception:
        raise AssertionError(f"app raised instead of reporting: {app.exception[0].value}")
    errors = [error.value for error in app.error]
    assert any("not available" in message for message in errors), errors
    listed = " ".join(block.value for block in app.markdown)
    assert "random_forest.joblib" in listed, listed
    return "missing model reported in-app, no crash"


# The paths that make up a licensed research checkout. Hidden by pointing every
# one of them at a directory that does not exist.
ELLIPTIC_PATHS = (
    "ELLIPTIC_ROOT",
    "FEATURES_CSV",
    "CLASSES_CSV",
    "EDGELIST_CSV",
    "MODEL_PATH",
    "META_PATH",
    "SCORES_PATH",
)
SYNTHETIC_PATHS = ("MODEL_PATH", "DATA_PATH")


def hide_artifacts():
    """Pretend this checkout has no Elliptic and no saved synthetic artifacts."""
    import streamlit as st

    absent = Path("this_deployment_has_no_artifacts")
    saved = {}
    for module in (loaders, synthetic):
        names = ELLIPTIC_PATHS if module is loaders else SYNTHETIC_PATHS
        for name in names:
            saved[(module.__name__, name)] = getattr(module, name)
            setattr(module, name, absent / Path(getattr(module, name)).name)
    st.cache_resource.clear()
    st.cache_data.clear()
    return saved


def restore_artifacts(saved) -> None:
    import streamlit as st

    modules = {loaders.__name__: loaders, synthetic.__name__: synthetic}
    for (module_name, name), value in saved.items():
        setattr(modules[module_name], name, value)
    st.cache_resource.clear()
    st.cache_data.clear()


@check("synthetic demo regenerates the committed synthetic evaluation")
def test_synthetic_pipeline():
    generated = synthetic.build_in_memory()
    assert generated["source"] == "generated", generated["source"]
    assert generated["total_rows"] == 10_000, generated["total_rows"]
    assert generated["fraud_rows"] == 1_250, generated["fraud_rows"]
    assert generated["test_rows"] == 2_000, generated["test_rows"]

    # The values recorded by the training run in results/synthetic_model_results.txt.
    expected = {
        "precision": 0.9673,
        "recall": 0.9480,
        "f1_score": 0.9576,
        "average_precision_pr_auc": 0.9917,
        "roc_auc": 0.9987,
        "accuracy": 0.9895,
    }
    metrics = generated["metrics"]
    for key, value in expected.items():
        assert abs(metrics[key] - value) < 1e-4, (key, metrics[key])
    assert generated["confusion_matrix"].tolist() == [[1742, 8], [13, 237]]

    if not all(synthetic.artifacts_present().values()):
        return f"regenerated F1 {metrics['f1_score']:.4f} (no saved artifacts here)"

    saved = synthetic.load_from_disk()
    for key, value in metrics.items():
        assert abs(saved["metrics"][key] - value) < 1e-12, (
            key,
            saved["metrics"][key],
            value,
        )
    assert saved["confusion_matrix"].tolist() == generated["confusion_matrix"].tolist()
    return (
        f"regenerated F1 {metrics['f1_score']:.4f} is identical to the saved artifact "
        "and results/synthetic_model_results.txt"
    )


@check("synthetic demo renders with every Elliptic artifact absent")
def test_synthetic_without_elliptic():
    from streamlit.testing.v1 import AppTest

    saved = hide_artifacts()
    try:
        app = AppTest.from_file(str(DASHBOARD_DIR / "app.py"), default_timeout=900)
        app.run()
    finally:
        restore_artifacts(saved)

    if app.exception:
        raise AssertionError(
            f"app raised without any Elliptic artifact: {app.exception[0].value}"
        )
    values = {metric.label: metric.value for metric in app.metric}
    for label in ("Precision", "Recall", "F1-score", "PR-AUC", "ROC-AUC", "Accuracy"):
        assert label in values, list(values)
    captions = " ".join(caption.value for caption in app.caption)
    assert "regenerated in this session" in captions, captions
    return f"cold start, no Elliptic files: F1 {values['F1-score']}, PR-AUC {values['PR-AUC']}"


@check("elliptic mode explains missing research artifacts instead of crashing")
def test_elliptic_graceful():
    from streamlit.testing.v1 import AppTest

    saved = hide_artifacts()
    try:
        app = AppTest.from_file(str(DASHBOARD_DIR / "app.py"), default_timeout=900)
        app.run()
        app.sidebar.radio[0].set_value("Elliptic Research").run()
    finally:
        restore_artifacts(saved)

    if app.exception:
        raise AssertionError(f"app raised instead of explaining: {app.exception[0].value}")
    errors = [error.value for error in app.error]
    assert any("Elliptic Research mode is not available" in m for m in errors), errors
    listed = " ".join(block.value for block in app.markdown)
    for name in (
        "elliptic_txs_features.csv",
        "elliptic_txs_classes.csv",
        "elliptic_txs_edgelist.csv",
        "random_forest.joblib",
    ):
        assert name in listed, listed
    return "unavailable message lists all 4 missing artifacts, no crash"


def main() -> int:
    try:  # Windows consoles default to cp1252 and choke on the app's emoji title
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    width = max(len(name) for name, _, _ in RESULTS)
    failures = 0
    print("\nTrustShield dashboard tests")
    print("=" * (width + 12))
    for name, passed, detail in RESULTS:
        safe = detail.encode("ascii", "replace").decode("ascii")
        print(f"{'PASS' if passed else 'FAIL'}  {name:<{width}}  {safe}")
        failures += 0 if passed else 1
    print("=" * (width + 12))
    print(f"{len(RESULTS) - failures} passed, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
