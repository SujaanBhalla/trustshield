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
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    original = loaders.MODEL_PATH
    loaders.MODEL_PATH = Path("models/this_model_does_not_exist.joblib")
    try:
        app = AppTest.from_file(str(DASHBOARD_DIR / "app.py"), default_timeout=900)
        app.run()
    finally:
        loaders.MODEL_PATH = original

    if app.exception:
        raise AssertionError(f"app raised instead of reporting: {app.exception[0].value}")
    messages = [e.value for e in app.error]
    assert any("random_forest.joblib" in m for m in messages), messages
    return "missing model reported in-app, no crash"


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
