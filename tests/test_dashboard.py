"""Checks for the TrustShield synthetic fraud intelligence platform.

Dependency-free runner: pytest is not required.

    .venv\\Scripts\\python.exe -m tests.test_dashboard

The suite has two halves. The first exercises the Streamlit-free data layer
(``dashboard.analytics`` and ``dashboard.reports``) directly. The second drives
the real application through Streamlit's ``AppTest`` so navigation, search,
simulation, triage and the cold-start deployment path are all covered by the
code that actually runs.

Every assertion is on real computed values - nothing here hardcodes a metric
that the pipeline does not produce.
"""

from __future__ import annotations

import csv
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_DIR = ROOT / "dashboard"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DASHBOARD_DIR))

import analytics  # noqa: E402 - needs the dashboard directory on sys.path
import reports  # noqa: E402
import synthetic  # noqa: E402

RESULTS: list[tuple[str, object]] = []

_PLATFORM: dict | None = None


def check(name: str):
    def decorator(function):
        RESULTS.append((name, function))
        return function

    return decorator


def platform() -> dict:
    """Build the analytics payload once and reuse it across checks."""
    global _PLATFORM
    if _PLATFORM is None:
        _PLATFORM = analytics.build_platform()
    return _PLATFORM


def stored_results() -> dict:
    """The committed evaluation report, parsed."""
    text = (ROOT / "results" / "synthetic_model_results.txt").read_text(encoding="utf-8")
    patterns = {
        "precision": r"Precision\s+:\s+([0-9.]+)",
        "recall": r"Recall\s+:\s+([0-9.]+)",
        "f1_score": r"F1-Score\s+:\s+([0-9.]+)",
        "average_precision_pr_auc": r"Average Precision \(PR-AUC\)\s+:\s+([0-9.]+)",
        "roc_auc": r"ROC-AUC\s+:\s+([0-9.]+)",
    }
    values = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if match is None:
            raise AssertionError(f"{key} not found in results/synthetic_model_results.txt")
        values[key] = float(match.group(1))
    return values


def app_runner():
    """A fresh AppTest for the real entry point."""
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(DASHBOARD_DIR / "app.py"), default_timeout=1800)
    app.run()
    return app


def rendered_markdown(app) -> str:
    return " ".join(element.value for element in app.markdown)


def page_text(app) -> str:
    """Everything a user could read, flattened, for content assertions."""
    parts = [element.value for element in app.markdown]
    parts.extend(element.value for element in app.caption)
    parts.extend(element.value for element in app.info)
    parts.extend(element.value for element in app.warning)
    parts.extend(element.value for element in app.subheader)
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Data layer
# ---------------------------------------------------------------------------
@check("stored evaluation matches the pipeline's own metrics")
def test_stored_evaluation():
    stored = stored_results()
    live = platform()["metrics"]
    for key, value in stored.items():
        assert abs(live[key] - value) < 1e-4, (key, live[key], value)
    return f"F1 {live['f1_score']:.4f}, PR-AUC {live['average_precision_pr_auc']:.4f}"


@check("in-memory rebuild reproduces the saved artifact exactly")
def test_rebuild_matches_artifact():
    if not all(synthetic.artifacts_present().values()):
        generated = synthetic.build_in_memory()
        return f"no saved artifacts; rebuilt F1 {generated['metrics']['f1_score']:.4f}"

    generated = synthetic.build_in_memory()
    saved = synthetic.load_from_disk()
    for key, value in saved["metrics"].items():
        assert abs(generated["metrics"][key] - value) < 1e-12, (
            key,
            generated["metrics"][key],
            value,
        )
    assert (
        generated["confusion_matrix"].tolist() == saved["confusion_matrix"].tolist()
    )
    return f"rebuilt F1 {generated['metrics']['f1_score']:.4f} identical to the artifact"


@check("every transaction is scored and classified consistently")
def test_scoring():
    data = platform()
    frame = data["frame"]
    assert len(frame) == 10_000, len(frame)
    assert frame["fraud_probability"].between(0.0, 1.0).all()
    assert (frame["risk_score"] == (frame["fraud_probability"] * 100).round(1)).all()

    expected = [analytics.risk_category(value) for value in frame["fraud_probability"]]
    assert frame["risk_category"].astype(str).tolist() == expected
    assert int(data["risk_counts"].sum()) == len(frame)
    assert (frame["flagged"] == (frame["fraud_probability"] >= 0.5)).all()
    return (
        f"{data['kpis']['suspicious']:,} flagged, "
        f"mean score {data['kpis']['average_risk_score']:.1f}"
    )


@check("risk bands follow the documented thresholds")
def test_risk_bands():
    cases = {
        1.0: "Critical",
        0.80: "Critical",
        0.7999: "High",
        0.55: "High",
        0.5499: "Medium",
        0.30: "Medium",
        0.2999: "Low",
        0.0: "Low",
    }
    for probability, expected in cases.items():
        assert analytics.risk_category(probability) == expected, probability
    assert analytics.risk_score(0.804) == 80.4
    return "0.80 / 0.55 / 0.30 boundaries respected"


@check("held-out split is the training split and its probabilities align")
def test_split():
    import numpy as np

    data = platform()
    frame = data["frame"]
    test_rows = frame.index[frame["split"] == "test"]
    train_rows = frame.index[frame["split"] == "train"]

    assert len(test_rows) == 2_000, len(test_rows)
    assert len(train_rows) == 8_000, len(train_rows)
    assert not set(test_rows) & set(train_rows)
    assert int(np.asarray(data["test_targets"]).sum()) == 250
    assert np.allclose(
        frame.loc[data["test_index"], "fraud_probability"].to_numpy(),
        np.asarray(data["test_probabilities"]),
    )
    return "8,000 train / 2,000 test, 250 fraudulent held out"


@check("ROC and PR curves reproduce the stored metrics")
def test_curves():
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score

    data = platform()
    targets = np.asarray(data["test_targets"])
    probabilities = np.asarray(data["test_probabilities"])

    assert abs(roc_auc_score(targets, probabilities) - data["metrics"]["roc_auc"]) < 1e-12
    assert (
        abs(
            average_precision_score(targets, probabilities)
            - data["metrics"]["average_precision_pr_auc"]
        )
        < 1e-12
    )

    from sklearn.metrics import auc

    roc_area = auc(data["roc"]["fpr"], data["roc"]["tpr"])
    assert abs(roc_area - data["metrics"]["roc_auc"]) < 1e-6, roc_area
    assert len(data["roc"]["fpr"]) == len(data["roc"]["tpr"])
    assert len(data["pr"]["precision"]) == len(data["pr"]["recall"])
    return f"ROC-AUC {roc_area:.6f} recomputed from the curve"


@check("occlusion attribution is a real measurement from the model")
def test_attribution():
    import numpy as np

    data = platform()
    position = int(data["frame"]["fraud_probability"].idxmax())
    attribution = analytics.feature_attribution(data, position, top_k=11)

    assert len(attribution) == len(analytics.ATTRIBUTION_GROUPS)
    baseline = analytics.score_row(data, position)
    assert abs(baseline - data["frame"].iloc[position]["fraud_probability"]) < 1e-9

    top = attribution.iloc[0]
    columns = analytics.ATTRIBUTION_GROUPS_BY_LABEL[top["feature"]]
    row = analytics.extract_row_level_features(
        data["frame"].iloc[[position]]
    )[data["feature_columns"]]
    probe = row.copy()
    for column in columns:
        probe[column] = data["training_reference"][column]
    occluded = float(data["model"].predict_proba(probe)[0, 1])

    assert abs((baseline - occluded) - top["contribution"]) < 1e-9
    assert abs(attribution["contribution"]).is_monotonic_decreasing
    assert np.isfinite(attribution["contribution"]).all()
    return (
        f"{data['frame'].iloc[position]['transaction_id']}: "
        f"{top['feature']} {top['contribution'] * 100:+.1f} pts"
    )


@check("what-if scoring is deterministic and responds to inputs")
def test_what_if():
    import pandas as pd

    data = platform()
    frame = data["frame"]
    flagged = frame[frame["flagged"]]
    position = int((flagged["fraud_probability"] - analytics.DECISION_THRESHOLD).abs().idxmin())
    record = frame.iloc[position]

    baseline = analytics.score_row(data, position)
    unchanged = {
        field: float(record[field]) for field in analytics.SIMULATABLE_FIELDS
    }
    unchanged["hour"] = int(pd.Timestamp(record["transaction_time"]).hour)
    assert abs(analytics.score_row(data, position, unchanged) - baseline) < 1e-12

    escalated = dict(unchanged)
    escalated["sender_risk_score"] = 0.99
    escalated["receiver_risk_score"] = 0.99
    escalated["suspicious_pattern_score"] = 0.99
    raised = analytics.score_row(data, position, escalated)
    assert raised > baseline, (baseline, raised)

    result = analytics.simulate_what_if(data, position, escalated)
    assert abs(result["simulated_probability"] - raised) < 1e-12
    assert len(result["drivers"]) == len(escalated)
    assert result["drivers"]["isolated_effect"].notna().all()
    assert "causes fraud" in result["narrative"] or "not proof" in result["narrative"]
    return (
        f"{record['transaction_id']}: {baseline:.3f} -> {raised:.3f} "
        f"({result['original_category']} -> {result['simulated_category']})"
    )


@check("generated network is deterministic, documented and consistent")
def test_network():
    data = platform()
    first = data["network"]
    second = analytics.build_network(data["frame"])

    assert first.number_of_nodes() == 10_000
    assert first.number_of_edges() == second.number_of_edges()
    assert set(first.edges()) == set(second.edges())
    assert set(first.nodes()) == set(data["frame"]["transaction_id"])

    for source, target in list(first.edges())[:400]:
        assert first.nodes[source]["cohort"] == first.nodes[target]["cohort"]

    clusters = analytics.suspicious_clusters(first)
    assert len(clusters) > 0
    assert (clusters["flagged"] >= 3).all()
    assert (clusters["flagged"] <= clusters["transactions"]).all()
    return (
        f"{first.number_of_edges():,} edges over {first.number_of_nodes():,} nodes, "
        f"{len(clusters)} ranked clusters"
    )


@check("neighbourhood respects depth and the node cap")
def test_neighbourhood():
    import networkx as nx

    data = platform()
    graph = data["network"]
    focus = analytics.node_focus_default(data)

    subgraph = analytics.neighbourhood(graph, focus, depth=1, max_nodes=20)
    assert focus in subgraph
    assert subgraph.number_of_nodes() <= 20
    within_one = set(nx.single_source_shortest_path_length(graph, focus, cutoff=1))
    assert set(subgraph.nodes()) <= within_one

    try:
        analytics.neighbourhood(graph, "BTC_SYN_999999")
    except KeyError:
        pass
    else:
        raise AssertionError("unknown node should raise KeyError")
    return f"{focus}: {subgraph.number_of_nodes()} nodes, {subgraph.number_of_edges()} edges"


@check("alert pool, filters and status transitions behave")
def test_alerts():
    data = platform()
    pool = data["alert_pool"]

    assert len(pool) == data["kpis"]["suspicious"]
    assert pool["alert_id"].is_unique
    assert pool["alert_time"].is_monotonic_increasing
    assert pool["severity"].isin(list(analytics.RISK_CATEGORIES)).all()

    visible = analytics.visible_alerts(pool, 12)
    assert len(visible) == 12
    assert visible["alert_time"].is_monotonic_decreasing

    status_map = {
        visible.iloc[0]["alert_id"]: "Under Investigation",
        visible.iloc[1]["alert_id"]: "Resolved",
    }
    counts = analytics.alert_counts(visible, status_map)
    assert counts["under_investigation"] == 1
    assert counts["resolved"] == 1
    assert counts["new"] == 10

    only_new = analytics.filter_alerts(visible, None, ["New"], status_map)
    assert len(only_new) == 10
    assert (only_new["status"] == "New").all()

    critical_only = analytics.filter_alerts(visible, ["Critical"], None, status_map)
    assert (critical_only["severity"] == "Critical").all()
    return f"{len(pool):,} alerts available, {counts['new']} new in the first 12"


@check("case report carries every required section")
def test_case_report():
    data = platform()
    position = int(data["frame"]["fraud_probability"].idxmax())
    report = reports.build_case_report(data, position)

    rows = list(csv.reader(io.StringIO(reports.to_csv(report).decode("utf-8"))))
    assert rows[0] == ["Field", "Value"]
    flat = " ".join(" ".join(row) for row in rows[1:])

    for required in (
        report["transaction_id"],
        "Fraud probability",
        "Risk classification",
        "Contributing feature 1",
        "Investigation summary",
        "Recommended step 1",
        "Disclaimer",
        "Synthetic demonstration",
    ):
        assert required in flat, required

    markdown = reports.to_markdown(report)
    assert report["transaction_id"] in markdown
    assert reports.DISCLAIMER in markdown
    assert reports.report_filename(report, "csv").endswith(".csv")
    assert len(report["steps"]) >= 4
    return f"{report['report_id']}: {len(rows) - 1} CSV rows, {len(report['steps'])} steps"


@check("transaction search finds ids and rejects unknown ones")
def test_search():
    data = platform()
    frame = data["frame"]
    target = str(frame.iloc[123]["transaction_id"])

    assert analytics.position_for(frame, target) == 123
    assert analytics.position_for(frame, target.lower()) == 123
    assert analytics.position_for(frame, "BTC_SYN_999999") is None
    assert analytics.position_for(frame, "") is None
    assert analytics.position_for(frame, "not-an-id") is None

    exact = analytics.search_transactions(frame, target)
    assert len(exact) == 1 and str(exact.iloc[0]["transaction_id"]) == target

    partial = analytics.search_transactions(frame, "000012")
    assert len(partial) >= 1

    flagged_only = analytics.search_transactions(frame, flagged_only=True)
    assert len(flagged_only) and flagged_only["flagged"].all()

    critical = analytics.search_transactions(frame, categories=["Critical"])
    assert set(critical["risk_category"].astype(str)) == {"Critical"}
    return f"{target} resolves to row 123; {len(critical):,} critical matches"


@check("derived transaction profiles stay inside the documented set")
def test_profiles():
    allowed = {label for label, _ in analytics.PROFILE_RULES}
    observed = set(platform()["frame"]["transaction_profile"])
    assert observed <= allowed, observed - allowed
    assert len(observed) == len(allowed)
    return f"{len(observed)} profiles, all documented"


@check("no research-mode code, data or dependencies remain anywhere")
def test_no_research_mode():
    """The whole repository is synthetic-only: no dataset, model or graph stack."""
    banned = ("elliptic", "torch", "graphsage")
    scanned = (
        sorted(DASHBOARD_DIR.glob("*.py"))
        + sorted((ROOT / "src").rglob("*.py"))
        + sorted((ROOT / ".streamlit").glob("*.toml"))
        + [ROOT / "README.md", ROOT / "requirements.txt"]
    )
    for path in scanned:
        text = path.read_text(encoding="utf-8").lower()
        for token in banned:
            assert token not in text, f"{token} in {path.relative_to(ROOT)}"

    for removed in (
        "dashboard/loaders.py",
        "src/graph/graphsage.py",
        "src/graph/__init__.py",
        "src/preprocessing/prepare_data.py",
        "src/preprocessing/__init__.py",
        "src/training/baseline.py",
        "results/baseline_results.txt",
        "results/graphsage_results.txt",
        "requirements-research.txt",
    ):
        assert not (ROOT / removed).exists(), f"{removed} still present"
    return f"{len(scanned)} source, doc and config files scanned; research mode gone"


@check("deployed requirements stay light and complete")
def test_requirements():
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for banned in ("torch", "torch-geometric", "elliptic"):
        assert banned not in text, banned
    for required in (
        "streamlit",
        "plotly",
        "networkx",
        "scikit-learn",
        "joblib",
        "numpy",
        "pandas",
    ):
        assert required in text, required
    assert (ROOT / ".streamlit" / "config.toml").exists()
    return "7 pinned packages, dark theme config present"


# ---------------------------------------------------------------------------
# The running application
# ---------------------------------------------------------------------------
@check("app boots straight into the Command Center")
def test_app_boots():
    app = app_runner()
    if app.exception:
        raise AssertionError(f"app raised: {app.exception[0].value}")

    options = list(app.sidebar.radio[0].options)
    assert options == list(
        (
            "Command Center",
            "Transaction Investigation",
            "Fraud Network",
            "What-If Simulator",
            "Live Alert Center",
            "Model Intelligence",
        )
    ), options
    assert app.sidebar.radio[0].value == "Command Center"

    text = page_text(app)
    assert "Fraud Intelligence Command Center" in text
    assert "10,000" in text
    assert "95.8%" in text, "held-out F1 should be on the command centre"
    assert "Synthetic demonstration" in text
    return f"{len(options)} sections, command centre rendered by default"


@check("every navigation section renders without raising")
def test_every_section():
    app = app_runner()
    anchors = {
        "Command Center": "Fraud Intelligence Command Center",
        "Transaction Investigation": "Transaction Investigation Studio",
        "Fraud Network": "Fraud Network Explorer",
        "What-If Simulator": "What-If Fraud Simulator",
        "Live Alert Center": "Live Alert Center",
        "Model Intelligence": "Model Intelligence",
    }
    visited = []
    for page, anchor in anchors.items():
        app.sidebar.radio[0].set_value(page).run()
        if app.exception:
            raise AssertionError(f"{page} raised: {app.exception[0].value}")
        text = page_text(app)
        assert anchor in text, (page, anchor)
        assert "Synthetic demonstration" in text, page
        visited.append(page)
    return f"{len(visited)} sections rendered: {', '.join(visited)}"


@check("investigation search opens a transaction and explains it")
def test_investigation():
    app = app_runner()
    app.sidebar.radio[0].set_value("Transaction Investigation").run()

    target = str(platform()["frame"].iloc[7]["transaction_id"])
    app.text_input[0].set_value(target).run()
    if app.exception:
        raise AssertionError(f"investigation raised: {app.exception[0].value}")

    text = page_text(app)
    assert target in text, "the searched transaction id should be shown"
    assert "The model assigns this transaction" in text, "investigation summary missing"
    assert "Why was this flagged?" in text
    assert "Download CSV" not in text  # it is a button, not markdown

    downloads = app.get("download_button")
    assert len(downloads) == 2, [element.label for element in downloads]
    return f"{target} opened, summary + 2 report downloads present"


@check("what-if simulator recalculates when an input changes")
def test_what_if_page():
    app = app_runner()
    app.sidebar.radio[0].set_value("What-If Simulator").run()
    if app.exception:
        raise AssertionError(f"simulator raised: {app.exception[0].value}")

    before = rendered_markdown(app)
    assert "Simulated risk score" in before

    slider = next(
        element for element in app.slider if element.label == "Sender risk score"
    )
    slider.set_value(0.99).run()
    if app.exception:
        raise AssertionError(f"simulator raised after change: {app.exception[0].value}")

    after = rendered_markdown(app)
    assert before != after, "changing an input must change the simulation output"
    assert "Simulated risk score" in after
    return "sender risk 0.99 re-scored the transaction in the UI"


@check("alert status changes are stored in session state")
def test_alert_triage():
    app = app_runner()
    app.sidebar.radio[0].set_value("Live Alert Center").run()
    if app.exception:
        raise AssertionError(f"alert centre raised: {app.exception[0].value}")

    resolve = next(element for element in app.button if element.label == "Resolve")
    resolve.click().run()
    if app.exception:
        raise AssertionError(f"alert centre raised after resolve: {app.exception[0].value}")

    status_map = dict(app.session_state["alert_status"])
    assert status_map, "clicking Resolve should record a status"
    assert "Resolved" in status_map.values(), status_map

    investigate = next(
        element for element in app.button if element.label == "Mark under investigation"
    )
    investigate.click().run()
    statuses = list(dict(app.session_state["alert_status"]).values())
    assert "Under Investigation" in statuses, statuses
    return f"{len(statuses)} alert(s) triaged: {sorted(set(statuses))}"


@check("model intelligence shows the measured evaluation")
def test_model_page():
    app = app_runner()
    app.sidebar.radio[0].set_value("Model Intelligence").run()
    if app.exception:
        raise AssertionError(f"model page raised: {app.exception[0].value}")

    text = page_text(app)
    for label in ("Precision", "Recall", "F1-score", "PR-AUC", "ROC-AUC", "Accuracy"):
        assert label in text, label
    assert "Synthetic evaluation only" in text
    assert len(app.dataframe) >= 2
    return "six metrics, confusion matrix, curves and the synthetic warning"


@check("app works with no data/ and no models/ artifacts (deployment case)")
def test_cold_start():
    import streamlit as st

    saved = {
        name: getattr(synthetic, name) for name in ("MODEL_PATH", "DATA_PATH")
    }
    absent = Path("this_checkout_has_no_artifacts")
    for name, value in saved.items():
        setattr(synthetic, name, absent / Path(value).name)

    st.cache_resource.clear()
    st.cache_data.clear()
    try:
        assert not any(synthetic.artifacts_present().values())
        app = app_runner()
    finally:
        for name, value in saved.items():
            setattr(synthetic, name, value)
        st.cache_resource.clear()
        st.cache_data.clear()

    if app.exception:
        raise AssertionError(f"cold start raised: {app.exception[0].value}")

    text = page_text(app)
    assert "10,000" in text
    assert "95.8%" in text, "the regenerated model must reproduce the stored F1"
    return "cold start: dataset generated and model trained in memory, F1 95.8%"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def main() -> int:
    try:  # Windows consoles default to cp1252 and choke on the app's emoji title
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

    passed = 0
    failed = 0
    for name, function in RESULTS:
        try:
            detail = function()
        except Exception as exc:  # noqa: BLE001 - a failing check must not stop the run
            failed += 1
            print(f"FAIL  {name:<62} {type(exc).__name__}: {exc}")
        else:
            passed += 1
            print(f"PASS  {name:<62} {detail or ''}")

    print(f"\n{passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
