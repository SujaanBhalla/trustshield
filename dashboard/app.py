"""TrustShield - Synthetic Fraud Intelligence Platform (ByteBloom).

A standalone demonstration platform built on one synthetic transaction dataset
and one Random Forest trained on it. There is no licensed data, no research
mode and no live feed: every number on screen comes from
``dashboard.analytics``, which scores the synthetic dataset with the model from
``src.training``.

Run from the repository root:

    streamlit run dashboard/app.py

Navigation: Command Center, Transaction Investigation, Fraud Network,
What-If Simulator, Live Alert Center, Model Intelligence.
"""

from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    # ``streamlit run dashboard/app.py`` starts at the repository root, so the
    # dashboard package has to be put on the path explicitly.
    sys.path.insert(0, str(DASHBOARD_DIR))

import analytics  # noqa: E402
import reports  # noqa: E402
import theme  # noqa: E402

PAGES = (
    "Command Center",
    "Transaction Investigation",
    "Fraud Network",
    "What-If Simulator",
    "Live Alert Center",
    "Model Intelligence",
)

INITIAL_ALERTS = 12
ALERT_BATCH = 10

st.set_page_config(
    page_title="TrustShield | ByteBloom",
    page_icon="🛡",
    layout="wide",
    initial_sidebar_state="expanded",
)
theme.inject_css()


# ---------------------------------------------------------------------------
# Cached platform
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Scoring the synthetic transaction dataset...")
def get_platform() -> dict:
    """Score every transaction once per server process.

    ``analytics.build_platform`` regenerates the synthetic dataset and retrains
    the Random Forest only when the gitignored artifacts are absent, which is
    the deployment case. Caching keeps that to a single run instead of once per
    widget interaction.
    """
    return analytics.build_platform()


try:
    PLATFORM = get_platform()
except (ImportError, OSError, ValueError, KeyError, RuntimeError) as exc:
    st.markdown(
        '<div class="ts-hero-title">TrustShield</div>'
        '<div class="ts-hero-sub">The synthetic fraud model could not be '
        "prepared.</div>",
        unsafe_allow_html=True,
    )
    st.error(f"Startup failed: `{exc}`")
    st.info(
        "TrustShield needs `src/training/generate_synthetic_data.py` and "
        "`src/training/train_synthetic_model.py` to be importable. It does not "
        "need any dataset or model file to be present: the demo regenerates "
        "both deterministically from the committed seed."
    )
    st.stop()

FRAME = PLATFORM["frame"]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def risk_badge(category: str) -> str:
    return theme.badge(category)


def transaction_row(position: int) -> pd.Series:
    return FRAME.iloc[position]


def position_of(transaction_id: str) -> int | None:
    return analytics.position_for(FRAME, transaction_id)


def formatted_transaction_table(table: pd.DataFrame) -> pd.DataFrame:
    """Presentation copy of the transaction table."""
    return pd.DataFrame(
        {
            "Transaction ID": table["transaction_id"],
            "Timestamp": pd.to_datetime(table["transaction_time"], utc=True).dt.strftime(
                "%Y-%m-%d %H:%M"
            ),
            "Amount (BTC)": table["transaction_amount"].round(4),
            "Profile": table["transaction_profile"],
            "Risk score": table["risk_score"].round(1),
            "Classification": table["risk_category"].astype(str),
            "Probability": table["fraud_probability"].round(4),
            "Synthetic label": table["dataset_label"],
            "Split": table["split"],
        }
    )


def synthetic_footnote() -> None:
    st.caption(
        "Synthetic demonstration · ByteBloom TrustShield · all transactions and "
        "relationships are generated, and the model is trained on that generated "
        "data. Nothing here describes real Bitcoin activity."
    )


def comparison_bar(original: float, simulated: float) -> go.Figure:
    """Before/after score bars for the what-if simulator."""
    figure = go.Figure()
    for label, value, colour in (
        ("Original", original, theme.BLUE),
        ("Simulated", simulated, theme.TEAL),
    ):
        figure.add_trace(
            go.Bar(
                x=[label],
                y=[value * 100.0],
                marker_color=colour,
                width=0.45,
                text=[f"{value:.1%}"],
                textposition="outside",
                textfont=dict(color=theme.TEXT),
                name=label,
                hovertemplate=f"{label}: %{{y:.1f}} / 100<extra></extra>",
            )
        )
    figure.update_layout(showlegend=False, bargap=0.55)
    figure.update_yaxes(range=[0, 110], title="Risk score (0-100)")
    return theme.styled(figure, height=300)


def attribution_figure(attribution: pd.DataFrame) -> go.Figure:
    """Signed contribution bars: positive pushes towards fraud."""
    table = attribution.iloc[::-1]
    colours = [
        theme.RISK_COLOURS["Critical"] if value > 0 else theme.RISK_COLOURS["Low"]
        for value in table["contribution"]
    ]
    figure = go.Figure(
        go.Bar(
            x=table["contribution"] * 100.0,
            y=table["feature"],
            orientation="h",
            marker_color=colours,
            text=[f"{value * 100:+.1f} pts" for value in table["contribution"]],
            textposition="outside",
            textfont=dict(color=theme.TEXT),
            customdata=table["value_text"],
            hovertemplate="%{y}<br>value %{customdata}<br>contribution %{x:+.1f} pts<extra></extra>",
        )
    )
    figure.update_layout(showlegend=False)
    figure.update_xaxes(title="Contribution to fraud probability (points)")
    figure.update_yaxes(title="")
    return theme.styled(figure, height=90 + 42 * max(len(table), 1), margin=dict(l=10, r=60, t=20, b=10))


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div style="padding: 0.4rem 0 0.9rem 0;">'
        '<div style="font-size: 0.72rem; letter-spacing: 0.22em; '
        'text-transform: uppercase; color: #5f7595;">ByteBloom</div>'
        '<div style="font-size: 1.45rem; font-weight: 700; letter-spacing: -0.02em; '
        'color: #e8eefc; line-height: 1.15;">TrustShield</div>'
        '<div style="font-size: 0.76rem; color: #8fa3c0;">Synthetic fraud '
        "intelligence</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigate",
        PAGES,
        label_visibility="collapsed",
        key="navigation",
    )

    st.markdown("---")
    st.markdown(
        '<div style="font-size: 0.72rem; color: #8fa3c0; line-height: 1.5;">'
        "<strong style='color: #2dd4bf;'>Synthetic data</strong><br>"
        f"{PLATFORM['total_rows']:,} generated transactions<br>"
        f"{PLATFORM['fraud_rows']:,} fraudulent by construction<br>"
        f"Random Forest · seed {PLATFORM['bundle']['random_seed']}<br>"
        "Demonstration only</div>",
        unsafe_allow_html=True,
    )

    with st.expander("About the data"):
        st.caption(
            "The dataset is generated by `src/training/generate_synthetic_data.py` "
            "with seed 42: ten behavioural archetypes with deliberate overlap, so "
            "the classes are not trivially separable. The Random Forest is trained "
            "by `src/training/train_synthetic_model.py` on an 80/20 stratified "
            "split. Metrics shown here are measured on the held-out 20%."
        )


# ---------------------------------------------------------------------------
# Command Center
# ---------------------------------------------------------------------------
def render_command_center() -> None:
    kpis = PLATFORM["kpis"]
    frame = FRAME

    theme.page_header(
        "Fraud Intelligence Command Center",
        "Portfolio-level view of the synthetic transaction stream: what the model "
        "flagged, how severe it is, and how the model itself performs.",
    )

    columns = st.columns(4)
    theme.kpi(
        columns[0],
        "Transactions analysed",
        f"{kpis['total_transactions']:,}",
        "Synthetic · 90-day window",
        theme.BLUE,
    )
    theme.kpi(
        columns[1],
        "Suspicious detected",
        f"{kpis['suspicious']:,}",
        f"{kpis['suspicious_share']:.1%} scored at or above "
        f"{analytics.DECISION_THRESHOLD:.2f}",
        theme.RISK_COLOURS["High"],
    )
    theme.kpi(
        columns[2],
        "High-risk transactions",
        f"{kpis['high_risk']:,}",
        f"{kpis['critical']:,} of them critical",
        theme.RISK_COLOURS["Critical"],
    )
    theme.kpi(
        columns[3],
        "Average risk score",
        f"{kpis['average_risk_score']:.1f}",
        "Mean of all 0-100 scores",
        theme.TEAL,
    )

    columns = st.columns(4)
    theme.kpi(
        columns[0],
        "Fraud detection rate",
        f"{kpis['detection_rate']:.1%}",
        "Recall on held-out rows",
        theme.BLUE,
    )
    theme.kpi(
        columns[1],
        "Precision",
        f"{kpis['precision']:.1%}",
        "Held-out · fraud class",
        theme.TEAL,
    )
    theme.kpi(columns[2], "F1-score", f"{kpis['f1']:.1%}", "Held-out · fraud class", theme.INDIGO)
    theme.kpi(
        columns[3],
        "ROC-AUC",
        f"{kpis['roc_auc']:.3f}",
        f"PR-AUC {kpis['pr_auc']:.3f}",
        theme.INDIGO,
    )

    theme.section("Risk distribution")
    left, right = st.columns([1, 1.25])

    with left:
        counts = PLATFORM["risk_counts"]
        figure = go.Figure(
            go.Bar(
                x=[str(category) for category in counts.index],
                y=counts.to_numpy(),
                marker_color=[theme.risk_colour(str(c)) for c in counts.index],
                text=[f"{int(v):,}" for v in counts.to_numpy()],
                textposition="outside",
                textfont=dict(color=theme.TEXT),
                hovertemplate="%{x}: %{y:,} transactions<extra></extra>",
            )
        )
        figure.update_layout(showlegend=False, title="Transactions by risk band")
        figure.update_yaxes(title="Transactions")
        st.plotly_chart(theme.styled(figure, height=330), width="stretch")

    with right:
        figure = go.Figure()
        for category in analytics.RISK_CATEGORIES:
            subset = frame.loc[frame["risk_category"].astype(str) == category, "risk_score"]
            if not len(subset):
                continue
            figure.add_trace(
                go.Histogram(
                    x=subset,
                    name=category,
                    marker_color=theme.risk_colour(category),
                    nbinsx=30,
                    opacity=0.85,
                    hovertemplate="%{x:.0f} · %{y} transactions<extra>"
                    + category
                    + "</extra>",
                )
            )
        figure.update_layout(barmode="stack", title="Risk score distribution")
        figure.update_xaxes(title="Risk score (0-100)")
        figure.update_yaxes(title="Transactions")
        st.plotly_chart(theme.styled(figure, height=330), width="stretch")

    theme.section("Transaction volume over time")
    timeline = PLATFORM["timeline"]
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=timeline["date"],
            y=timeline["transactions"],
            name="All transactions",
            marker_color=theme.BLUE,
            opacity=0.55,
            hovertemplate="%{x|%d %b %Y}<br>%{y:,} transactions<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=timeline["date"],
            y=timeline["flagged"],
            name="Flagged by the model",
            mode="lines",
            line=dict(color=theme.RISK_COLOURS["Critical"], width=2),
            hovertemplate="%{x|%d %b %Y}<br>%{y:,} flagged<extra></extra>",
        )
    )
    figure.update_layout(barmode="overlay", hovermode="x unified")
    figure.update_yaxes(title="Transactions per day")
    st.plotly_chart(theme.styled(figure, height=340), width="stretch")
    st.caption(
        "Daily counts come from the synthetic `transaction_time` column. The "
        "flagged line is the model's output, not ground truth."
    )

    theme.section("Alert summary")
    cursor = int(st.session_state.get("alert_cursor", INITIAL_ALERTS))
    alerts = analytics.visible_alerts(PLATFORM["alert_pool"], cursor)
    status_map = st.session_state.get("alert_status", {})
    counts = analytics.alert_counts(alerts, status_map)

    columns = st.columns(4)
    theme.kpi(columns[0], "Alerts in feed", f"{counts['total']:,}", "Simulated replay", theme.BLUE)
    theme.kpi(columns[1], "New", f"{counts['new']:,}", "Not yet reviewed", theme.TEAL)
    theme.kpi(
        columns[2],
        "Under investigation",
        f"{counts['under_investigation']:,}",
        "Assigned to a reviewer",
        theme.RISK_COLOURS["Medium"],
    )
    theme.kpi(columns[3], "Resolved", f"{counts['resolved']:,}", "Closed", theme.INDIGO)

    if len(alerts):
        latest = analytics.filter_alerts(alerts, None, None, status_map).head(5)
        st.dataframe(
            pd.DataFrame(
                {
                    "Alert": latest["alert_id"],
                    "Transaction": latest["transaction_id"],
                    "Raised at": latest["alert_time"].dt.strftime("%Y-%m-%d %H:%M"),
                    "Severity": latest["severity"],
                    "Risk score": latest["risk_score"].round(1),
                    "Status": latest["status"],
                }
            ),
            hide_index=True,
            width="stretch",
        )
    st.caption("Open **Live Alert Center** to review and action these alerts.")

    synthetic_footnote()


# Page dispatch happens at the end of the file, after every page is defined.


# ---------------------------------------------------------------------------
# Transaction Investigation Studio
# ---------------------------------------------------------------------------
def render_investigation() -> None:
    theme.page_header(
        "Transaction Investigation Studio",
        "Search the synthetic portfolio, open a transaction and read why the model "
        "scored it the way it did.",
    )

    controls = st.columns([1.3, 1.1, 0.8, 0.7])
    query = controls[0].text_input(
        "Search transaction ID",
        placeholder="e.g. BTC_SYN_000018",
        key="investigation_query",
    )
    categories = controls[1].multiselect(
        "Risk classification",
        list(analytics.RISK_CATEGORIES),
        default=[],
        key="investigation_categories",
    )
    flagged_only = controls[2].toggle(
        "Suspicious only", value=False, key="investigation_flagged"
    )
    row_limit = controls[3].selectbox(
        "Rows", (50, 100, 200, 500), index=1, key="investigation_limit"
    )

    # A new search resets any previous row selection, so the search box always
    # wins over a stale click.
    if st.session_state.get("investigation_last_query") != query:
        st.session_state["investigation_last_query"] = query
        st.session_state.pop("investigation_table", None)

    table = analytics.search_transactions(
        FRAME,
        query=query,
        categories=categories,
        flagged_only=flagged_only,
        limit=int(row_limit),
    )

    st.caption(
        f"{len(table):,} matching transactions, highest risk first. "
        "Select a row to open it."
    )

    event = st.dataframe(
        formatted_transaction_table(table),
        hide_index=True,
        width="stretch",
        height=280,
        on_select="rerun",
        selection_mode="single-row",
        key="investigation_table",
    )
    selection = getattr(event, "selection", None)
    selected_rows = list(selection.rows) if selection is not None else []

    direct_match = position_of(query) if query.strip() else None
    if selected_rows and selected_rows[0] < len(table):
        position = position_of(table.iloc[selected_rows[0]]["transaction_id"])
    elif direct_match is not None:
        position = direct_match
    else:
        position = int(FRAME["fraud_probability"].idxmax())

    if position is None:
        st.info("That transaction id is not in the synthetic dataset.")
        synthetic_footnote()
        return

    record = FRAME.iloc[position]
    explanation = analytics.explain_transaction(PLATFORM, position, top_k=6)

    theme.section("Investigation summary")
    st.markdown(
        f'<div class="ts-panel">'
        f'<div style="display: flex; align-items: center; gap: 0.6rem; '
        f'margin-bottom: 0.45rem;">'
        f'<span style="font-size: 1.05rem; font-weight: 700; color: {theme.TEXT};">'
        f"{record['transaction_id']}</span>{risk_badge(explanation['category'])}"
        f"</div>"
        f'<div style="color: {theme.TEXT_MUTED}; font-size: 0.92rem; '
        f'line-height: 1.55;">{explanation["narrative"]}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    columns = st.columns(5)
    theme.kpi(
        columns[0],
        "Amount",
        f"{record['transaction_amount']:,.4f} BTC",
        str(record["transaction_profile"]),
        theme.BLUE,
    )
    theme.kpi(
        columns[1],
        "Timestamp",
        analytics.format_timestamp(record["transaction_time"]).replace(" UTC", ""),
        "UTC · synthetic clock",
        theme.BLUE,
    )
    theme.kpi(
        columns[2],
        "Transaction profile",
        str(record["transaction_profile"]),
        "Derived from amount, fan-out and frequency",
        theme.INDIGO,
    )
    theme.kpi(
        columns[3],
        "Risk score",
        f"{explanation['risk_score']:.1f}",
        f"Classification {explanation['category']}",
        theme.risk_colour(explanation["category"]),
    )
    theme.kpi(
        columns[4],
        "Fraud probability",
        f"{explanation['probability']:.1%}",
        f"Model output · threshold {analytics.DECISION_THRESHOLD:.2f}",
        theme.risk_colour(explanation["category"]),
    )

    st.caption(
        f"Evaluation split: {record['split']} · synthetic ground-truth label: "
        f"{record['dataset_label']}. "
        + (
            "This row was part of the model's training set, so its score is an "
            "in-sample fit rather than an out-of-sample prediction."
            if record["split"] == "train"
            else "This row was held out of training, so its score is an "
            "out-of-sample prediction."
        )
    )

    theme.section("Why was this flagged?")
    left, right = st.columns([1.45, 1])

    with left:
        st.plotly_chart(
            attribution_figure(explanation["attribution"]), width="stretch"
        )
        st.caption(
            "Each feature group is set to its training-split median in turn and "
            "the transaction is re-scored. The bar is the drop in fraud "
            "probability caused by neutralising that group: positive means it "
            "pushed the transaction towards fraud, negative means it pulled the "
            "score down. This is a measurement of the fitted model, not SHAP and "
            "not a causal explanation."
        )

    with right:
        st.dataframe(
            pd.DataFrame(
                {
                    "Feature": explanation["attribution"]["feature"],
                    "Value": explanation["attribution"]["value_text"],
                    "Contribution": [
                        f"{value * 100:+.1f} pts"
                        for value in explanation["attribution"]["contribution"]
                    ],
                    "Percentile": [
                        f"{value:.0%}" for value in explanation["attribution"]["percentile"]
                    ],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "**Model probability** is the single fraud score the classifier "
            "returned for this row. **Feature contribution** is how much one "
            "group of inputs moved that score. **Global importance** (below) is a "
            "property of the whole model and says nothing about this transaction."
        )
        importance = PLATFORM["importance"].head(5)
        st.dataframe(
            pd.DataFrame(
                {
                    "Global feature importance": [
                        analytics.FEATURE_LABELS.get(name, name)
                        for name in importance.index
                    ],
                    "Weight": importance.round(4).to_numpy(),
                }
            ),
            hide_index=True,
            width="stretch",
        )

    theme.section("Case report")
    report = reports.build_case_report(PLATFORM, position)

    columns = st.columns([1, 1, 1.4])
    columns[0].download_button(
        "Download CSV",
        data=reports.to_csv(report),
        file_name=reports.report_filename(report, "csv"),
        mime="text/csv",
        width="stretch",
    )
    columns[1].download_button(
        "Download Markdown",
        data=reports.to_markdown(report).encode("utf-8"),
        file_name=reports.report_filename(report, "md"),
        mime="text/markdown",
        width="stretch",
    )
    columns[2].caption(
        f"Report {report['report_id']} · generated "
        f"{report['generated_at']} · {len(report['steps'])} recommended steps."
    )

    with st.expander("Preview the case report"):
        st.markdown(reports.to_markdown(report))

    st.warning(reports.DISCLAIMER)
    synthetic_footnote()


# ---------------------------------------------------------------------------
# Fraud Network Explorer
# ---------------------------------------------------------------------------
def resolve_clicked_node(event, nodes_in_view: list[str]) -> str | None:
    """Read a clicked node out of a Plotly selection event.

    Streamlit returns the selected points with ``customdata`` when it is
    available; the point index into the node trace is used as a fallback so a
    click still resolves if the payload changes shape.
    """
    selection = getattr(event, "selection", None)
    points = getattr(selection, "points", None) or []
    view = set(nodes_in_view)

    for point in points:
        custom = point.get("customdata") if hasattr(point, "get") else None
        if isinstance(custom, (list, tuple)) and custom:
            custom = custom[0]
        if custom is not None and str(custom) in view:
            return str(custom)

    for point in points:
        index = point.get("point_index") if hasattr(point, "get") else None
        curve = point.get("curve_number") if hasattr(point, "get") else None
        if curve == 1 and isinstance(index, int) and 0 <= index < len(nodes_in_view):
            return nodes_in_view[index]
    return None


def network_figure(subgraph, focus: str) -> go.Figure:
    """Spring-layout drawing of one neighbourhood, coloured by risk band."""
    positions = nx.spring_layout(
        subgraph, seed=analytics.NETWORK_SEED, k=1.1, iterations=90
    )

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for source, target in subgraph.edges():
        edge_x.extend([positions[source][0], positions[target][0], None])
        edge_y.extend([positions[source][1], positions[target][1], None])

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(color=theme.BORDER, width=1.2),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    nodes = list(subgraph.nodes())
    attributes = subgraph.nodes
    colours = [theme.risk_colour(attributes[node]["risk_category"]) for node in nodes]
    sizes = [
        10 + 22 * (float(attributes[node]["risk_score"]) / 100.0) for node in nodes
    ]
    labels = [
        f"{node}<br>{attributes[node]['risk_category']} · "
        f"risk {attributes[node]['risk_score']:.1f}<br>"
        f"{attributes[node]['amount']:.4f} BTC"
        for node in nodes
    ]
    outlines = [
        theme.TEAL if node == focus else theme.BACKGROUND for node in nodes
    ]

    figure.add_trace(
        go.Scatter(
            x=[positions[node][0] for node in nodes],
            y=[positions[node][1] for node in nodes],
            mode="markers",
            marker=dict(
                size=sizes,
                color=colours,
                line=dict(width=[2.5 if node == focus else 1 for node in nodes], color=outlines),
            ),
            customdata=nodes,
            text=labels,
            hovertemplate="%{text}<extra></extra>",
            showlegend=False,
        )
    )

    for category in analytics.RISK_CATEGORIES:
        figure.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=10, color=theme.risk_colour(category)),
                name=category,
                hoverinfo="skip",
            )
        )

    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    return theme.styled(figure, height=520, margin=dict(l=0, r=0, t=30, b=0))


def render_network() -> None:
    summary = analytics.network_summary(PLATFORM["network"])

    theme.page_header(
        "Fraud Network Explorer",
        "How the flagged transactions cluster together. The graph structure is "
        "generated for the demonstration; the risk values on each node come from "
        "the model.",
    )

    columns = st.columns(4)
    theme.kpi(columns[0], "Transactions (nodes)", f"{summary['nodes']:,}", "Synthetic graph", theme.BLUE)
    theme.kpi(columns[1], "Relationships (edges)", f"{summary['edges']:,}", "Generated links", theme.TEAL)
    theme.kpi(columns[2], "Clusters", f"{summary['cohorts']:,}", "Generated cohorts", theme.INDIGO)
    theme.kpi(
        columns[3],
        "Flagged nodes",
        f"{summary['flagged_nodes']:,}",
        f"{summary['critical_nodes']:,} critical",
        theme.RISK_COLOURS["Critical"],
    )

    default_focus = st.session_state.get("network_focus") or analytics.node_focus_default(PLATFORM)
    candidates = (
        FRAME.loc[FRAME["flagged"]]
        .nlargest(200, "fraud_probability")["transaction_id"]
        .tolist()
    )
    options = [default_focus] + [c for c in candidates if c != default_focus]

    controls = st.columns([1.4, 1, 1])
    # No explicit key: the widget identity depends on ``options``, so a click
    # that changes the focus also resets the selector to the new transaction.
    chosen = controls[0].selectbox(
        "Focus transaction",
        options,
        index=0,
        help="The 200 highest-scoring transactions, or the node you clicked.",
    )
    depth = controls[1].slider("Neighbourhood depth", 1, 3, 2)
    max_nodes = controls[2].slider("Maximum nodes", 15, 120, 60, step=5)

    if chosen != default_focus:
        st.session_state["network_focus"] = chosen
        st.rerun()

    focus = chosen
    subgraph = analytics.neighbourhood(
        PLATFORM["network"], focus, depth=depth, max_nodes=int(max_nodes)
    )

    st.caption(
        f"{subgraph.number_of_nodes()} transactions and "
        f"{subgraph.number_of_edges()} generated relationships around "
        f"`{focus}`. Click a node to inspect it."
    )

    event = st.plotly_chart(
        network_figure(subgraph, focus),
        width="stretch",
        on_select="rerun",
        selection_mode="points",
        key="network_chart",
    )

    clicked = resolve_clicked_node(event, list(subgraph.nodes()))
    if clicked and clicked != focus:
        st.session_state["network_focus"] = clicked
        st.rerun()

    graph = PLATFORM["network"]
    attributes = graph.nodes[focus]
    position = position_of(focus)
    record = FRAME.iloc[position] if position is not None else None

    theme.section("Selected transaction")
    columns = st.columns(5)
    theme.kpi(columns[0], "Transaction", focus, f"Cluster CL-{int(attributes['cohort']):03d}", theme.BLUE)
    theme.kpi(
        columns[1],
        "Risk score",
        f"{attributes['risk_score']:.1f}",
        f"Classification {attributes['risk_category']}",
        theme.risk_colour(attributes["risk_category"]),
    )
    theme.kpi(
        columns[2],
        "Fraud probability",
        f"{record['fraud_probability']:.1%}" if record is not None else "n/a",
        f"Threshold {analytics.DECISION_THRESHOLD:.2f}",
        theme.risk_colour(attributes["risk_category"]),
    )
    theme.kpi(
        columns[3],
        "Connections",
        f"{graph.degree(focus):,}",
        "Generated relationships",
        theme.TEAL,
    )
    theme.kpi(
        columns[4],
        "Amount",
        f"{attributes['amount']:,.4f} BTC",
        analytics.format_timestamp(attributes["timestamp"]),
        theme.INDIGO,
    )

    theme.section("Suspicious clusters")
    clusters = analytics.suspicious_clusters(graph)
    if len(clusters):
        st.dataframe(
            pd.DataFrame(
                {
                    "Cluster": clusters["cluster"],
                    "Transactions": clusters["transactions"],
                    "Flagged": clusters["flagged"],
                    "Flagged share": [f"{value:.0%}" for value in clusters["flagged_share"]],
                    "Mean risk score": clusters["mean_risk_score"].round(1),
                    "Peak risk score": clusters["peak_risk_score"].round(1),
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "A cluster is one generated cohort; the ranking counts the model's "
            "own flags inside it. It is a view of the synthetic graph, not "
            "evidence of organised activity."
        )
    else:
        st.info("No cohort currently holds enough flagged transactions to rank.")

    with st.expander("How this network is generated"):
        st.markdown(
            "The relationship graph is **synthetic**. It is built from the "
            "synthetic transaction table by `analytics.build_network` with these "
            "steps:\n\n"
            f"1. Every transaction is assigned to one of **{analytics.NETWORK_COHORTS}** "
            f"cohorts by a seeded RNG (seed **{analytics.NETWORK_SEED}**).\n"
            "2. Inside a cohort, transactions are chained in timestamp order, so "
            "each one links to the next.\n"
            f"3. Each transaction also gets **{analytics.NETWORK_FANOUT}** extra "
            "links to later members of the same cohort, which produces fan-out "
            "shapes.\n\n"
            "No edge represents a real blockchain relationship. The node risk "
            "score and classification are the model's output for that synthetic "
            "transaction."
        )

    synthetic_footnote()


# ---------------------------------------------------------------------------
# What-If Simulator
# ---------------------------------------------------------------------------
# (field, label, kind, step, format) - bounds are taken from the dataset so a
# simulated row can never leave the range the model was trained on.
SIMULATOR_FIELDS = (
    ("transaction_amount", "Transaction amount (BTC)", "number", 0.01, None),
    ("average_transaction_amount", "Average amount (BTC)", "number", 0.01, None),
    ("transaction_frequency", "Transactions in window", "slider", 1, "%d"),
    ("unique_counterparty_count", "Unique counterparties", "slider", 1, "%d"),
    ("network_degree", "Network degree", "slider", 1, "%d"),
    ("transaction_velocity", "Velocity", "slider", 0.1, "%.2f"),
    ("sender_risk_score", "Sender risk score", "slider", 0.01, "%.2f"),
    ("receiver_risk_score", "Receiver risk score", "slider", 0.01, "%.2f"),
    ("suspicious_pattern_score", "Heuristic pattern score", "slider", 0.01, "%.2f"),
)


def simulator_default_position() -> int:
    """The flagged transaction closest to the decision boundary.

    Scores there are the ones a user can actually move across a category
    boundary, which makes the simulator informative rather than stuck at 100%.
    """
    flagged = FRAME[FRAME["flagged"]]
    if not len(flagged):
        return int(FRAME["fraud_probability"].idxmax())
    distance = (flagged["fraud_probability"] - analytics.DECISION_THRESHOLD).abs()
    return int(distance.idxmin())


def simulator_widget(container, field: str, label: str, kind: str, step, number_format, original: float):
    """One simulator input, seeded from the selected transaction."""
    key = f"sim_{field}"
    st.session_state.setdefault(key, float(original))

    column = FRAME[field]
    lower = float(min(column.min(), original))
    upper = float(max(column.max(), original))

    if kind == "number":
        return container.number_input(
            label,
            min_value=max(lower, 0.0),
            max_value=upper,
            step=float(step),
            key=key,
            format="%.4f",
        )
    return container.slider(
        label,
        min_value=lower,
        max_value=upper,
        step=float(step),
        key=key,
        format=number_format,
    )


def render_simulator() -> None:
    theme.page_header(
        "What-If Fraud Simulator",
        "Change a transaction's characteristics and watch the trained model "
        "re-score it. A direct read of model behaviour under different inputs.",
    )

    flagged_ids = FRAME.loc[FRAME["flagged"], "transaction_id"].tolist()
    default_position = simulator_default_position()
    default_id = str(FRAME.iloc[default_position]["transaction_id"])
    options = [default_id] + [value for value in flagged_ids if value != default_id]

    selected = st.selectbox(
        "Transaction to simulate",
        options,
        index=0,
        help="Flagged synthetic transactions. The default sits closest to the "
        "decision threshold, where score changes are easiest to see.",
    )

    if st.session_state.get("sim_transaction") != selected:
        st.session_state["sim_transaction"] = selected
        for field, *_ in SIMULATOR_FIELDS:
            st.session_state.pop(f"sim_{field}", None)
        st.session_state.pop("sim_hour", None)

    position = position_of(selected)
    if position is None:
        st.info("That transaction id is not in the synthetic dataset.")
        synthetic_footnote()
        return

    record = FRAME.iloc[position]
    original_hour = int(pd.Timestamp(record["transaction_time"]).hour)
    st.session_state.setdefault("sim_hour", original_hour)

    st.caption(
        f"Baseline: {record['transaction_amount']:,.4f} BTC at "
        f"{analytics.format_timestamp(record['transaction_time'])}, "
        f"risk score {record['risk_score']:.1f} "
        f"({record['risk_category']})."
    )

    theme.section("Adjust the transaction")
    left, right = st.columns(2)
    overrides: dict[str, float] = {}

    for index, (field, label, kind, step, number_format) in enumerate(SIMULATOR_FIELDS):
        container = left if index % 2 == 0 else right
        overrides[field] = simulator_widget(
            container, field, label, kind, step, number_format, float(record[field])
        )

    overrides["hour"] = right.slider(
        "Time of day (UTC hour)", 0, 23, key="sim_hour", format="%d"
    )

    if st.button("Reset to original values"):
        for field, *_ in SIMULATOR_FIELDS:
            st.session_state.pop(f"sim_{field}", None)
        st.session_state.pop("sim_hour", None)
        st.rerun()

    result = analytics.simulate_what_if(PLATFORM, position, overrides)

    theme.section("Simulation result")
    columns = st.columns(4)
    theme.kpi(
        columns[0],
        "Original risk score",
        f"{result['original_probability'] * 100:.1f}",
        result["original_category"],
        theme.risk_colour(result["original_category"]),
    )
    theme.kpi(
        columns[1],
        "Simulated risk score",
        f"{result['simulated_probability'] * 100:.1f}",
        result["simulated_category"],
        theme.risk_colour(result["simulated_category"]),
    )
    theme.kpi(
        columns[2],
        "Change",
        f"{result['delta_points']:+.1f} pts",
        "Simulated minus original",
        theme.TEAL if result["delta_points"] < 0 else theme.RISK_COLOURS["High"],
    )
    theme.kpi(
        columns[3],
        "Classification",
        f"{result['original_category']} → {result['simulated_category']}",
        "Risk band before and after",
        theme.risk_colour(result["simulated_category"]),
    )

    left, right = st.columns([1, 1.3])
    with left:
        st.plotly_chart(
            comparison_bar(
                result["original_probability"], result["simulated_probability"]
            ),
            width="stretch",
        )
    with right:
        st.markdown(
            f'<div class="ts-panel" style="min-height: 240px;">'
            f'<div style="font-size: 0.72rem; letter-spacing: 0.08em; '
            f'text-transform: uppercase; color: {theme.TEXT_FAINT}; '
            f'font-weight: 700; margin-bottom: 0.5rem;">What changed</div>'
            f'<div style="color: {theme.TEXT_MUTED}; font-size: 0.92rem; '
            f'line-height: 1.6;">{result["narrative"]}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

    if len(result["drivers"]):
        st.dataframe(
            pd.DataFrame(
                {
                    "Input": result["drivers"]["label"],
                    "Original": result["drivers"]["original"].map(
                        lambda value: f"{value:,.4f}"
                    ),
                    "Simulated": result["drivers"]["simulated"].map(
                        lambda value: f"{value:,.4f}"
                    ),
                    "Isolated effect": [
                        f"{value * 100:+.2f} pts"
                        for value in result["drivers"]["isolated_effect"]
                    ],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "**Isolated effect** is the simulated probability minus the "
            "probability with only that input reverted to its original value, so "
            "it shows what that single change did holding the rest of the "
            "simulation fixed."
        )

    st.warning(
        "Changing an input and seeing the score move shows how **this model** "
        "responds. It is not evidence that the characteristic causes fraud, and "
        "the synthetic data was generated with overlapping classes precisely so "
        "that simple rules do not separate them."
    )
    synthetic_footnote()


# ---------------------------------------------------------------------------
# Live Alert Center
# ---------------------------------------------------------------------------
def render_alerts() -> None:
    pool = PLATFORM["alert_pool"]
    st.session_state.setdefault("alert_cursor", INITIAL_ALERTS)
    st.session_state.setdefault("alert_status", {})
    status_map: dict[str, str] = st.session_state["alert_status"]

    theme.page_header(
        "Live Alert Center",
        "A simulated alert stream: flagged synthetic transactions replayed in "
        "timestamp order, with triage status you control.",
    )

    controls = st.columns([1, 1, 0.8, 0.7])
    severities = controls[0].multiselect(
        "Severity", list(analytics.RISK_CATEGORIES), default=[], key="alert_severities"
    )
    statuses = controls[1].multiselect(
        "Status", list(analytics.ALERT_STATUSES), default=[], key="alert_statuses"
    )

    cursor = int(st.session_state["alert_cursor"])
    if controls[2].button("Advance simulation", width="stretch"):
        cursor = min(cursor + ALERT_BATCH, len(pool))
        st.session_state["alert_cursor"] = cursor
    if controls[3].button("Reset feed", width="stretch"):
        cursor = INITIAL_ALERTS
        st.session_state["alert_cursor"] = cursor
        status_map.clear()

    alerts = analytics.visible_alerts(pool, cursor)
    counts = analytics.alert_counts(alerts, status_map)

    columns = st.columns(4)
    theme.kpi(columns[0], "Alerts in feed", f"{counts['total']:,}", f"of {len(pool):,} flagged", theme.BLUE)
    theme.kpi(columns[1], "New", f"{counts['new']:,}", "Awaiting triage", theme.TEAL)
    theme.kpi(
        columns[2],
        "Under investigation",
        f"{counts['under_investigation']:,}",
        "Assigned to a reviewer",
        theme.RISK_COLOURS["Medium"],
    )
    theme.kpi(columns[3], "Resolved", f"{counts['resolved']:,}", "Closed", theme.INDIGO)

    if len(alerts):
        st.caption(
            "Simulation clock: "
            f"{analytics.format_timestamp(alerts['alert_time'].max())} · "
            f"{counts['critical']:,} critical and {counts['high']:,} high-severity "
            "alerts in the feed."
        )

    filtered = analytics.filter_alerts(alerts, severities, statuses, status_map)

    if not len(filtered):
        st.info(
            "No alerts match the current filters. Widen the severity or status "
            "filter, or advance the simulation to bring in more transactions."
        )
        synthetic_footnote()
        return

    st.dataframe(
        pd.DataFrame(
            {
                "Alert": filtered["alert_id"],
                "Transaction": filtered["transaction_id"],
                "Raised at": filtered["alert_time"].dt.strftime("%Y-%m-%d %H:%M"),
                "Amount (BTC)": filtered["amount_btc"].round(4),
                "Severity": filtered["severity"],
                "Risk score": filtered["risk_score"].round(1),
                "Profile": filtered["transaction_profile"],
                "Status": filtered["status"],
            }
        ),
        hide_index=True,
        width="stretch",
        height=300,
    )

    labels = {
        row.alert_id: (
            f"{row.alert_id} · {row.severity} · {row.transaction_id} · "
            f"{analytics.format_timestamp(row.alert_time)}"
        )
        for row in filtered.itertuples()
    }
    options = filtered["alert_id"].tolist()
    if st.session_state.get("alert_selected") not in options:
        st.session_state["alert_selected"] = options[0]

    theme.section("Triage the selected alert")
    selected = st.selectbox(
        "Selected alert",
        options,
        key="alert_selected",
        format_func=lambda alert_id: labels.get(alert_id, alert_id),
    )

    row = filtered.loc[filtered["alert_id"] == selected].iloc[0]
    current_status = status_map.get(selected, analytics.ALERT_STATUSES[0])

    columns = st.columns(4)
    theme.kpi(columns[0], "Severity", row["severity"], row["transaction_id"], theme.risk_colour(row["severity"]))
    theme.kpi(columns[1], "Risk score", f"{row['risk_score']:.1f}", f"{row['probability']:.1%} probability", theme.risk_colour(row["severity"]))
    theme.kpi(columns[2], "Amount", f"{row['amount_btc']:,.4f} BTC", row["transaction_profile"], theme.BLUE)
    theme.kpi(columns[3], "Status", current_status, "Stored in this session", theme.INDIGO)

    actions = st.columns(3)
    if actions[0].button("Mark under investigation", width="stretch"):
        status_map[selected] = "Under Investigation"
        st.rerun()
    if actions[1].button("Resolve", width="stretch"):
        status_map[selected] = "Resolved"
        st.rerun()
    if actions[2].button("Reopen as new", width="stretch"):
        status_map[selected] = "New"
        st.rerun()

    st.caption(
        "Statuses live in Streamlit session state for this browser session. "
        "Nothing is written to disk and no external monitoring service is "
        "involved. To investigate the transaction behind an alert, open "
        "**Transaction Investigation** and search for its id."
    )
    synthetic_footnote()


# ---------------------------------------------------------------------------
# Model Intelligence
# ---------------------------------------------------------------------------
def render_model_intelligence() -> None:
    metrics = PLATFORM["metrics"]
    matrix = np.asarray(PLATFORM["confusion_matrix"])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()

    theme.page_header(
        "Model Intelligence",
        "Measured performance of the synthetic Random Forest on its held-out "
        "split, plus the diagnostics behind the score.",
    )

    columns = st.columns(6)
    theme.kpi(columns[0], "Precision", f"{metrics['precision']:.1%}", "Fraud class", theme.BLUE)
    theme.kpi(columns[1], "Recall", f"{metrics['recall']:.1%}", "Fraud class", theme.TEAL)
    theme.kpi(columns[2], "F1-score", f"{metrics['f1_score']:.1%}", "Fraud class", theme.INDIGO)
    theme.kpi(columns[3], "PR-AUC", f"{metrics['average_precision_pr_auc']:.3f}", "Average precision", theme.INDIGO)
    theme.kpi(columns[4], "ROC-AUC", f"{metrics['roc_auc']:.3f}", "Threshold-free", theme.INDIGO)
    theme.kpi(columns[5], "Accuracy", f"{metrics['accuracy']:.2%}", "All classes", theme.BLUE)

    st.caption(
        f"Measured on {PLATFORM['test_rows']:,} held-out transactions "
        f"({int(np.asarray(PLATFORM['test_targets']).sum()):,} fraudulent by "
        f"construction) from an 80/20 stratified split with seed "
        f"{PLATFORM['bundle']['random_seed']}. The model saw the other "
        f"{PLATFORM['train_rows']:,} rows during training."
    )

    theme.section("Confusion matrix and class breakdown")
    left, right = st.columns([1, 1])

    with left:
        figure = go.Figure(
            go.Heatmap(
                z=matrix,
                x=["Predicted legitimate", "Predicted fraudulent"],
                y=["Actually legitimate", "Actually fraudulent"],
                colorscale=[[0.0, theme.SURFACE], [1.0, theme.BLUE]],
                text=[[f"{int(value):,}" for value in row] for row in matrix],
                texttemplate="%{text}",
                textfont=dict(size=16, color=theme.TEXT),
                showscale=False,
                hovertemplate="%{y} → %{x}<br>%{z:,} transactions<extra></extra>",
            )
        )
        figure.update_yaxes(autorange="reversed")
        st.plotly_chart(theme.styled(figure, height=320), width="stretch")

    with right:
        st.dataframe(
            pd.DataFrame(
                {
                    "Outcome": [
                        "True negatives",
                        "False positives",
                        "False negatives",
                        "True positives",
                    ],
                    "Meaning": [
                        "Legitimate, scored legitimate",
                        "Legitimate, flagged as fraud",
                        "Fraud, missed by the model",
                        "Fraud, correctly flagged",
                    ],
                    "Transactions": [
                        int(true_negative),
                        int(false_positive),
                        int(false_negative),
                        int(true_positive),
                    ],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"At the {analytics.DECISION_THRESHOLD:.2f} threshold the model "
            f"catches {int(true_positive):,} of "
            f"{int(true_positive + false_negative):,} fraudulent transactions and "
            f"raises {int(false_positive):,} false alarms."
        )

    theme.section("Evaluation curves")
    left, right = st.columns(2)

    with left:
        roc = PLATFORM["roc"]
        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=roc["fpr"],
                y=roc["tpr"],
                mode="lines",
                line=dict(color=theme.TEAL, width=2),
                name="ROC",
                hovertemplate="FPR %{x:.3f}<br>TPR %{y:.3f}<extra></extra>",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(color=theme.TEXT_FAINT, width=1, dash="dot"),
                name="Chance",
                hoverinfo="skip",
            )
        )
        figure.update_layout(
            title=f"ROC curve · AUC {metrics['roc_auc']:.3f}", showlegend=False
        )
        figure.update_xaxes(title="False positive rate")
        figure.update_yaxes(title="True positive rate")
        st.plotly_chart(theme.styled(figure, height=340), width="stretch")

    with right:
        pr = PLATFORM["pr"]
        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=pr["recall"],
                y=pr["precision"],
                mode="lines",
                line=dict(color=theme.BLUE, width=2),
                name="Precision-recall",
                hovertemplate="Recall %{x:.3f}<br>Precision %{y:.3f}<extra></extra>",
            )
        )
        figure.update_layout(
            title=f"Precision-recall · AP {metrics['average_precision_pr_auc']:.3f}",
            showlegend=False,
        )
        figure.update_xaxes(title="Recall")
        figure.update_yaxes(title="Precision")
        st.plotly_chart(theme.styled(figure, height=340), width="stretch")

    theme.section("Score separation and feature importance")
    left, right = st.columns([1, 1])

    with left:
        targets = np.asarray(PLATFORM["test_targets"])
        probabilities = np.asarray(PLATFORM["test_probabilities"])
        figure = go.Figure()
        for label, mask, colour in (
            ("Actually legitimate", targets == 0, theme.TEAL),
            ("Actually fraudulent", targets == 1, theme.RISK_COLOURS["Critical"]),
        ):
            figure.add_trace(
                go.Histogram(
                    x=probabilities[mask],
                    name=label,
                    marker_color=colour,
                    nbinsx=40,
                    opacity=0.8,
                    hovertemplate="%{x:.2f} · %{y} transactions<extra>"
                    + label
                    + "</extra>",
                )
            )
        figure.update_layout(barmode="overlay", title="Held-out score separation")
        figure.update_xaxes(title="Fraud probability")
        figure.update_yaxes(title="Transactions")
        st.plotly_chart(theme.styled(figure, height=360), width="stretch")

    with right:
        importance = PLATFORM["importance"].head(12).iloc[::-1]
        figure = go.Figure(
            go.Bar(
                x=importance.to_numpy(),
                y=[analytics.FEATURE_LABELS.get(name, name) for name in importance.index],
                orientation="h",
                marker_color=theme.INDIGO,
                text=[f"{value:.3f}" for value in importance.to_numpy()],
                textposition="outside",
                textfont=dict(color=theme.TEXT),
                hovertemplate="%{y}: %{x:.4f}<extra></extra>",
            )
        )
        figure.update_layout(title="Global feature importance", showlegend=False)
        figure.update_xaxes(title="Impurity-based importance")
        figure.update_yaxes(title="")
        st.plotly_chart(
            theme.styled(figure, height=360, margin=dict(l=10, r=55, t=40, b=10)),
            width="stretch",
        )

    theme.section("Dataset and model facts")
    left, right = st.columns([1, 1])

    with left:
        st.dataframe(
            pd.DataFrame(
                {
                    "Class": ["Legitimate", "Fraudulent"],
                    "Transactions": [PLATFORM["legit_rows"], PLATFORM["fraud_rows"]],
                    "Share": [
                        f"{PLATFORM['legit_rows'] / PLATFORM['total_rows']:.2%}",
                        f"{PLATFORM['fraud_rows'] / PLATFORM['total_rows']:.2%}",
                    ],
                    "In held-out split": [
                        int((targets == 0).sum()),
                        int((targets == 1).sum()),
                    ],
                }
            ),
            hide_index=True,
            width="stretch",
        )

    with right:
        bundle = PLATFORM["bundle"]
        st.dataframe(
            pd.DataFrame(
                {
                    "Setting": [
                        "Model",
                        "Estimators",
                        "Max depth",
                        "Class weight",
                        "Random seed",
                        "Decision threshold",
                        "Training rows",
                        "Held-out rows",
                        "Artifact source",
                        "Trained at (UTC)",
                    ],
                    "Value": [
                        "RandomForestClassifier",
                        f"{len(bundle['model'].estimators_)}",
                        "14",
                        "balanced_subsample",
                        f"{bundle['random_seed']}",
                        f"{analytics.DECISION_THRESHOLD:.2f}",
                        f"{PLATFORM['train_rows']:,}",
                        f"{PLATFORM['test_rows']:,}",
                        "saved artifact"
                        if PLATFORM["source"] == "disk"
                        else "regenerated in this session",
                        bundle["trained_at_utc"],
                    ],
                }
            ),
            hide_index=True,
            width="stretch",
        )

    st.warning(
        "**Synthetic evaluation only.** These metrics describe a Random Forest "
        "on a generated dataset whose fraudulent scenarios were designed to be "
        "detectable with deliberate overlap. They are not real-world Bitcoin "
        "fraud detection performance, and the dataset contains no real "
        "transactions."
    )
    synthetic_footnote()


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
if page == "Command Center":
    render_command_center()
elif page == "Transaction Investigation":
    render_investigation()
elif page == "Fraud Network":
    render_network()
elif page == "What-If Simulator":
    render_simulator()
elif page == "Live Alert Center":
    render_alerts()
else:
    render_model_intelligence()
