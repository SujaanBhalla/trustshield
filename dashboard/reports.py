"""Case report generation for the TrustShield investigation studio.

Reports are assembled only from values the platform already computed - the
model's probability, the occlusion attribution and the transaction's own
fields. Nothing is invented, and every report carries the synthetic-data
disclaimer.

Two formats are produced because they serve different purposes: CSV for a
spreadsheet hand-off, Markdown for a readable case note.
"""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone

import pandas as pd

import analytics

DISCLAIMER = (
    "Synthetic demonstration. TrustShield runs on a generated Bitcoin-style "
    "transaction dataset and a model trained on it. This report is not a "
    "determination of fraud, has not been reviewed by a human analyst, and must "
    "not be used for real-world enforcement, compliance or financial decisions."
)

PLAYBOOK_NOTE = (
    "Next steps below are a generic investigation template, not findings about "
    "this transaction."
)


def build_case_report(platform: dict, position: int, top_features: int = 5) -> dict:
    """Collect everything a case report needs for one transaction."""
    frame = platform["frame"]
    record = frame.iloc[position]
    explanation = analytics.explain_transaction(platform, position, top_k=top_features)

    transaction_id = str(record["transaction_id"])
    cluster = _cluster_for(platform, transaction_id)

    return {
        "report_id": f"TS-{transaction_id}",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
        "transaction_id": transaction_id,
        "timestamp": analytics.format_timestamp(record["transaction_time"]),
        "amount_btc": float(record["transaction_amount"]),
        "profile": str(record["transaction_profile"]),
        "dataset_label": str(record["dataset_label"]),
        "split": str(record["split"]),
        "probability": explanation["probability"],
        "risk_score": explanation["risk_score"],
        "category": explanation["category"],
        "flagged": bool(record["flagged"]),
        "cluster": cluster,
        "attribution": explanation["attribution"],
        "summary": explanation["narrative"],
        "steps": _recommended_steps(explanation, cluster),
        "disclaimer": DISCLAIMER,
        "model": _model_line(platform),
    }


def _cluster_for(platform: dict, transaction_id: str) -> str:
    """The generated cohort this transaction belongs to, if it is in the graph."""
    graph = platform["network"]
    if transaction_id not in graph:
        return "not in network view"
    return f"CL-{int(graph.nodes[transaction_id]['cohort']):03d}"


def _model_line(platform: dict) -> str:
    bundle = platform["bundle"]
    return (
        f"RandomForestClassifier, {len(bundle['model'].estimators_)} estimators, "
        f"seed {bundle['random_seed']}, decision threshold "
        f"{analytics.DECISION_THRESHOLD:.2f}, trained {bundle['trained_at_utc']}"
    )


def _recommended_steps(explanation: dict, cluster: str) -> list[str]:
    """Template playbook steps, phrased so they read as actions not findings."""
    attribution = explanation["attribution"]
    top = attribution.iloc[0] if len(attribution) else None
    steps = []
    if top is not None:
        steps.append(
            f"Review the {top['feature'].lower()} of this transaction "
            f"({top['value_text']}) against the counterparty's normal behaviour."
        )
    steps.append(
        f"Pull the other transactions in generated cluster {cluster} and check "
        "whether the same feature pattern repeats."
    )
    steps.append(
        "Confirm the destination wallet against the internal allow and deny lists "
        "before any customer-facing action."
    )
    if explanation["category"] == "Critical":
        steps.append(
            "Escalate to a human reviewer today: the model places this transaction "
            "in the highest severity band."
        )
    elif explanation["category"] == "High":
        steps.append("Queue for human review in the next review cycle.")
    else:
        steps.append(
            "No immediate action needed; keep the transaction in the monitoring "
            "queue and re-score if new counterparty data arrives."
        )
    steps.append(
        "Record the reviewer decision and the evidence used, so the case is "
        "auditable."
    )
    return steps


def to_csv(report: dict) -> bytes:
    """Render the report as a two-column CSV, ready for download."""
    rows: list[tuple[str, str]] = [
        ("Report ID", report["report_id"]),
        ("Generated at (UTC)", report["generated_at"]),
        ("Model", report["model"]),
        ("", ""),
        ("Transaction ID", report["transaction_id"]),
        ("Transaction timestamp", report["timestamp"]),
        ("Amount (BTC)", f"{report['amount_btc']:.6f}"),
        ("Derived transaction profile", report["profile"]),
        ("Generated cluster", report["cluster"]),
        ("Dataset label (synthetic ground truth)", report["dataset_label"]),
        ("Evaluation split", report["split"]),
        ("", ""),
        ("Fraud probability", f"{report['probability']:.4f}"),
        ("Risk score (0-100)", f"{report['risk_score']:.1f}"),
        ("Risk classification", report["category"]),
        ("Flagged at threshold", "yes" if report["flagged"] else "no"),
        ("", ""),
    ]

    for index, row in enumerate(report["attribution"].itertuples(), start=1):
        rows.append(
            (
                f"Contributing feature {index}",
                f"{row.feature} = {row.value_text} "
                f"(contribution {row.contribution * 100:+.2f} pts, "
                f"percentile {row.percentile:.0%})",
            )
        )

    rows.extend(
        [
            ("", ""),
            ("Investigation summary", report["summary"]),
            ("", ""),
        ]
    )
    for index, step in enumerate(report["steps"], start=1):
        rows.append((f"Recommended step {index}", step))

    rows.extend(
        [
            ("", ""),
            ("Next-steps note", PLAYBOOK_NOTE),
            ("Disclaimer", report["disclaimer"]),
        ]
    )

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["Field", "Value"])
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def to_markdown(report: dict) -> str:
    """Render the report as a readable Markdown case note."""
    lines = [
        f"# TrustShield case report - {report['transaction_id']}",
        "",
        f"**Report ID:** {report['report_id']}  ",
        f"**Generated at (UTC):** {report['generated_at']}  ",
        f"**Model:** {report['model']}",
        "",
        "## Transaction",
        "",
        f"- Transaction ID: `{report['transaction_id']}`",
        f"- Timestamp: {report['timestamp']}",
        f"- Amount: {report['amount_btc']:.6f} BTC",
        f"- Derived transaction profile: {report['profile']}",
        f"- Generated cluster: {report['cluster']}",
        f"- Dataset label (synthetic ground truth): {report['dataset_label']}",
        f"- Evaluation split: {report['split']}",
        "",
        "## Risk assessment",
        "",
        f"- Fraud probability: **{report['probability']:.2%}**",
        f"- Risk score: **{report['risk_score']:.1f} / 100**",
        f"- Risk classification: **{report['category']}**",
        f"- Flagged at threshold ({analytics.DECISION_THRESHOLD:.2f}): "
        f"{'yes' if report['flagged'] else 'no'}",
        "",
        "## Contributing features",
        "",
        "| Feature | Value | Contribution | Percentile |",
        "|---|---|---|---|",
    ]
    for row in report["attribution"].itertuples():
        lines.append(
            f"| {row.feature} | {row.value_text} | "
            f"{row.contribution * 100:+.2f} pts | {row.percentile:.0%} |"
        )

    lines.extend(
        [
            "",
            "## Investigation summary",
            "",
            report["summary"],
            "",
            "## Recommended next steps",
            "",
        ]
    )
    lines.extend(f"{index}. {step}" for index, step in enumerate(report["steps"], start=1))

    lines.extend(
        [
            "",
            f"_{PLAYBOOK_NOTE}_",
            "",
            "---",
            "",
            f"**Disclaimer:** {report['disclaimer']}",
            "",
        ]
    )
    return "\n".join(lines)


def report_filename(report: dict, extension: str) -> str:
    """Stable, filesystem-safe download name."""
    return f"trustshield_case_{report['transaction_id']}.{extension}"
