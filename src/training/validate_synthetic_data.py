"""
TrustShield — Digital Fraud Intelligence
Synthetic Dataset Validation & Quality Audit Script

Save to: trustshield/src/training/validate_synthetic_data.py
Validates: trustshield/data/processed/synthetic_bitcoin_transactions.csv
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd


EXPECTED_COLUMNS = [
    "transaction_id",
    "transaction_amount",
    "transaction_frequency",
    "sender_risk_score",
    "receiver_risk_score",
    "transaction_time",
    "unique_counterparty_count",
    "average_transaction_amount",
    "transaction_velocity",
    "network_degree",
    "suspicious_pattern_score",
    "fraud_label",
]


def resolve_project_root() -> Path:
    current_file = Path(__file__).resolve()
    if current_file.parent.name == "training" and current_file.parent.parent.name == "src":
        return current_file.parent.parent.parent
    return Path.cwd()


def validate_dataset() -> None:
    project_root = resolve_project_root()
    csv_path = project_root / "data" / "processed" / "synthetic_bitcoin_transactions.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found at: {csv_path}")

    df = pd.read_csv(csv_path)

    # 1. Schema & Row Count
    assert list(df.columns) == EXPECTED_COLUMNS, (
        f"Column mismatch.\nExpected: {EXPECTED_COLUMNS}\nGot: {list(df.columns)}"
    )
    assert len(df) == 10_000, f"Expected 10,000 rows, found {len(df)}"

    # 2. Missing Values & Duplicates
    null_counts = df.isna().sum()
    assert null_counts.sum() == 0, f"Found missing values:\n{null_counts[null_counts > 0]}"

    dup_ids = df["transaction_id"].duplicated().sum()
    assert dup_ids == 0, f"Found {dup_ids} duplicate transaction_id values"

    # 3. Fraud Label Integrity & Target Proportion (10-15%)
    unique_labels = set(df["fraud_label"].unique())
    assert unique_labels == {0, 1}, f"Invalid fraud_label values: {unique_labels}"
    fraud_rate = df["fraud_label"].mean() * 100.0
    assert 10.0 <= fraud_rate <= 15.0, f"Fraud rate {fraud_rate:.2f}% outside 10-15% range"

    # 4. Timestamp & Numeric Range Validation
    parsed_ts = pd.to_datetime(df["transaction_time"], format="%Y-%m-%dT%H:%M:%SZ", utc=True)
    assert not parsed_ts.isna().any(), "Invalid ISO-8601 timestamp format detected"

    assert (df["transaction_amount"] > 0).all(), "Non-positive transaction_amount detected"
    assert (df["average_transaction_amount"] > 0).all(), "Non-positive average_transaction_amount detected"
    assert (df["transaction_frequency"] >= 1).all(), "transaction_frequency must be >= 1"
    assert (df["unique_counterparty_count"] >= 1).all(), "unique_counterparty_count must be >= 1"
    assert (df["network_degree"] >= df["unique_counterparty_count"]).all(), (
        "network_degree cannot be smaller than unique_counterparty_count"
    )
    assert df["sender_risk_score"].between(0.0, 1.0).all(), "sender_risk_score out of [0, 1]"
    assert df["receiver_risk_score"].between(0.0, 1.0).all(), "receiver_risk_score out of [0, 1]"
    assert df["suspicious_pattern_score"].between(0.0, 1.0).all(), "suspicious_pattern_score out of [0, 1]"

    print("====================================================================")
    print("[PASS] TrustShield Synthetic Dataset Validation Succeeded")
    print("====================================================================")
    print(f"File Path        : {csv_path}")
    print(f"Row Count        : {len(df):,}")
    print(f"Columns          : {len(df.columns)}")
    print(f"Missing Values   : {int(null_counts.sum())}")
    print(f"Duplicate IDs    : {int(dup_ids)}")
    print(f"Fraud Proportion : {fraud_rate:.2f}% ({int(df['fraud_label'].sum()):,} / {len(df):,})")
    print("\n--- Data Types ---")
    print(df.dtypes.to_string())

    numeric_cols = [
        "transaction_amount",
        "transaction_frequency",
        "sender_risk_score",
        "receiver_risk_score",
        "unique_counterparty_count",
        "average_transaction_amount",
        "transaction_velocity",
        "network_degree",
        "suspicious_pattern_score",
    ]
    print("\n--- Mean & Std by Class (0 = Legitimate, 1 = Fraudulent) ---")
    summary = df.groupby("fraud_label")[numeric_cols].agg(["mean", "std"]).round(3)
    print(summary.to_string())
    print("====================================================================")


if __name__ == "__main__":
    validate_dataset()