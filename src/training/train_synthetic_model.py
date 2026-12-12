"""
TrustShield — Digital Fraud Intelligence
Synthetic Bitcoin Fraud Detection Model Training Script

Save to: trustshield/src/training/train_synthetic_model.py
Reads  : trustshield/data/processed/synthetic_bitcoin_transactions.csv
Outputs:
  - trustshield/models/synthetic_random_forest.joblib
  - trustshield/results/synthetic_model_results.txt
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


RANDOM_SEED = 42
TEST_SIZE = 0.20

BASE_NUMERIC_FEATURES = [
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


def resolve_project_root() -> Path:
    """Resolve the trustshield/ project root regardless of current working directory."""
    current_file = Path(__file__).resolve()
    if current_file.parent.name == "training" and current_file.parent.parent.name == "src":
        return current_file.parent.parent.parent
    return Path.cwd()


def extract_row_level_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct model features strictly per-row (zero cross-row aggregation):
      - Drops `transaction_id` and raw `transaction_time` string.
      - Extracts cyclical hour features and off-peak UTC indicator from `transaction_time`.
    """
    features = df[BASE_NUMERIC_FEATURES].copy()

    parsed_time = pd.to_datetime(df["transaction_time"], utc=True)
    hour = parsed_time.dt.hour.astype(float)
    day_of_week = parsed_time.dt.dayofweek.astype(float)

    features["tx_hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    features["tx_hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    features["tx_day_of_week"] = day_of_week
    features["is_off_peak_utc"] = ((hour >= 0) & (hour <= 5)).astype(int)

    return features


def main() -> None:
    project_root = resolve_project_root()
    data_path = project_root / "data" / "processed" / "synthetic_bitcoin_transactions.csv"
    model_path = project_root / "models" / "synthetic_random_forest.joblib"
    results_path = project_root / "results" / "synthetic_model_results.txt"

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. "
            "Run src/training/generate_synthetic_data.py first."
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    X = extract_row_level_features(df)
    y = df["fraud_label"].astype(int)

    # Stratified split prior to model fitting to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    clf = RandomForestClassifier(
        n_estimators=250,
        max_depth=14,
        min_samples_split=6,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    avg_precision = average_precision_score(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    cls_report = classification_report(
        y_test,
        y_pred,
        target_names=["Legitimate (0)", "Fraudulent (1)"],
        digits=4,
    )

    importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)

    # Save model artifact bundle for inference integration
    artifact_bundle = {
        "model": clf,
        "feature_columns": list(X.columns),
        "target_column": "fraud_label",
        "random_seed": RANDOM_SEED,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "metrics": {
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "average_precision_pr_auc": float(avg_precision),
            "roc_auc": float(roc_auc),
        },
    }
    joblib.dump(artifact_bundle, model_path)

    # Build human-readable evaluation report
    tn, fp, fn, tp = cm.ravel()
    report_lines = [
        "====================================================================",
        "TrustShield — Digital Fraud Intelligence",
        "Synthetic Bitcoin Transaction Fraud Detection — Model Evaluation",
        "====================================================================",
        f"Evaluation Timestamp (UTC) : {artifact_bundle['trained_at_utc']}",
        f"Dataset Source             : {data_path.name}",
        f"Total Samples              : {len(df):,}",
        f"Train / Test Split         : {len(X_train):,} / {len(X_test):,} (Stratified, test_size={TEST_SIZE})",
        f"Model                      : RandomForestClassifier (n_estimators=250, random_state={RANDOM_SEED})",
        "",
        "--- Core Fraud Class (1) Metrics ---",
        f"Precision                  : {precision:.4f}",
        f"Recall                     : {recall:.4f}",
        f"F1-Score                   : {f1:.4f}",
        f"Average Precision (PR-AUC) : {avg_precision:.4f}",
        f"ROC-AUC                    : {roc_auc:.4f}",
        "",
        "--- Confusion Matrix (Test Set) ---",
        f"True Negatives  (Legit -> Legit) : {tn}",
        f"False Positives (Legit -> Fraud) : {fp}",
        f"False Negatives (Fraud -> Legit) : {fn}",
        f"True Positives  (Fraud -> Fraud) : {tp}",
        "",
        "Matrix Grid [[TN, FP], [FN, TP]]:",
        f"[[{tn}, {fp}],",
        f" [{fn}, {tp}]]",
        "",
        "--- Detailed Classification Report ---",
        cls_report.strip(),
        "",
        "--- Feature Importances ---",
    ]
    for feat_name, imp_val in importances.items():
        report_lines.append(f"{feat_name:<30} : {imp_val:.4f}")
    report_lines.append("====================================================================")

    report_text = "\n".join(report_lines) + "\n"
    results_path.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"[TrustShield] Saved trained model to : {model_path}")
    print(f"[TrustShield] Saved metrics report to: {results_path}")


if __name__ == "__main__":
    main()