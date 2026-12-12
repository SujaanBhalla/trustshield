from pathlib import Path

import joblib
import torch
from torch_geometric.datasets import EllipticBitcoinDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


ROOT = Path(__file__).resolve().parents[2]
data_path = ROOT / "data" / "raw" / "elliptic"
MODEL_PATH = ROOT / "models" / "random_forest.joblib"
IMPORTANCE_PATH = ROOT / "models" / "rf_feature_importance.csv"
RESULTS_PATH = ROOT / "results" / "baseline_results.txt"

SEED = 42
N_ESTIMATORS = 100


def load_data():
    dataset = EllipticBitcoinDataset(root=str(data_path))
    return dataset[0]


def save_model(model, model_path=MODEL_PATH, importance_path=IMPORTANCE_PATH):
    """Persist the fitted forest with joblib plus its feature importances."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    importance_path.parent.mkdir(parents=True, exist_ok=True)
    with open(importance_path, "w", encoding="utf-8", newline="") as handle:
        handle.write("feature,importance\n")
        for index, value in enumerate(model.feature_importances_):
            # PyG drops the time_step column, so column i corresponds to f{i+1}.
            handle.write(f"f{index + 1},{value:.8f}\n")

    return model_path


def format_report(y_test, predictions, fraud_scores, num_features):
    """Plain-text report the dashboard reads for stored metrics."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, pos_label=1, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()

    return "\n".join(
        [
            "TrustShield - Random Forest Baseline",
            "",
            "Dataset: Elliptic Bitcoin",
            "Model: Random Forest",
            f"Features: {num_features}",
            "",
            f"Fraud Precision: {precision:.4f}",
            f"Fraud Recall: {recall:.4f}",
            f"Fraud F1 Score: {f1:.4f}",
            f"Average Precision: {average_precision_score(y_test, fraud_scores):.4f}",
            f"Accuracy: {accuracy_score(y_test, predictions):.4f}",
            "",
            f"True Negatives: {tn}",
            f"False Positives: {fp}",
            f"False Negatives: {fn}",
            f"True Positives: {tp}",
        ]
    )



def main():
    data = load_data()

    x = data.x.numpy()
    y = data.y.numpy()

    train_mask = data.train_mask.numpy()
    test_mask = data.test_mask.numpy()

    # Keep only the two known transaction classes
    train_mask = train_mask & (y != 2)
    test_mask = test_mask & (y != 2)

    x_train = x[train_mask]
    y_train = y[train_mask]

    x_test = x[test_mask]
    y_test = y[test_mask]

    print("Training Random Forest...")

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    )

    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    fraud_scores = model.predict_proba(x_test)[:, 1]

    print("\n--- TrustShield Baseline Results ---")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Licit", "Illicit"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    print(
        "Fraud Average Precision:",
        round(average_precision_score(y_test, fraud_scores), 4)
    )


    report = format_report(y_test, predictions, fraud_scores, x_train.shape[1])
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(report + "\n", encoding="utf-8")

    saved_model_path = save_model(model)
    print(f"\nModel saved to: {saved_model_path}")
    print(f"Feature importances saved to: {IMPORTANCE_PATH}")
    print(f"Results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
