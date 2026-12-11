
from pathlib import Path

import torch
from torch_geometric.datasets import EllipticBitcoinDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score


data_path = Path(__file__).resolve().parents[2] / "data" / "raw" / "elliptic"


def load_data():
    dataset = EllipticBitcoinDataset(root=str(data_path))
    return dataset[0]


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
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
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


if __name__ == "__main__":
    main()
