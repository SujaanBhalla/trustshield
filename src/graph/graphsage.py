"""GraphSAGE for illicit Bitcoin transaction detection (Elliptic dataset).

Transductive evaluation setup
-----------------------------
* One single graph holds all 203,769 transactions (nodes) and all payment
  edges. Nothing is removed before training, so message passing always sees
  the same neighbourhoods it would see at prediction time.
* The official time-based masks shipped with the dataset are used unchanged:
  ``train_mask`` covers time steps 1-34, ``test_mask`` covers time steps
  35-49. Both are intersected with the known labels (0 = licit, 1 = illicit);
  the 157,205 unknown-label transactions (label 2) are never used as
  supervision and are never scored.
* The 165 input features are the anonymised, already scaled local/aggregated
  transaction features; the time step is not one of them, so the model never
  receives time as an input.
* Message passing is transductive: the *features* of test and unknown nodes
  are inputs to the forward pass (this is the standard Elliptic benchmark
  protocol), but their *labels* are never used. This measures how well the
  model separates future labelled transactions inside a graph it has seen,
  not inductive generalisation to an unseen graph.
* No test label influences training: the epoch budget is fixed (no early
  stopping on test), class weights come from training labels only, and the
  decision threshold is a fixed 0.5 (no threshold tuning).

Run:  .venv\\Scripts\\python.exe -m src.graph.graphsage
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch_geometric.datasets import EllipticBitcoinDataset
from torch_geometric.nn import SAGEConv

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "elliptic"
MODEL_PATH = ROOT / "models" / "graphsage.pt"
RESULTS_PATH = ROOT / "results" / "graphsage_results.txt"

# Elliptic label encoding
LICIT = 0
ILLICIT = 1
UNKNOWN = 2
NUM_CLASSES = 2

# Training hyperparameters (one place to change them)
SEED = 42
HIDDEN_CHANNELS = 64
DROPOUT = 0.5
LEARNING_RATE = 0.01
WEIGHT_DECAY = 5e-4
EPOCHS = 200
DECISION_THRESHOLD = 0.5
LOG_EVERY = 20


class GraphSAGE(torch.nn.Module):
    """Two SAGEConv layers: 165 -> hidden -> 2 classes."""

    def __init__(self, in_channels, hidden_channels, num_classes, dropout):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, num_classes)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


def load_data():
    """Load the Elliptic graph and build supervised train/test masks."""
    dataset = EllipticBitcoinDataset(root=str(DATA_PATH))
    data = dataset[0]

    known = data.y != UNKNOWN
    train_mask = data.train_mask & known
    test_mask = data.test_mask & known

    return data, train_mask, test_mask


def compute_class_weights(y_train):
    """Inverse-frequency weights, computed from training labels only."""
    counts = torch.bincount(y_train, minlength=NUM_CLASSES).float()
    return counts.sum() / (NUM_CLASSES * counts.clamp(min=1.0))


def evaluate(model, x, edge_index, y, test_mask):
    """Score the test nodes once, with a fixed 0.5 threshold."""
    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index)
        illicit_probability = F.softmax(logits, dim=1)[:, ILLICIT]

    y_true = y[test_mask].cpu().numpy()
    y_prob = illicit_probability[test_mask].cpu().numpy()
    y_pred = (y_prob >= DECISION_THRESHOLD).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, pos_label=ILLICIT, average="binary", zero_division=0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "average_precision": average_precision_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[LICIT, ILLICIT]),
        "num_test": int(test_mask.sum()),
        "num_test_illicit": int((y_true == ILLICIT).sum()),
    }


def format_report(metrics):
    """Build the plain-text report saved next to the baseline results."""
    cm = metrics["confusion_matrix"]
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]

    return "\n".join(
        [
            "TrustShield - GraphSAGE",
            "",
            "Dataset: Elliptic Bitcoin (official time-based masks)",
            "Model: GraphSAGE (2 x SAGEConv)",
            f"Features: 165 | Hidden: {HIDDEN_CHANNELS} | Dropout: {DROPOUT}",
            f"Epochs: {EPOCHS} | Learning rate: {LEARNING_RATE} | Threshold: {DECISION_THRESHOLD}",
            f"Test transactions: {metrics['num_test']:,} ({metrics['num_test_illicit']:,} illicit)",
            "",
            f"Fraud Precision: {metrics['precision']:.4f}",
            f"Fraud Recall: {metrics['recall']:.4f}",
            f"Fraud F1 Score: {metrics['f1']:.4f}",
            f"Average Precision: {metrics['average_precision']:.4f}",
            f"Accuracy: {metrics['accuracy']:.4f}",
            "",
            f"True Negatives: {tn}",
            f"False Positives: {fp}",
            f"False Negatives: {fn}",
            f"True Positives: {tp}",
        ]
    )


def save_model(model, class_weights, metrics):
    """Save weights plus the config needed to rebuild the model."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_channels": model.conv1.in_channels,
            "hidden_channels": HIDDEN_CHANNELS,
            "num_classes": NUM_CLASSES,
            "dropout": DROPOUT,
            "decision_threshold": DECISION_THRESHOLD,
            "class_weights": class_weights.cpu(),
            "test_metrics": {
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "f1": float(metrics["f1"]),
                "average_precision": float(metrics["average_precision"]),
                "accuracy": float(metrics["accuracy"]),
            },
        },
        MODEL_PATH,
    )


def load_model(path=MODEL_PATH):
    """Rebuild a trained GraphSAGE from a checkpoint written by save_model."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = GraphSAGE(
        checkpoint["in_channels"],
        checkpoint["hidden_channels"],
        checkpoint["num_classes"],
        checkpoint["dropout"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data, train_mask, test_mask = load_data()
    data = data.to(device)
    x, edge_index, y = data.x, data.edge_index, data.y

    y_train = y[train_mask]
    class_weights = compute_class_weights(y_train).to(device)

    print(f"Device: {device}")
    print(f"Nodes: {data.num_nodes:,} | Edges: {data.num_edges:,}")
    print(f"Train nodes: {int(train_mask.sum()):,} | Test nodes: {int(test_mask.sum()):,}")
    print(f"Train class counts (licit/illicit): {torch.bincount(y_train, minlength=2).tolist()}")
    print(f"Class weights (licit/illicit): {[round(w, 4) for w in class_weights.tolist()]}")

    model = GraphSAGE(data.num_node_features, HIDDEN_CHANNELS, NUM_CLASSES, DROPOUT).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    print(f"\nTraining GraphSAGE for {EPOCHS} epochs...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x, edge_index)
        loss = F.cross_entropy(logits[train_mask], y_train, weight=class_weights)
        loss.backward()
        optimizer.step()

        if epoch % LOG_EVERY == 0 or epoch == 1:
            print(f"Epoch {epoch:3d} | train loss {loss.item():.4f}")

    metrics = evaluate(model, x, edge_index, y, test_mask)
    report = format_report(metrics)
    print("\n" + report)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(report + "\n", encoding="utf-8")

    save_model(model, class_weights, metrics)
    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
