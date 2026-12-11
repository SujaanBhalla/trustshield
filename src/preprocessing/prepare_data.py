
from pathlib import Path
import torch
from torch_geometric.datasets import EllipticBitcoinDataset


data_path = Path(__file__).resolve().parents[2] / "data" / "raw" / "elliptic"

labels = {
    0: "Licit",
    1: "Illicit",
    2: "Unknown"
}


def load_data():
    dataset = EllipticBitcoinDataset(root=str(data_path))
    return dataset[0]


def show_labels(y, title):
    counts = torch.bincount(y.long(), minlength=3)

    print(f"\n{title}")
    for i, name in labels.items():
        print(f"{name}: {counts[i].item():,}")


def main():
    data = load_data()

    print("\n--- TrustShield ---")
    print("Dataset loaded successfully!")

    print(f"\nTotal transactions: {data.num_nodes:,}")
    print(f"Total connections: {data.num_edges:,}")
    print(f"Features per transaction: {data.num_node_features}")

    show_labels(data.y, "All transactions")
    show_labels(data.y[data.train_mask], "Training data")
    show_labels(data.y[data.test_mask], "Testing data")

    print("\n--- Data details ---")
    print("Feature type:", data.x.dtype)
    print("Edge type:", data.edge_index.dtype)
    print("Training nodes:", data.train_mask.sum().item())
    print("Testing nodes:", data.test_mask.sum().item())


if __name__ == "__main__":
    main()
