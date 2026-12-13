"""Synthetic-demo pipeline for the TrustShield dashboard.

The Synthetic Demo mode has to run on a machine that has none of the restricted
Elliptic artifacts: on Streamlit Community Cloud there is no dataset, no saved
model and no score cache. Rather than shipping a second, simplified mock, this
module rebuilds the demo from the training scripts' own code:

* ``generate_synthetic_data.build_synthetic_dataset`` generates the dataset with
  the committed seed (42) and record count (10,000),
* ``train_synthetic_model.train_synthetic_model`` applies the same feature
  engineering, the same stratified 80/20 split and the same Random Forest
  configuration that produced ``models/synthetic_random_forest.joblib``,
* ``train_synthetic_model.evaluate_model`` produces the metrics, confusion
  matrix and feature importances the dashboard displays.

So there is exactly one synthetic pipeline. When the saved artifacts exist they
are used (fast, and byte-identical to what the training script wrote); when they
do not, the identical pipeline runs in memory. The app wraps this in
``st.cache_resource`` so the work happens once per server process, not per
rerun.

No Streamlit import here, so this can be exercised from a plain Python process:

    .venv\\Scripts\\python.exe -m dashboard.synthetic
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # `src` is a package at the project root
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402 - after the sys.path bootstrap above

from src.training.generate_synthetic_data import build_synthetic_dataset  # noqa: E402
from src.training.train_synthetic_model import (  # noqa: E402
    evaluate_model,
    split_features,
    train_synthetic_model,
)

MODEL_PATH = ROOT / "models" / "synthetic_random_forest.joblib"
DATA_PATH = ROOT / "data" / "processed" / "synthetic_bitcoin_transactions.csv"


def artifacts_present() -> dict[str, bool]:
    """Which synthetic artifacts are on disk (both are gitignored)."""
    return {"dataset": DATA_PATH.exists(), "model": MODEL_PATH.exists()}


def evaluate_bundle(bundle: dict, frame: pd.DataFrame) -> dict:
    """Evaluate a fitted synthetic model on the committed held-out split."""
    _, X_test, _, y_test = split_features(frame, bundle["random_seed"])
    evaluation = evaluate_model(bundle["model"], X_test, y_test)
    target = frame[bundle["target_column"]].astype(int)

    return {
        "bundle": bundle,
        "metrics": evaluation["metrics"],
        "confusion_matrix": evaluation["confusion_matrix"],
        "importance": pd.DataFrame(
            {
                "feature": bundle["feature_columns"],
                "importance": bundle["model"].feature_importances_,
            }
        ).sort_values("importance", ascending=False),
        "total_rows": int(len(frame)),
        "fraud_rows": int((target == 1).sum()),
        "legit_rows": int((target == 0).sum()),
        "test_rows": int(len(y_test)),
    }


def load_from_disk() -> dict:
    """Load the artifacts written by ``src.training.train_synthetic_model``."""
    import joblib

    bundle = joblib.load(MODEL_PATH)
    result = evaluate_bundle(bundle, pd.read_csv(DATA_PATH))
    result["source"] = "disk"
    return result


def build_in_memory() -> dict:
    """Generate the dataset and train the model with the scripts' own code."""
    frame = build_synthetic_dataset()
    trained = train_synthetic_model(frame)
    result = evaluate_bundle(trained["bundle"], frame)
    result["source"] = "generated"
    return result


def load_or_build() -> dict:
    """Saved artifacts when present, deterministic regeneration otherwise."""
    if all(artifacts_present().values()):
        return load_from_disk()
    return build_in_memory()


def main() -> None:
    """Report what the demo would show, for use outside Streamlit."""
    result = load_or_build()
    metrics = result["metrics"]
    print(f"Synthetic demo source : {result['source']}")
    print(f"Rows                  : {result['total_rows']:,} "
          f"({result['fraud_rows']:,} fraudulent, {result['legit_rows']:,} legitimate)")
    print(f"Held-out test rows    : {result['test_rows']:,}")
    for key in ("precision", "recall", "f1_score",
                "average_precision_pr_auc", "roc_auc", "accuracy"):
        print(f"{key:<22}: {metrics[key]:.4f}")
    print(f"Confusion matrix      : {result['confusion_matrix'].tolist()}")
    print("Top features          : "
          + ", ".join(result["importance"]["feature"].head(5)))


if __name__ == "__main__":
    main()
