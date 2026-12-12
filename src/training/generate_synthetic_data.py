"""
TrustShield — Digital Fraud Intelligence
Synthetic Bitcoin Transaction Dataset Generator

Save to: trustshield/src/training/generate_synthetic_data.py
Outputs: trustshield/data/processed/synthetic_bitcoin_transactions.csv
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd


RANDOM_SEED = 42
TOTAL_RECORDS = 10_000
TARGET_FRAUD_RATE = 0.125  # 12.5% (within target 10-15% window)


def resolve_project_root() -> Path:
    """Resolve the trustshield/ project root regardless of current working directory."""
    current_file = Path(__file__).resolve()
    # Expected layout: trustshield/src/training/generate_synthetic_data.py
    if current_file.parent.name == "training" and current_file.parent.parent.name == "src":
        return current_file.parent.parent.parent
    return Path.cwd()


def generate_timestamps(
    rng: np.random.Generator,
    n_samples: int,
    is_fraud: np.ndarray,
) -> list[str]:
    """
    Generate realistic UTC ISO-8601 timestamps over a 90-day window.
    Legitimate traffic peaks during standard UTC business/evening hours;
    fraudulent bursts skew slightly toward off-peak overnight hours with heavy overlap.
    """
    start_dt = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    days_offset = rng.integers(0, 90, size=n_samples)

    # Hourly weights (24 hours)
    legit_hour_weights = np.array([
        0.020, 0.015, 0.015, 0.015, 0.020, 0.025,
        0.035, 0.045, 0.055, 0.060, 0.060, 0.055,
        0.055, 0.060, 0.065, 0.065, 0.060, 0.055,
        0.050, 0.045, 0.040, 0.035, 0.030, 0.025,
    ])
    legit_hour_weights /= legit_hour_weights.sum()

    fraud_hour_weights = np.array([
        0.065, 0.070, 0.075, 0.070, 0.060, 0.045,
        0.035, 0.030, 0.030, 0.030, 0.030, 0.035,
        0.035, 0.035, 0.035, 0.035, 0.035, 0.035,
        0.035, 0.035, 0.035, 0.040, 0.045, 0.055,
    ])
    fraud_hour_weights /= fraud_hour_weights.sum()

    hours = np.empty(n_samples, dtype=int)
    legit_mask = is_fraud == 0
    fraud_mask = is_fraud == 1

    hours[legit_mask] = rng.choice(24, size=legit_mask.sum(), p=legit_hour_weights)
    hours[fraud_mask] = rng.choice(24, size=fraud_mask.sum(), p=fraud_hour_weights)

    minutes = rng.integers(0, 60, size=n_samples)
    seconds = rng.integers(0, 60, size=n_samples)

    timestamps = [
        (
            start_dt
            + timedelta(
                days=int(d),
                hours=int(h),
                minutes=int(m),
                seconds=int(s),
            )
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        for d, h, m, s in zip(days_offset, hours, minutes, seconds)
    ]
    return timestamps


def generate_legitimate_scenarios(
    rng: np.random.Generator,
    n_legit: int,
) -> dict[str, np.ndarray]:
    """
    Simulate 4 distinct legitimate Bitcoin behavioral archetypes:
      1. Retail / Standard User (68%): routine amounts, low risk, stable cadence.
      2. Active Merchant / Payment Processor (15%): frequent small-to-medium tx, higher degree.
      3. High-Frequency Algo / Arbitrage Trader (10%): elevated velocity & frequency, low risk.
      4. Institutional / Legitimate Whale (7%): large transfer amounts & amount deviations,
         intentionally overlapping with fraud amount profiles to prevent trivial splits.
    """
    archetypes = rng.choice(
        ["retail", "merchant", "trader", "whale"],
        size=n_legit,
        p=[0.68, 0.15, 0.10, 0.07],
    )

    tx_amount = np.zeros(n_legit)
    tx_freq = np.zeros(n_legit)
    sender_risk = np.zeros(n_legit)
    receiver_risk = np.zeros(n_legit)
    counterparties = np.zeros(n_legit)
    avg_amount = np.zeros(n_legit)
    velocity = np.zeros(n_legit)
    net_degree = np.zeros(n_legit)

    for idx, kind in enumerate(archetypes):
        if kind == "retail":
            amt = rng.lognormal(mean=-1.2, sigma=0.95)  # ~0.05 to 1.8 BTC
            avg_amt = amt * rng.uniform(0.75, 1.35)
            freq = rng.poisson(lam=3.5) + 1
            s_risk = rng.beta(a=1.6, b=8.5)
            r_risk = rng.beta(a=1.5, b=8.8)
            cp = rng.poisson(lam=4.0) + 1
            vel = rng.gamma(shape=1.8, scale=0.6)
            deg = cp + rng.poisson(lam=3.0)

        elif kind == "merchant":
            amt = rng.lognormal(mean=-0.6, sigma=0.75)  # ~0.15 to 2.5 BTC
            avg_amt = amt * rng.uniform(0.80, 1.25)
            freq = rng.poisson(lam=16.0) + 5
            s_risk = rng.beta(a=2.0, b=7.0)
            r_risk = rng.beta(a=2.2, b=6.8)
            cp = rng.poisson(lam=18.0) + 4
            vel = rng.gamma(shape=3.0, scale=1.2)
            deg = cp + rng.poisson(lam=12.0)

        elif kind == "trader":
            # Hard-negative overlap: high velocity & frequency, low intrinsic risk
            amt = rng.lognormal(mean=0.15, sigma=0.85)
            avg_amt = amt * rng.uniform(0.70, 1.45)
            freq = rng.poisson(lam=28.0) + 8
            s_risk = rng.beta(a=2.3, b=6.5)
            r_risk = rng.beta(a=2.4, b=6.2)
            cp = rng.poisson(lam=12.0) + 3
            vel = rng.gamma(shape=4.2, scale=1.6)
            deg = cp + rng.poisson(lam=10.0)

        else:  # "whale" — Hard-negative overlap: huge amounts, low risk scores
            amt = rng.lognormal(mean=2.35, sigma=0.65)  # ~4 to 35+ BTC
            avg_amt = amt * rng.uniform(0.35, 1.15)
            freq = rng.poisson(lam=4.0) + 1
            s_risk = rng.beta(a=1.8, b=7.5)
            r_risk = rng.beta(a=1.9, b=7.2)
            cp = rng.poisson(lam=6.0) + 1
            vel = rng.gamma(shape=2.0, scale=0.9)
            deg = cp + rng.poisson(lam=6.0)

        tx_amount[idx] = amt
        tx_freq[idx] = freq
        sender_risk[idx] = s_risk
        receiver_risk[idx] = r_risk
        counterparties[idx] = cp
        avg_amount[idx] = avg_amt
        velocity[idx] = vel
        net_degree[idx] = deg

    return {
        "transaction_amount": tx_amount,
        "transaction_frequency": tx_freq,
        "sender_risk_score": sender_risk,
        "receiver_risk_score": receiver_risk,
        "unique_counterparty_count": counterparties,
        "average_transaction_amount": avg_amount,
        "transaction_velocity": velocity,
        "network_degree": net_degree,
    }


def generate_fraud_scenarios(
    rng: np.random.Generator,
    n_fraud: int,
) -> dict[str, np.ndarray]:
    """
    Simulate 5 distinct fraudulent Bitcoin behavioral scenarios:
      1. Large Illicit Exit / Theft Drain (22%): unusually large transfer + sharp deviation from historical avg.
      2. Rapid Structuring / Smurfing (24%): rapid repeated transactions just below alert thresholds + high velocity.
      3. Sanctioned / Darknet Counterparty Routing (22%): elevated sender & receiver risk combinations.
      4. Mixer / Peeling-Chain Obfuscation (18%): high network degree & unique counterparty fan-out.
      5. Stealth / Low-and-Slow Fraud (14%): subtle anomalies overlapping heavily with normal traffic.
    """
    scenarios = rng.choice(
        ["large_drain", "smurfing", "high_risk_pair", "mixer_fanout", "stealth"],
        size=n_fraud,
        p=[0.22, 0.24, 0.22, 0.18, 0.14],
    )

    tx_amount = np.zeros(n_fraud)
    tx_freq = np.zeros(n_fraud)
    sender_risk = np.zeros(n_fraud)
    receiver_risk = np.zeros(n_fraud)
    counterparties = np.zeros(n_fraud)
    avg_amount = np.zeros(n_fraud)
    velocity = np.zeros(n_fraud)
    net_degree = np.zeros(n_fraud)

    for idx, kind in enumerate(scenarios):
        if kind == "large_drain":
            avg_amt = rng.lognormal(mean=-0.5, sigma=0.70)
            amt = avg_amt * rng.uniform(4.5, 16.0)  # Sharp upward amount spike
            freq = rng.poisson(lam=6.0) + 1
            s_risk = rng.beta(a=4.5, b=3.0)
            r_risk = rng.beta(a=5.0, b=2.5)
            cp = rng.poisson(lam=7.0) + 2
            vel = rng.gamma(shape=3.5, scale=1.5)
            deg = cp + rng.poisson(lam=8.0)

        elif kind == "smurfing":
            amt = rng.lognormal(mean=0.25, sigma=0.55)
            avg_amt = amt * rng.uniform(0.85, 1.30)
            freq = rng.poisson(lam=36.0) + 14  # Rapid repeated transfers
            s_risk = rng.beta(a=4.0, b=3.5)
            r_risk = rng.beta(a=4.2, b=3.2)
            cp = rng.poisson(lam=16.0) + 5
            vel = rng.gamma(shape=6.0, scale=2.1)  # High burst velocity
            deg = cp + rng.poisson(lam=14.0)

        elif kind == "high_risk_pair":
            amt = rng.lognormal(mean=0.85, sigma=0.90)
            avg_amt = amt * rng.uniform(0.50, 1.60)
            freq = rng.poisson(lam=12.0) + 2
            s_risk = rng.beta(a=6.5, b=2.0)  # High sender risk
            r_risk = rng.beta(a=6.8, b=1.8)  # High receiver risk
            cp = rng.poisson(lam=11.0) + 2
            vel = rng.gamma(shape=3.8, scale=1.4)
            deg = cp + rng.poisson(lam=11.0)

        elif kind == "mixer_fanout":
            amt = rng.lognormal(mean=0.45, sigma=0.80)
            avg_amt = amt * rng.uniform(0.60, 1.50)
            freq = rng.poisson(lam=22.0) + 8
            s_risk = rng.beta(a=4.8, b=3.0)
            r_risk = rng.beta(a=4.5, b=3.2)
            cp = rng.poisson(lam=34.0) + 12  # Broad counterparty dispersion
            vel = rng.gamma(shape=4.8, scale=1.7)
            deg = cp + rng.poisson(lam=28.0)  # Dense graph connectivity

        else:  # "stealth" — Deliberate overlap with legitimate distribution
            amt = rng.lognormal(mean=-0.35, sigma=0.85)
            avg_amt = amt * rng.uniform(0.65, 1.55)
            freq = rng.poisson(lam=11.0) + 2
            s_risk = rng.beta(a=3.3, b=4.2)
            r_risk = rng.beta(a=3.5, b=4.0)
            cp = rng.poisson(lam=10.0) + 2
            vel = rng.gamma(shape=3.0, scale=1.1)
            deg = cp + rng.poisson(lam=8.0)

        tx_amount[idx] = amt
        tx_freq[idx] = freq
        sender_risk[idx] = s_risk
        receiver_risk[idx] = r_risk
        counterparties[idx] = cp
        avg_amount[idx] = avg_amt
        velocity[idx] = vel
        net_degree[idx] = deg

    return {
        "transaction_amount": tx_amount,
        "transaction_frequency": tx_freq,
        "sender_risk_score": sender_risk,
        "receiver_risk_score": receiver_risk,
        "unique_counterparty_count": counterparties,
        "average_transaction_amount": avg_amount,
        "transaction_velocity": velocity,
        "network_degree": net_degree,
    }


def compute_observable_suspicious_pattern_score(
    rng: np.random.Generator,
    df: pd.DataFrame,
) -> np.ndarray:
    """
    Compute a realistic heuristic graph/behavioral pattern score [0, 1] strictly from
    observable transaction attributes + stochastic sensor noise.
    Does NOT read `fraud_label` directly, preventing target leakage.
    """
    amount_ratio = np.clip(
        df["transaction_amount"] / np.maximum(df["average_transaction_amount"], 1e-4),
        0.0,
        15.0,
    ) / 15.0
    risk_interaction = df["sender_risk_score"] * df["receiver_risk_score"]
    norm_velocity = np.clip(df["transaction_velocity"] / 20.0, 0.0, 1.0)
    norm_degree = np.clip(df["network_degree"] / 85.0, 0.0, 1.0)
    norm_freq = np.clip(df["transaction_frequency"] / 60.0, 0.0, 1.0)

    raw_signal = (
        0.30 * risk_interaction
        + 0.22 * amount_ratio
        + 0.20 * norm_velocity
        + 0.16 * norm_degree
        + 0.12 * norm_freq
    )
    # Add realistic observation noise so heuristic score is informative, not deterministic
    noisy_signal = raw_signal + rng.normal(loc=0.0, scale=0.085, size=len(df))
    return np.round(np.clip(noisy_signal, 0.001, 0.999), 4)


def build_synthetic_dataset(
    n_records: int = TOTAL_RECORDS,
    fraud_rate: float = TARGET_FRAUD_RATE,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Construct, shuffle, format, and validate the synthetic Bitcoin dataset."""
    rng = np.random.default_rng(seed)

    n_fraud = int(round(n_records * fraud_rate))
    n_legit = n_records - n_fraud

    legit_data = generate_legitimate_scenarios(rng, n_legit)
    fraud_data = generate_fraud_scenarios(rng, n_fraud)

    combined: dict[str, np.ndarray] = {}
    for col in legit_data:
        combined[col] = np.concatenate([legit_data[col], fraud_data[col]])

    labels = np.concatenate([
        np.zeros(n_legit, dtype=np.int64),
        np.ones(n_fraud, dtype=np.int64),
    ])

    # Shuffle records reproducibly before assigning sequential IDs and timestamps
    perm = rng.permutation(n_records)
    for col in combined:
        combined[col] = combined[col][perm]
    labels = labels[perm]

    timestamps = generate_timestamps(rng, n_records, labels)
    tx_ids = [f"BTC_SYN_{idx:06d}" for idx in range(1, n_records + 1)]

    df = pd.DataFrame({
        "transaction_id": tx_ids,
        "transaction_amount": np.round(np.clip(combined["transaction_amount"], 0.0001, 250.0), 6),
        "transaction_frequency": np.clip(np.rint(combined["transaction_frequency"]), 1, 200).astype(np.int64),
        "sender_risk_score": np.round(np.clip(combined["sender_risk_score"], 0.001, 0.999), 4),
        "receiver_risk_score": np.round(np.clip(combined["receiver_risk_score"], 0.001, 0.999), 4),
        "transaction_time": timestamps,
        "unique_counterparty_count": np.clip(np.rint(combined["unique_counterparty_count"]), 1, 150).astype(np.int64),
        "average_transaction_amount": np.round(np.clip(combined["average_transaction_amount"], 0.0001, 250.0), 6),
        "transaction_velocity": np.round(np.clip(combined["transaction_velocity"], 0.01, 60.0), 4),
        "network_degree": np.clip(np.rint(combined["network_degree"]), 1, 250).astype(np.int64),
    })

    # Ensure network_degree is always >= unique_counterparty_count (graph consistency invariant)
    df["network_degree"] = np.maximum(df["network_degree"], df["unique_counterparty_count"]).astype(np.int64)

    # Add observable heuristic pattern score and final target label in exact column order
    df["suspicious_pattern_score"] = compute_observable_suspicious_pattern_score(rng, df)
    df["fraud_label"] = labels.astype(np.int64)

    expected_columns = [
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
    df = df[expected_columns]

    # Built-in integrity assertions
    assert len(df) == n_records, f"Expected {n_records} rows, got {len(df)}"
    assert df["transaction_id"].nunique() == n_records, "Duplicate transaction IDs detected"
    assert not df.isna().any().any(), "Missing values detected"

    return df


def main() -> None:
    project_root = resolve_project_root()
    output_path = project_root / "data" / "processed" / "synthetic_bitcoin_transactions.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = build_synthetic_dataset()
    df.to_csv(output_path, index=False)

    fraud_count = int(df["fraud_label"].sum())
    fraud_pct = (fraud_count / len(df)) * 100.0

    print("[TrustShield] Synthetic dataset generated successfully.")
    print(f"  Output Path : {output_path}")
    print(f"  Total Rows  : {len(df):,}")
    print(f"  Fraud Count : {fraud_count:,} ({fraud_pct:.2f}%)")
    print(f"  Legit Count : {len(df) - fraud_count:,} ({100.0 - fraud_pct:.2f}%)")


if __name__ == "__main__":
    main()