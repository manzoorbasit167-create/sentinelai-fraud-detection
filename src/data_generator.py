"""Reproducible financial transaction dataset generator for Fraud Detection.

Generates 20,000 realistic payment card transactions with realistic class
imbalance (~2.7% fraud) and overlapping behavioral patterns across legitimate
and fraudulent activity so models are rigorously benchmarked.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_PATH, MERCHANT_CATEGORIES, RANDOM_STATE


def generate_transactions_dataset(
    n_samples: int = 20000,
    seed: int = RANDOM_STATE,
    output_path: Path | None = DATA_PATH,
) -> pd.DataFrame:
    """Generate a synthetic, domain-grounded payment fraud dataset."""
    rng = np.random.default_rng(seed)

    # Customer baseline spend (log-normal distribution centered ~$65)
    customer_avg = np.clip(rng.lognormal(mean=4.1, sigma=0.55, size=n_samples), 12.0, 1200.0)
    account_age = rng.integers(15, 3200, size=n_samples)

    # Normal transaction behaviors
    tx_count_24h = rng.poisson(lam=2.1, size=n_samples) + 1
    hour_probs = np.array([
        0.012, 0.008, 0.006, 0.006, 0.008, 0.014,
        0.025, 0.042, 0.056, 0.064, 0.068, 0.072,
        0.075, 0.070, 0.068, 0.066, 0.064, 0.066,
        0.064, 0.056, 0.044, 0.032, 0.022, 0.016,
    ])
    hour_probs = hour_probs / hour_probs.sum()
    transaction_hour = rng.choice(np.arange(24), size=n_samples, p=hour_probs)

    merchant_probs = np.array([0.26, 0.22, 0.16, 0.14, 0.10, 0.07, 0.05])
    merchant_category = rng.choice(MERCHANT_CATEGORIES, size=n_samples, p=merchant_probs)

    is_international = rng.binomial(1, p=0.07, size=n_samples)
    is_card_present = rng.binomial(1, p=0.68, size=n_samples)

    # Distance depends on domestic vs international
    distance_from_home = np.where(
        is_international == 1,
        rng.gamma(shape=2.5, scale=950.0, size=n_samples) + 150.0,
        rng.exponential(scale=18.0, size=n_samples),
    )

    # Device trust score for normal transactions (generally high, with occasional noise)
    device_trust_score = np.clip(rng.normal(loc=84.0, scale=11.0, size=n_samples), 20.0, 100.0)

    # Amount multiplier around customer's average spend
    spend_multiplier = rng.lognormal(mean=-0.05, sigma=0.52, size=n_samples)
    transaction_amount = np.clip(customer_avg * spend_multiplier, 2.0, 6500.0)

    # Add realistic legitimate edge cases (e.g., holiday electronics / travel)
    big_legit_mask = rng.random(n_samples) < 0.04
    transaction_amount[big_legit_mask] *= rng.uniform(2.0, 4.5, size=big_legit_mask.sum())

    # Compute latent fraud log-odds from realistic risk drivers + irreducible noise
    amount_ratio = transaction_amount / np.maximum(customer_avg, 1.0)
    odd_hour = ((transaction_hour <= 4) | (transaction_hour >= 23)).astype(float)
    merchant_risk_map = {
        "grocery": -0.7,
        "utilities": -0.6,
        "dining": -0.3,
        "electronics": 0.45,
        "travel": 0.35,
        "luxury_retail": 0.85,
        "crypto_gaming": 1.35,
    }
    merchant_risk = np.array([merchant_risk_map[m] for m in merchant_category])

    logit = (
        -5.15
        + 0.42 * np.log1p(amount_ratio)
        + 0.24 * np.maximum(tx_count_24h - 3, 0)
        + 0.00055 * np.minimum(distance_from_home, 5000.0)
        + 0.85 * is_international
        - 1.05 * is_card_present
        - 0.052 * (device_trust_score - 65.0)
        + 0.95 * odd_hour
        + 0.85 * (account_age < 90).astype(float)
        + merchant_risk
        + rng.normal(0.0, 0.85, size=n_samples)  # realistic behavioral ambiguity
    )

    fraud_prob = 1.0 / (1.0 + np.exp(-logit))
    is_fraud = rng.binomial(1, p=fraud_prob)

    # Inject a small fraction (~0.8%) of sharp Account-Takeover / Velocity-Burst frauds
    # to reflect coordinated fraud rings while maintaining realistic overlap
    ring_idx = rng.choice(n_samples, size=int(n_samples * 0.009), replace=False)
    is_fraud[ring_idx] = 1
    half = len(ring_idx) // 2
    ato_idx = ring_idx[:half]
    burst_idx = ring_idx[half:]

    # Archetype A: Account Takeover (large online cross-border spend, low device trust)
    transaction_amount[ato_idx] = customer_avg[ato_idx] * rng.uniform(4.0, 14.0, size=len(ato_idx))
    is_card_present[ato_idx] = 0
    is_international[ato_idx] = rng.binomial(1, 0.78, size=len(ato_idx))
    distance_from_home[ato_idx] = rng.uniform(600.0, 6500.0, size=len(ato_idx))
    device_trust_score[ato_idx] = np.clip(rng.normal(24.0, 12.0, size=len(ato_idx)), 2.0, 68.0)
    transaction_hour[ato_idx] = rng.choice([0, 1, 2, 3, 4, 23], size=len(ato_idx))
    merchant_category[ato_idx] = rng.choice(
        ["electronics", "luxury_retail", "crypto_gaming", "travel"], size=len(ato_idx)
    )

    # Archetype B: Card Testing / Velocity Burst (many rapid online transactions)
    tx_count_24h[burst_idx] = rng.integers(7, 22, size=len(burst_idx))
    is_card_present[burst_idx] = 0
    device_trust_score[burst_idx] = np.clip(rng.normal(35.0, 15.0, size=len(burst_idx)), 4.0, 75.0)
    transaction_amount[burst_idx] = np.clip(
        customer_avg[burst_idx] * rng.uniform(1.6, 6.5, size=len(burst_idx)), 15.0, 4500.0
    )

    amount_to_avg_ratio = np.round(transaction_amount / np.maximum(customer_avg, 1.0), 2)

    df = pd.DataFrame(
        {
            "transaction_amount": np.round(transaction_amount, 2),
            "customer_avg_amount": np.round(customer_avg, 2),
            "amount_to_avg_ratio": amount_to_avg_ratio,
            "transaction_hour": transaction_hour.astype(int),
            "tx_count_24h": tx_count_24h.astype(int),
            "distance_from_home_km": np.round(distance_from_home, 1),
            "account_age_days": account_age.astype(int),
            "is_international": is_international.astype(int),
            "is_card_present": is_card_present.astype(int),
            "device_trust_score": np.round(device_trust_score, 1),
            "merchant_category": merchant_category,
            "is_fraud": is_fraud.astype(int),
        }
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    generated = generate_transactions_dataset()
    fraud_rate = generated["is_fraud"].mean()
    print(
        f"Generated {len(generated):,} transactions -> {DATA_PATH} "
        f"(Fraud count: {int(generated['is_fraud'].sum()):,}, {fraud_rate:.2%})"
    )
