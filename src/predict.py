"""Single-transaction and batch inference utilities with Explainable AI output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import MODEL_METADATA_PATH, MODEL_PATH, SAMPLE_PROFILES
from src.explain import classify_decision_tier, explain_transaction_risk
from src.preprocess import prepare_inference_dataframe


def load_trained_artifacts(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> tuple[Any, dict]:
    """Load the saved sklearn pipeline and its threshold metadata."""
    pipeline = joblib.load(model_path)
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        metadata = {"best_model": "Unknown", "optimal_threshold": 0.50, "challenge_threshold": 0.25}
    return pipeline, metadata


def predict_transaction(
    record: dict[str, Any],
    pipeline: Any | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Score a single payment transaction and return decision + XAI reason codes."""
    if pipeline is None:
        pipeline, metadata = load_trained_artifacts()
    else:
        _, metadata = load_trained_artifacts() if MODEL_METADATA_PATH.exists() else (None, {})

    active_threshold = (
        float(threshold)
        if threshold is not None
        else float(metadata.get("optimal_threshold", 0.50))
    )
    challenge_threshold = float(metadata.get("challenge_threshold", 0.25))

    enriched = dict(record)
    if "amount_to_avg_ratio" not in enriched:
        avg = max(float(enriched.get("customer_avg_amount", 1.0)), 1.0)
        enriched["amount_to_avg_ratio"] = round(float(enriched["transaction_amount"]) / avg, 2)

    X = prepare_inference_dataframe([enriched])
    fraud_prob = float(pipeline.predict_proba(X)[0, 1])
    is_fraud = int(fraud_prob >= active_threshold)
    decision_tier, risk_level = classify_decision_tier(
        fraud_prob,
        block_threshold=active_threshold,
        challenge_threshold=challenge_threshold,
    )
    reasons = explain_transaction_risk(enriched)

    return {
        "fraud_probability": round(fraud_prob, 4),
        "predicted_fraud": is_fraud,
        "prediction_label": "Fraudulent" if is_fraud == 1 else "Legitimate",
        "decision_tier": decision_tier,
        "risk_level": risk_level,
        "threshold_used": round(active_threshold, 2),
        "risk_reasons": reasons,
    }


def predict_batch(
    df: pd.DataFrame,
    pipeline: Any | None = None,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Score a DataFrame of transactions and append probabilities, decisions, and top reasons."""
    if pipeline is None:
        pipeline, metadata = load_trained_artifacts()
    else:
        _, metadata = load_trained_artifacts() if MODEL_METADATA_PATH.exists() else (None, {})

    active_threshold = (
        float(threshold)
        if threshold is not None
        else float(metadata.get("optimal_threshold", 0.50))
    )
    challenge_threshold = float(metadata.get("challenge_threshold", 0.25))

    X = prepare_inference_dataframe(df)
    probs = pipeline.predict_proba(X)[:, 1]
    preds = (probs >= active_threshold).astype(int)

    tiers = []
    risk_levels = []
    top_reasons = []
    for idx, prob in enumerate(probs):
        tier, level = classify_decision_tier(
            float(prob),
            block_threshold=active_threshold,
            challenge_threshold=challenge_threshold,
        )
        tiers.append(tier)
        risk_levels.append(level)
        row_dict = X.iloc[idx].to_dict()
        factors = explain_transaction_risk(row_dict, top_k=2)
        top_reasons.append("; ".join(f["factor"] for f in factors))

    result = df.copy()
    result["fraud_probability"] = probs.round(4)
    result["predicted_fraud"] = preds
    result["decision_tier"] = tiers
    result["risk_level"] = risk_levels
    result["top_risk_reasons"] = top_reasons
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Score transactions with the Fraud Detection ML model.")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run built-in sample transaction profiles and print predictions.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional custom decision threshold (defaults to trained optimal threshold).",
    )
    args = parser.parse_args()

    pipeline, metadata = load_trained_artifacts()
    print(f"Loaded model: {metadata.get('best_model')} (optimal threshold={metadata.get('optimal_threshold')})")

    if args.sample:
        for name, profile in SAMPLE_PROFILES.items():
            res = predict_transaction(profile, pipeline=pipeline, threshold=args.threshold)
            print(f"\n--- {name} ---")
            print(
                f"Fraud Probability: {res['fraud_probability']:.2%} | "
                f"Decision: {res['decision_tier']} ({res['risk_level']})"
            )
            for reason in res["risk_reasons"]:
                print(f"  * [{reason['severity']}] {reason['factor']}: {reason['detail']}")
        return

    print("\nEnter transaction details for real-time fraud scoring:")
    record = {
        "transaction_amount": float(input("Transaction Amount ($): ")),
        "customer_avg_amount": float(input("Customer Avg Spend ($): ")),
        "transaction_hour": int(input("Transaction Hour (0-23): ")),
        "tx_count_24h": int(input("Transactions in Past 24h: ")),
        "distance_from_home_km": float(input("Distance From Home (km): ")),
        "account_age_days": int(input("Account Age (days): ")),
        "is_international": int(input("International? (1=Yes, 0=No): ")),
        "is_card_present": int(input("Card Present? (1=Yes, 0=Online): ")),
        "device_trust_score": float(input("Device Trust Score (0-100): ")),
        "merchant_category": input("Merchant Category (grocery/dining/utilities/electronics/travel/luxury_retail/crypto_gaming): ").strip(),
    }
    res = predict_transaction(record, pipeline=pipeline, threshold=args.threshold)
    print(
        f"\nResult -> {res['decision_tier']} | Fraud Probability: {res['fraud_probability']:.2%} "
        f"| Risk Level: {res['risk_level']}"
    )
    for reason in res["risk_reasons"]:
        print(f"  * [{reason['severity']}] {reason['factor']}: {reason['detail']}")


if __name__ == "__main__":
    main()
