"""Explainable AI (XAI) risk reason generator and decision tier engine."""

from __future__ import annotations

from typing import Any


HIGH_RISK_MERCHANTS = {"crypto_gaming", "luxury_retail", "electronics", "travel"}


def classify_decision_tier(
    fraud_prob: float,
    block_threshold: float = 0.50,
    challenge_threshold: float = 0.25,
) -> tuple[str, str]:
    """Map fraud probability to an actionable banking decision and risk level."""
    effective_challenge = min(challenge_threshold, block_threshold * 0.6)
    if fraud_prob >= block_threshold:
        return "BLOCK & ALERT", "High Risk"
    if fraud_prob >= effective_challenge:
        return "CHALLENGE (OTP / 2FA)", "Medium Risk"
    return "APPROVE", "Low Risk"


def explain_transaction_risk(record: dict[str, Any], top_k: int = 4) -> list[dict[str, Any]]:
    """Generate human-readable risk drivers ordered by severity for a transaction."""
    reasons: list[tuple[float, str, str]] = []

    amount = float(record.get("transaction_amount", 0.0))
    avg_amount = max(float(record.get("customer_avg_amount", 1.0)), 1.0)
    ratio = float(record.get("amount_to_avg_ratio", amount / avg_amount))
    hour = int(record.get("transaction_hour", 12))
    velocity = int(record.get("tx_count_24h", 1))
    distance = float(record.get("distance_from_home_km", 0.0))
    account_age = int(record.get("account_age_days", 365))
    is_intl = int(record.get("is_international", 0))
    is_cp = int(record.get("is_card_present", 1))
    trust = float(record.get("device_trust_score", 80.0))
    merchant = str(record.get("merchant_category", "grocery"))

    if trust < 55:
        severity = (65.0 - trust) / 10.0
        reasons.append(
            (
                severity,
                "Low Device Trust Score",
                f"Device trust is {trust:.1f}/100 (unrecognized or risky device fingerprint).",
            )
        )

    if ratio >= 3.0:
        severity = min(ratio / 2.2, 6.0)
        reasons.append(
            (
                severity,
                "Unusual Spend Spike",
                f"Amount (${amount:,.2f}) is {ratio:.1f}x above customer's ${avg_amount:,.2f} average.",
            )
        )

    if velocity >= 5:
        severity = (velocity - 3) * 0.65
        reasons.append(
            (
                severity,
                "High 24h Transaction Velocity",
                f"{velocity} transactions recorded in the past 24 hours.",
            )
        )

    if distance >= 250.0:
        severity = min(distance / 900.0 + 1.0, 5.0)
        reasons.append(
            (
                severity,
                "Geographic Distance Anomaly",
                f"Transaction occurred {distance:,.0f} km from cardholder's home.",
            )
        )

    if is_cp == 0:
        reasons.append(
            (
                1.8,
                "Card-Not-Present (Online)",
                "Remote/online payment without physical chip or tap verification.",
            )
        )

    if is_intl == 1:
        reasons.append(
            (
                1.6,
                "Cross-Border Transaction",
                "Payment originated outside the cardholder's domestic country.",
            )
        )

    if hour <= 4 or hour >= 23:
        reasons.append(
            (
                1.7,
                "Odd-Hour Activity",
                f"Initiated at {hour:02d}:00, outside typical daytime spending hours.",
            )
        )

    if account_age < 90:
        reasons.append(
            (
                1.9,
                "New Account Age",
                f"Account is only {account_age} days old (< 90-day maturity window).",
            )
        )

    if merchant in HIGH_RISK_MERCHANTS:
        weight = 2.0 if merchant in {"crypto_gaming", "luxury_retail"} else 1.1
        reasons.append(
            (
                weight,
                "Elevated-Risk Merchant Category",
                f"Merchant category '{merchant}' historically shows higher fraud incidence.",
            )
        )

    reasons.sort(key=lambda item: item[0], reverse=True)

    if not reasons:
        return [
            {
                "factor": "Normal Behavioral Profile",
                "detail": "Spend amount, device trust, velocity, and location align with normal history.",
                "severity": "Low",
            }
        ]

    output = []
    for score, factor, detail in reasons[:top_k]:
        level = "High" if score >= 2.5 else ("Medium" if score >= 1.4 else "Low")
        output.append({"factor": factor, "detail": detail, "severity": level})
    return output
