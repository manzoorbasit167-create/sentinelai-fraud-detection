"""Automated pytest suite verifying data, training, prediction, XAI, and outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import DATA_PATH, METRICS_PATH, MODEL_PATH, SAMPLE_PROFILES
from src.data_generator import generate_transactions_dataset
from src.explain import classify_decision_tier, explain_transaction_risk
from src.predict import predict_batch, predict_transaction
from src.preprocess import load_dataset, make_train_test_split, resample_minority_training_data


def test_dataset_schema_and_imbalance(tmp_path: Path) -> None:
    sample_csv = tmp_path / "tx.csv"
    df = generate_transactions_dataset(n_samples=1000, output_path=sample_csv)
    assert len(df) == 1000
    assert 0.01 < df["is_fraud"].mean() < 0.10
    loaded = load_dataset(sample_csv)
    assert list(loaded.columns) == list(df.columns)


def test_stratified_split_and_oversampling() -> None:
    assert DATA_PATH.exists(), "Run data_generator or train_and_evaluate first."
    df = load_dataset(DATA_PATH)
    X_train, X_test, y_train, y_test = make_train_test_split(df)
    assert abs(y_train.mean() - y_test.mean()) < 0.005

    X_res, y_res = resample_minority_training_data(X_train, y_train, target_fraud_ratio=0.25)
    assert len(X_res) > len(X_train)
    assert 0.22 <= y_res.mean() <= 0.28


def test_trained_model_and_predictions() -> None:
    assert MODEL_PATH.exists(), "Model artifact missing."
    assert METRICS_PATH.exists(), "Metrics artifact missing."

    legit_res = predict_transaction(SAMPLE_PROFILES["Legitimate Everyday Purchase"])
    fraud_res = predict_transaction(SAMPLE_PROFILES["High-Risk Account Takeover"])

    assert 0.0 <= legit_res["fraud_probability"] <= 1.0
    assert 0.0 <= fraud_res["fraud_probability"] <= 1.0
    assert fraud_res["fraud_probability"] > legit_res["fraud_probability"]
    assert fraud_res["decision_tier"] == "BLOCK & ALERT"
    assert legit_res["decision_tier"] == "APPROVE"
    assert len(fraud_res["risk_reasons"]) >= 2


def test_batch_prediction_columns() -> None:
    df = pd.DataFrame([
        SAMPLE_PROFILES["Legitimate Everyday Purchase"],
        SAMPLE_PROFILES["High-Risk Account Takeover"],
    ])
    scored = predict_batch(df)
    for col in ["fraud_probability", "predicted_fraud", "decision_tier", "risk_level", "top_risk_reasons"]:
        assert col in scored.columns
    assert scored.iloc[1]["predicted_fraud"] == 1


def test_explainability_and_tier_logic() -> None:
    tier, risk = classify_decision_tier(0.10, block_threshold=0.50, challenge_threshold=0.25)
    assert tier == "APPROVE" and risk == "Low Risk"

    tier_mid, _ = classify_decision_tier(0.32, block_threshold=0.50, challenge_threshold=0.25)
    assert tier_mid == "CHALLENGE (OTP / 2FA)"

    reasons = explain_transaction_risk(SAMPLE_PROFILES["High-Risk Account Takeover"])
    assert any(r["severity"] == "High" for r in reasons)
