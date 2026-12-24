"""Data loading, validation, stratified splitting, and sklearn preprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    FEATURE_NAMES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COL,
)


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load transaction CSV and validate required columns."""
    df = pd.read_csv(path)
    required = set(FEATURE_NAMES + [TARGET_COL])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return df


def prepare_inference_dataframe(records: pd.DataFrame | list[dict]) -> pd.DataFrame:
    """Normalize input records and compute derived ratio feature if omitted."""
    df = pd.DataFrame(records).copy()
    if "amount_to_avg_ratio" not in df.columns:
        avg = df["customer_avg_amount"].clip(lower=1.0)
        df["amount_to_avg_ratio"] = np.round(df["transaction_amount"] / avg, 2)
    return df[FEATURE_NAMES]


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix X and binary target y."""
    X = df[FEATURE_NAMES].copy()
    y = df[TARGET_COL].astype(int).copy()
    return X, y


def make_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create stratified train/test split to preserve fraud class ratio."""
    X, y = split_features_target(df)
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build ColumnTransformer handling numeric and categorical features."""
    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("cat", Pipeline(cat_steps), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def resample_minority_training_data(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    target_fraud_ratio: float = 0.25,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Oversample minority fraud cases on training data only to address imbalance."""
    rng = np.random.default_rng(random_state)
    legit_mask = y_train == 0
    fraud_mask = y_train == 1

    n_legit = int(legit_mask.sum())
    n_fraud = int(fraud_mask.sum())
    desired_fraud = int((target_fraud_ratio / (1.0 - target_fraud_ratio)) * n_legit)

    if desired_fraud <= n_fraud:
        return X_train.copy(), y_train.copy()

    extra_needed = desired_fraud - n_fraud
    fraud_X = X_train.loc[fraud_mask]
    sampled_idx = rng.choice(fraud_X.index.to_numpy(), size=extra_needed, replace=True)
    extra_X = X_train.loc[sampled_idx].copy()

    # Add light jitter to continuous features so duplicates act like synthetic neighbors
    continuous_cols = [
        "transaction_amount",
        "customer_avg_amount",
        "distance_from_home_km",
        "device_trust_score",
    ]
    for col in continuous_cols:
        std = max(float(fraud_X[col].std()), 1e-3)
        extra_X[col] = np.clip(
            extra_X[col].to_numpy() + rng.normal(0.0, 0.05 * std, size=extra_needed),
            0.0,
            None,
        )
    extra_X["device_trust_score"] = np.clip(extra_X["device_trust_score"], 0.0, 100.0)
    extra_X["amount_to_avg_ratio"] = np.round(
        extra_X["transaction_amount"] / extra_X["customer_avg_amount"].clip(lower=1.0), 2
    )

    extra_y = pd.Series(np.ones(extra_needed, dtype=int), index=extra_X.index)

    X_res = pd.concat([X_train, extra_X], axis=0).reset_index(drop=True)
    y_res = pd.concat([y_train, extra_y], axis=0).reset_index(drop=True)
    perm = rng.permutation(len(X_res))
    return X_res.iloc[perm].reset_index(drop=True), y_res.iloc[perm].reset_index(drop=True)
