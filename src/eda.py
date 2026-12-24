"""Exploratory Data Analysis (EDA) and publication-ready chart generation."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / ".mpl_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    DATA_PATH,
    EDA_SUMMARY_PATH,
    NUMERIC_FEATURES,
    PLOTS_DIR,
    TARGET_COL,
)
from src.data_generator import generate_transactions_dataset
from src.preprocess import load_dataset

sns.set_theme(style="whitegrid", context="notebook")
LEGIT_COLOR = "#1E88E5"
FRAUD_COLOR = "#E53935"


def _save_fig(fig: plt.Figure, filename: str, plots_dir: Path) -> str:
    plots_dir.mkdir(parents=True, exist_ok=True)
    out = plots_dir / filename
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def run_eda(
    data_path: Path = DATA_PATH,
    plots_dir: Path = PLOTS_DIR,
    summary_path: Path = EDA_SUMMARY_PATH,
) -> dict:
    """Run full EDA on transactions data, save summary JSON and plots."""
    if not data_path.exists():
        generate_transactions_dataset(output_path=data_path)

    df = load_dataset(data_path)
    n_rows = int(len(df))
    n_fraud = int(df[TARGET_COL].sum())
    n_legit = n_rows - n_fraud
    fraud_rate = round(n_fraud / n_rows, 4)

    # 1. Class Imbalance Plot
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    counts = [n_legit, n_fraud]
    labels = ["Legitimate (0)", "Fraudulent (1)"]
    bars = ax.bar(labels, counts, color=[LEGIT_COLOR, FRAUD_COLOR], width=0.55)
    ax.set_title("Transaction Class Distribution (Severe Class Imbalance)", fontweight="bold", pad=12)
    ax.set_ylabel("Number of Transactions")
    for bar, count in zip(bars, counts):
        pct = count / n_rows * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + n_rows * 0.015,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(0, n_rows * 1.12)
    _save_fig(fig, "01_class_imbalance.png", plots_dir)

    # 2. Behavioral Distributions (Legit vs Fraud)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    specs = [
        ("amount_to_avg_ratio", "Amount / Customer Avg Spend Ratio", (0, 15)),
        ("tx_count_24h", "Transactions in Past 24 Hours", (0, 20)),
        ("device_trust_score", "Device Trust Score (0-100)", (0, 100)),
        ("distance_from_home_km", "Distance from Home (km, capped 3000)", (0, 3000)),
    ]
    legit_df = df[df[TARGET_COL] == 0]
    fraud_df = df[df[TARGET_COL] == 1]

    for ax, (col, title, xlim) in zip(axes.flat, specs):
        l_vals = np.clip(legit_df[col], xlim[0], xlim[1])
        f_vals = np.clip(fraud_df[col], xlim[0], xlim[1])
        ax.hist(l_vals, bins=30, density=True, alpha=0.55, color=LEGIT_COLOR, label="Legitimate")
        ax.hist(f_vals, bins=30, density=True, alpha=0.60, color=FRAUD_COLOR, label="Fraudulent")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Density")
        ax.legend(frameon=True)

    fig.suptitle("Key Behavioral Differences: Legitimate vs. Fraudulent Transactions", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "02_behavioral_distributions.png", plots_dir)

    # 3. Fraud Rate by Merchant Category & Channel
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    cat_rates = (
        df.groupby("merchant_category")[TARGET_COL].mean().sort_values(ascending=True) * 100
    )
    ax1.barh(cat_rates.index, cat_rates.values, color="#FB8C00")
    ax1.set_title("Fraud Rate (%) by Merchant Category", fontweight="bold")
    ax1.set_xlabel("Fraud Rate (%)")
    for i, val in enumerate(cat_rates.values):
        ax1.text(val + 0.12, i, f"{val:.2f}%", va="center", fontsize=9)
    ax1.set_xlim(0, max(cat_rates.values) * 1.22)

    channel_labels = [
        "Card Present\n(Domestic)",
        "Card Present\n(International)",
        "Online / CNP\n(Domestic)",
        "Online / CNP\n(International)",
    ]
    channel_rates = [
        df[(df["is_card_present"] == 1) & (df["is_international"] == 0)][TARGET_COL].mean() * 100,
        df[(df["is_card_present"] == 1) & (df["is_international"] == 1)][TARGET_COL].mean() * 100,
        df[(df["is_card_present"] == 0) & (df["is_international"] == 0)][TARGET_COL].mean() * 100,
        df[(df["is_card_present"] == 0) & (df["is_international"] == 1)][TARGET_COL].mean() * 100,
    ]
    bars2 = ax2.bar(channel_labels, channel_rates, color=["#43A047", "#FB8C00", "#F4511E", "#C62828"])
    ax2.set_title("Fraud Rate (%) by Channel & Cross-Border Flag", fontweight="bold")
    ax2.set_ylabel("Fraud Rate (%)")
    for bar, val in zip(bars2, channel_rates):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.3, f"{val:.2f}%", ha="center", fontsize=9, fontweight="bold")
    ax2.set_ylim(0, max(channel_rates) * 1.2)
    fig.tight_layout()
    _save_fig(fig, "03_risk_by_merchant_and_channel.png", plots_dir)

    # 4. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    corr = df[NUMERIC_FEATURES + [TARGET_COL]].corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.5,
        ax=ax,
        annot_kws={"size": 8},
    )
    ax.set_title("Feature Correlation Matrix with Fraud Target", fontweight="bold", pad=12)
    _save_fig(fig, "04_correlation_heatmap.png", plots_dir)

    # Build JSON summary
    feature_comparison = {}
    for col in NUMERIC_FEATURES:
        feature_comparison[col] = {
            "legit_mean": round(float(legit_df[col].mean()), 2),
            "fraud_mean": round(float(fraud_df[col].mean()), 2),
            "legit_median": round(float(legit_df[col].median()), 2),
            "fraud_median": round(float(fraud_df[col].median()), 2),
        }

    summary = {
        "n_rows": n_rows,
        "n_legit": n_legit,
        "n_fraud": n_fraud,
        "fraud_rate": fraud_rate,
        "total_volume_usd": round(float(df["transaction_amount"].sum()), 2),
        "fraud_volume_usd": round(float(fraud_df["transaction_amount"].sum()), 2),
        "merchant_fraud_rates_pct": {k: round(float(v), 2) for k, v in cat_rates.items()},
        "feature_comparison": feature_comparison,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_eda()
    print(
        f"EDA complete: {result['n_rows']:,} transactions | "
        f"{result['n_fraud']:,} frauds ({result['fraud_rate']:.2%}) | "
        f"Total Fraud Exposure: ${result['fraud_volume_usd']:,.2f}"
    )
