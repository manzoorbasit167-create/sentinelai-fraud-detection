"""Shared paths, feature metadata, decision tiers, and business constants."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_PATH = DATA_DIR / "transactions.csv"

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "fraud_pipeline.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

OUTPUTS_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
EDA_SUMMARY_PATH = OUTPUTS_DIR / "eda_summary.json"

DOCS_DIR = BASE_DIR / "docs"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

RANDOM_STATE = 42
TARGET_COL = "is_fraud"

MERCHANT_CATEGORIES = [
    "grocery",
    "dining",
    "utilities",
    "electronics",
    "travel",
    "luxury_retail",
    "crypto_gaming",
]

NUMERIC_FEATURES = [
    "transaction_amount",
    "customer_avg_amount",
    "amount_to_avg_ratio",
    "transaction_hour",
    "tx_count_24h",
    "distance_from_home_km",
    "account_age_days",
    "is_international",
    "is_card_present",
    "device_trust_score",
]

CATEGORICAL_FEATURES = ["merchant_category"]

FEATURE_NAMES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Business cost assumptions (used for threshold & net-savings simulation)
FALSE_POSITIVE_REVIEW_COST = 15.0   # Operational cost + customer friction per false alert ($)
MISSED_FRAUD_MULTIPLIER = 1.0       # Full transaction loss when fraud is missed

FEATURE_INFO = {
    "transaction_amount": {
        "label": "Transaction Amount ($)",
        "min": 1.0,
        "max": 10000.0,
        "default": 85.0,
        "step": 5.0,
        "description": "Dollar value of the current payment transaction.",
    },
    "customer_avg_amount": {
        "label": "Customer Avg Spend ($)",
        "min": 5.0,
        "max": 1500.0,
        "default": 75.0,
        "step": 5.0,
        "description": "Historical average transaction spend for this cardholder.",
    },
    "amount_to_avg_ratio": {
        "label": "Amount / Avg Ratio",
        "min": 0.05,
        "max": 60.0,
        "default": 1.13,
        "step": 0.1,
        "description": "Ratio of current amount to the customer's normal spend.",
    },
    "transaction_hour": {
        "label": "Transaction Hour (0-23)",
        "min": 0,
        "max": 23,
        "default": 14,
        "step": 1,
        "description": "Hour of day (24-hour clock) when the transaction occurred.",
    },
    "tx_count_24h": {
        "label": "Transactions in Past 24h",
        "min": 1,
        "max": 30,
        "default": 2,
        "step": 1,
        "description": "Short-term transaction velocity on the card.",
    },
    "distance_from_home_km": {
        "label": "Distance From Home (km)",
        "min": 0.0,
        "max": 12000.0,
        "default": 8.0,
        "step": 5.0,
        "description": "Geographic distance between merchant/IP location and home.",
    },
    "account_age_days": {
        "label": "Account Age (days)",
        "min": 1,
        "max": 3650,
        "default": 720,
        "step": 10,
        "description": "Number of days since the card/account was opened.",
    },
    "is_international": {
        "label": "International Transaction",
        "options": {0: "Domestic (0)", 1: "International (1)"},
        "default": 0,
        "description": "Whether the transaction occurred outside the cardholder's home country.",
    },
    "is_card_present": {
        "label": "Card Present",
        "options": {1: "Card Present / Chip-Tap (1)", 0: "Online / Card-Not-Present (0)"},
        "default": 1,
        "description": "Physical terminal payment (1) vs online/remote payment (0).",
    },
    "device_trust_score": {
        "label": "Device Trust Score (0-100)",
        "min": 0.0,
        "max": 100.0,
        "default": 88.0,
        "step": 1.0,
        "description": "Device fingerprint & browser reputation score (higher = safer).",
    },
    "merchant_category": {
        "label": "Merchant Category",
        "options": MERCHANT_CATEGORIES,
        "default": "grocery",
        "description": "Type of merchant where the transaction was initiated.",
    },
}

SAMPLE_PROFILES = {
    "Legitimate Everyday Purchase": {
        "transaction_amount": 48.50,
        "customer_avg_amount": 55.00,
        "transaction_hour": 15,
        "tx_count_24h": 2,
        "distance_from_home_km": 4.2,
        "account_age_days": 1140,
        "is_international": 0,
        "is_card_present": 1,
        "device_trust_score": 92.0,
        "merchant_category": "grocery",
    },
    "Legitimate Travel (Borderline Alert)": {
        "transaction_amount": 420.00,
        "customer_avg_amount": 160.00,
        "transaction_hour": 19,
        "tx_count_24h": 3,
        "distance_from_home_km": 850.0,
        "account_age_days": 1460,
        "is_international": 1,
        "is_card_present": 1,
        "device_trust_score": 84.0,
        "merchant_category": "travel",
    },
    "High-Risk Account Takeover": {
        "transaction_amount": 1890.00,
        "customer_avg_amount": 72.00,
        "transaction_hour": 2,
        "tx_count_24h": 11,
        "distance_from_home_km": 4200.0,
        "account_age_days": 38,
        "is_international": 1,
        "is_card_present": 0,
        "device_trust_score": 18.0,
        "merchant_category": "crypto_gaming",
    },
}
