"""Interactive Streamlit FinTech dashboard for Intelligent Fraud Detection."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    DATA_PATH,
    EDA_SUMMARY_PATH,
    FEATURE_INFO,
    MERCHANT_CATEGORIES,
    METRICS_PATH,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    PLOTS_DIR,
    SAMPLE_PROFILES,
)
from src.predict import load_trained_artifacts, predict_batch, predict_transaction

st.set_page_config(
    page_title="SentinelAI - Financial Fraud Detection",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
      .tier-approve {
        background-color: #e8f5e9; border-left: 6px solid #2e7d32;
        padding: 14px 18px; border-radius: 6px; color: #1b5e20;
      }
      .tier-challenge {
        background-color: #fff8e1; border-left: 6px solid #f57c00;
        padding: 14px 18px; border-radius: 6px; color: #e65100;
      }
      .tier-block {
        background-color: #ffebee; border-left: 6px solid #c62828;
        padding: 14px 18px; border-radius: 6px; color: #b71c1c;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def _load_json(path_str: str):
    p = Path(path_str)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


@st.cache_resource
def _get_cached_artifacts():
    return load_trained_artifacts(MODEL_PATH, MODEL_METADATA_PATH)


def _init_session_defaults() -> None:
    defaults = SAMPLE_PROFILES["Legitimate Everyday Purchase"]
    for key, val in defaults.items():
        if f"tx_{key}" not in st.session_state:
            st.session_state[f"tx_{key}"] = val


def main() -> None:
    _init_session_defaults()

    st.title("🛡️ SentinelAI: Intelligent Financial Fraud Detection")
    st.caption(
        "Explainable AI & Imbalanced Machine Learning System | "
        "BCA AI/ML 1st Year Project Submission"
    )

    if not MODEL_PATH.exists():
        st.error(
            "Trained model not found. Run `python -m src.train_and_evaluate` first."
        )
        return

    pipeline, metadata = _get_cached_artifacts()
    metrics_data = _load_json(str(METRICS_PATH))
    eda_data = _load_json(str(EDA_SUMMARY_PATH))

    default_thr = float(metadata.get("optimal_threshold", 0.50))

    with st.sidebar:
        st.header("⚙️ Risk Engine Controls")
        st.metric("Active Best Model", metadata.get("best_model", "N/A"))
        st.metric("Cost-Optimal Threshold", f"{default_thr:.2f}")
        active_threshold = st.slider(
            "Decision Threshold (Block Cutoff)",
            min_value=0.10,
            max_value=0.90,
            value=default_thr,
            step=0.05,
            help="Lower threshold catches more fraud (higher recall) but increases manual review alerts.",
        )
        st.divider()
        st.markdown(
            "**Decision Policy:**\n"
            f"- `< {min(0.25, active_threshold * 0.6):.2f}` → **APPROVE**\n"
            f"- `{min(0.25, active_threshold * 0.6):.2f} – {active_threshold:.2f}` → **CHALLENGE (OTP)**\n"
            f"- `≥ {active_threshold:.2f}` → **BLOCK & ALERT**"
        )

    tab_live, tab_batch, tab_models, tab_eda = st.tabs(
        [
            "🔍 Live Transaction Analyzer",
            "📂 Batch CSV Fraud Audit",
            "📊 Model Benchmark & ROI",
            "📈 Fraud Patterns (EDA)",
        ]
    )

    # ------------------------------------------------------------------ TAB 1
    with tab_live:
        st.subheader("Real-Time Transaction Risk Scoring & Explainability")

        b1, b2, b3, _ = st.columns([1.2, 1.3, 1.3, 1.2])
        if b1.button("Load Legitimate Purchase", width="stretch"):
            for k, v in SAMPLE_PROFILES["Legitimate Everyday Purchase"].items():
                st.session_state[f"tx_{k}"] = v
        if b2.button("Load Borderline Travel", width="stretch"):
            for k, v in SAMPLE_PROFILES["Legitimate Travel (Borderline Alert)"].items():
                st.session_state[f"tx_{k}"] = v
        if b3.button("Load Account Takeover Fraud", width="stretch"):
            for k, v in SAMPLE_PROFILES["High-Risk Account Takeover"].items():
                st.session_state[f"tx_{k}"] = v

        c1, c2, c3 = st.columns(3)
        with c1:
            tx_amount = st.number_input(
                FEATURE_INFO["transaction_amount"]["label"],
                min_value=1.0,
                max_value=10000.0,
                step=5.0,
                key="tx_transaction_amount",
            )
            cust_avg = st.number_input(
                FEATURE_INFO["customer_avg_amount"]["label"],
                min_value=5.0,
                max_value=1500.0,
                step=5.0,
                key="tx_customer_avg_amount",
            )
            merchant_cat = st.selectbox(
                FEATURE_INFO["merchant_category"]["label"],
                options=MERCHANT_CATEGORIES,
                key="tx_merchant_category",
            )
            tx_hour = st.slider(
                FEATURE_INFO["transaction_hour"]["label"],
                min_value=0,
                max_value=23,
                key="tx_transaction_hour",
            )

        with c2:
            velocity = st.slider(
                FEATURE_INFO["tx_count_24h"]["label"],
                min_value=1,
                max_value=30,
                key="tx_tx_count_24h",
            )
            distance = st.number_input(
                FEATURE_INFO["distance_from_home_km"]["label"],
                min_value=0.0,
                max_value=12000.0,
                step=10.0,
                key="tx_distance_from_home_km",
            )
            account_age = st.number_input(
                FEATURE_INFO["account_age_days"]["label"],
                min_value=1,
                max_value=3650,
                step=15,
                key="tx_account_age_days",
            )

        with c3:
            device_trust = st.slider(
                FEATURE_INFO["device_trust_score"]["label"],
                min_value=0.0,
                max_value=100.0,
                step=1.0,
                key="tx_device_trust_score",
            )
            is_cp = st.selectbox(
                FEATURE_INFO["is_card_present"]["label"],
                options=[1, 0],
                format_func=lambda x: "Card Present / Chip-Tap (1)" if x == 1 else "Online / Card-Not-Present (0)",
                key="tx_is_card_present",
            )
            is_intl = st.selectbox(
                FEATURE_INFO["is_international"]["label"],
                options=[0, 1],
                format_func=lambda x: "Domestic (0)" if x == 0 else "International (1)",
                key="tx_is_international",
            )

        record = {
            "transaction_amount": tx_amount,
            "customer_avg_amount": cust_avg,
            "transaction_hour": tx_hour,
            "tx_count_24h": velocity,
            "distance_from_home_km": distance,
            "account_age_days": account_age,
            "is_international": is_intl,
            "is_card_present": is_cp,
            "device_trust_score": device_trust,
            "merchant_category": merchant_cat,
        }
        result = predict_transaction(record, pipeline=pipeline, threshold=active_threshold)
        prob = result["fraud_probability"]
        tier = result["decision_tier"]

        st.divider()
        r1, r2 = st.columns([1.1, 1.5])
        with r1:
            st.metric("Predicted Fraud Probability", f"{prob:.2%}")
            st.progress(min(max(prob, 0.0), 1.0))
            st.metric("Spend / Average Ratio", f"{tx_amount / max(cust_avg, 1.0):.2f}x")

            css_cls = (
                "tier-block"
                if "BLOCK" in tier
                else ("tier-challenge" if "CHALLENGE" in tier else "tier-approve")
            )
            st.markdown(
                f'<div class="{css_cls}"><strong>Decision: {tier}</strong><br/>'
                f'Risk Level: {result["risk_level"]} (Threshold: {active_threshold:.2f})</div>',
                unsafe_allow_html=True,
            )

        with r2:
            st.markdown("#### 🧠 Explainable AI (XAI) Risk Drivers")
            reasons_df = pd.DataFrame(result["risk_reasons"])
            st.dataframe(reasons_df, width="stretch", hide_index=True)

    # ------------------------------------------------------------------ TAB 2
    with tab_batch:
        st.subheader("Batch Transaction Log Screening")
        st.write(
            "Upload a CSV file of payment transactions (or test with a sample batch) to "
            "flag high-risk activity and export a compliance audit report."
        )

        col_up, col_demo = st.columns([2, 1])
        uploaded = col_up.file_uploader("Upload Transactions CSV", type=["csv"])
        use_sample_batch = col_demo.button("Scan Sample 150-Tx Batch", width="stretch")

        batch_df = None
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
        elif use_sample_batch and DATA_PATH.exists():
            full_df = pd.read_csv(DATA_PATH)
            frauds = full_df[full_df["is_fraud"] == 1].sample(n=min(20, int(full_df["is_fraud"].sum())), random_state=42)
            legits = full_df[full_df["is_fraud"] == 0].sample(n=130, random_state=42)
            batch_df = pd.concat([frauds, legits]).sample(frac=1.0, random_state=42).reset_index(drop=True)

        if batch_df is not None:
            try:
                scored_df = predict_batch(batch_df, pipeline=pipeline, threshold=active_threshold)
                blocked = scored_df[scored_df["decision_tier"] == "BLOCK & ALERT"]
                challenged = scored_df[scored_df["decision_tier"] == "CHALLENGE (OTP / 2FA)"]
                exposure = float(blocked["transaction_amount"].sum())

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Transactions Scanned", f"{len(scored_df):,}")
                k2.metric("Blocked (High Risk)", f"{len(blocked):,}")
                k3.metric("Challenged (OTP)", f"{len(challenged):,}")
                k4.metric("Exposure Protected", f"${exposure:,.2f}")

                filter_choice = st.selectbox(
                    "Filter Decision Tier",
                    ["All", "BLOCK & ALERT", "CHALLENGE (OTP / 2FA)", "APPROVE"],
                )
                view_df = (
                    scored_df
                    if filter_choice == "All"
                    else scored_df[scored_df["decision_tier"] == filter_choice]
                )
                st.dataframe(
                    view_df.sort_values("fraud_probability", ascending=False),
                    width="stretch",
                )
                csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Fraud Audit Report (CSV)",
                    data=csv_bytes,
                    file_name="fraud_audit_report.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Could not score uploaded file: {exc}")

    # ------------------------------------------------------------------ TAB 3
    with tab_models:
        st.subheader("Model Benchmark, Imbalance Handling & Financial ROI")
        if metrics_data:
            opt = metrics_data["optimal_operating_point"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Best Model", metrics_data["best_model"])
            m2.metric("Test PR-AUC", f"{metrics_data['models'][0]['pr_auc']:.4f}")
            m3.metric("Test ROC-AUC", f"{metrics_data['models'][0]['roc_auc']:.4f}")
            m4.metric("Net Test Savings", f"${opt['net_savings_usd']:,.2f}")

            st.markdown("#### Why Class-Imbalance Handling Matters (Accuracy Trap vs. Recall)")
            unbal = metrics_data["imbalance_comparison"]["unbalanced_lr"]
            best_row = metrics_data["models"][0]
            comp_df = pd.DataFrame([
                {"Strategy": "Unbalanced Logistic Regression (Naive)", **unbal},
                {
                    "Strategy": f"Balanced {metrics_data['best_model']} (Selected)",
                    "accuracy": best_row["accuracy"],
                    "precision": best_row["precision"],
                    "recall": best_row["recall"],
                    "f1": best_row["f1"],
                    "pr_auc": best_row["pr_auc"],
                },
            ])
            st.dataframe(comp_df, width="stretch", hide_index=True)

            st.markdown("#### All Candidate Models (80/20 Stratified Split + 5-Fold CV)")
            st.dataframe(pd.DataFrame(metrics_data["models"]), width="stretch", hide_index=True)

        p1, p2 = st.columns(2)
        if (PLOTS_DIR / "05_model_comparison.png").exists():
            p1.image(str(PLOTS_DIR / "05_model_comparison.png"), width="stretch")
        if (PLOTS_DIR / "06_confusion_matrix.png").exists():
            p2.image(str(PLOTS_DIR / "06_confusion_matrix.png"), width="stretch")

        p3, p4 = st.columns(2)
        if (PLOTS_DIR / "07_roc_and_pr_curves.png").exists():
            p3.image(str(PLOTS_DIR / "07_roc_and_pr_curves.png"), width="stretch")
        if (PLOTS_DIR / "08_feature_importance.png").exists():
            p4.image(str(PLOTS_DIR / "08_feature_importance.png"), width="stretch")

        if (PLOTS_DIR / "09_threshold_cost_curve.png").exists():
            st.image(str(PLOTS_DIR / "09_threshold_cost_curve.png"), width="stretch")

    # ------------------------------------------------------------------ TAB 4
    with tab_eda:
        st.subheader("Exploratory Data Analysis (20,000 Payment Transactions)")
        if eda_data:
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Total Transactions", f"{eda_data['n_rows']:,}")
            e2.metric("Fraud Cases", f"{eda_data['n_fraud']:,}")
            e3.metric("Fraud Rate", f"{eda_data['fraud_rate']:.2%}")
            e4.metric("Fraud Volume", f"${eda_data['fraud_volume_usd']:,.2f}")

            st.markdown("#### Feature Means & Medians: Legitimate vs. Fraudulent")
            fc_rows = [
                {"Feature": feat, **vals}
                for feat, vals in eda_data["feature_comparison"].items()
            ]
            st.dataframe(pd.DataFrame(fc_rows), width="stretch", hide_index=True)

        ep1, ep2 = st.columns(2)
        if (PLOTS_DIR / "01_class_imbalance.png").exists():
            ep1.image(str(PLOTS_DIR / "01_class_imbalance.png"), width="stretch")
        if (PLOTS_DIR / "03_risk_by_merchant_and_channel.png").exists():
            ep2.image(str(PLOTS_DIR / "03_risk_by_merchant_and_channel.png"), width="stretch")

        ep3, ep4 = st.columns(2)
        if (PLOTS_DIR / "02_behavioral_distributions.png").exists():
            ep3.image(str(PLOTS_DIR / "02_behavioral_distributions.png"), width="stretch")
        if (PLOTS_DIR / "04_correlation_heatmap.png").exists():
            ep4.image(str(PLOTS_DIR / "04_correlation_heatmap.png"), width="stretch")


if __name__ == "__main__":
    main()
