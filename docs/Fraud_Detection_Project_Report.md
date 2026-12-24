# SentinelAI: Intelligent Financial Fraud Detection & Explainable Risk Scoring System
*Machine Learning & Explainable AI Capstone Project Report — Bachelor of Computer Applications (BCA) — Artificial Intelligence & Machine Learning (1st Year)*

## 1. Executive Summary
- **Dataset:** 20,000 transactions (286 frauds, 1.43%, $87,909.58 fraud volume)
- **Best Model:** Random Forest (PR-AUC: 0.7318, ROC-AUC: 0.9235, F1: 0.7872)
- **Optimal Business Threshold:** 0.40 (Net Test Savings: $14,002.24)

## 2. Model Benchmark Results
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.9950 | 1.0000 | 0.6491 | 0.7872 | 0.9235 | 0.7318 |
| HistGradientBoosting | 0.9782 | 0.3661 | 0.7193 | 0.4852 | 0.9024 | 0.7203 |
| Logistic Regression | 0.9167 | 0.1230 | 0.7895 | 0.2128 | 0.9039 | 0.7122 |
| Decision Tree | 0.9197 | 0.1140 | 0.6842 | 0.1955 | 0.7823 | 0.6469 |

## 3. Sample XAI Predictions
| Profile | Fraud Prob. | Decision Tier | Primary XAI Driver |
|---|---:|---|---|
| Legitimate Everyday Purchase | 0.00% | APPROVE | Normal Behavioral Profile |
| Legitimate Travel (Borderline Alert) | 4.52% | APPROVE | Geographic Distance Anomaly |
| High-Risk Account Takeover | 97.83% | BLOCK & ALERT | Unusual Spend Spike |