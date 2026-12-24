# 🛡️ SentinelAI: Intelligent Financial Fraud Detection & Explainable Risk Scoring

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Pytest](https://img.shields.io/badge/Tests-5%20Passed-2E7D32?logo=pytest&logoColor=white)

**SentinelAI** is an end-to-end **Machine Learning & Explainable AI (XAI)** system for detecting fraudulent financial transactions under severe class imbalance. Built as a **BCA AI/ML (1st Year)** capstone project, it pairs imbalance-aware model benchmarking with **business cost-benefit threshold optimization** and human-readable risk explanations.

---

## Why This Project Stands Out

- **Solves the Accuracy Paradox:** In fraud data (~98.5% legitimate, ~1.43% fraud), a naive model predicting "legitimate" everywhere scores ~98.5% accuracy while catching 0% of fraud. SentinelAI evaluates models on **PR-AUC**, **ROC-AUC**, **Precision**, **Recall**, and **F1-Score** using class weighting and minority-oversampling comparisons.
- **Business Cost-Benefit Optimization:** Sweeps probability cutoffs (`0.10`–`0.90`) to maximize:
  $$\text{Net Savings} = \text{Prevented Fraud Loss} - (\text{False Positives} \times \$15\text{ Review Cost})$$
  Achieves **$14,002.24** net savings on the 4,000-transaction test set at optimal threshold **`0.40`**.
- **3-Tier Banking Action Engine:** Routes every payment to **`APPROVE`**, **`CHALLENGE (OTP / 2FA)`**, or **`BLOCK & ALERT`**.
- **Explainable AI (XAI) Reason Codes:** Instead of opaque PCA vectors (`V1..V28`), every prediction includes plain-English behavioral drivers (*Unusual Spend Spike*, *High 24h Velocity*, *Low Device Trust Score*, *Geographic Distance Anomaly*, *Card-Not-Present*).
- **Interactive Dashboard & Batch Auditor:** Live transaction simulator, batch CSV scanner with exportable audit report, benchmark visualizer, and printable PDF/DOCX project documentation.

---

## Model Benchmark Results (Test Set + 5-Fold Stratified CV)

Trained on **20,000 payment transactions** (80/20 stratified split; 286 fraud cases totaling **$87,909.58** exposure):

| Model (Class-Balanced) | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | 5-Fold CV PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest (Selected)** | 0.9950 | 1.0000 | 0.6491 | 0.7872 | **0.9235** | **0.7318** | 0.6904 |
| **HistGradientBoosting** | 0.9782 | 0.3661 | 0.7193 | 0.4852 | 0.9024 | 0.7203 | 0.6504 |
| **Logistic Regression** | 0.9167 | 0.1230 | **0.7895** | 0.2128 | 0.9039 | 0.7122 | **0.6985** |
| **Decision Tree** | 0.9197 | 0.1140 | 0.6842 | 0.1955 | 0.7823 | 0.6469 | 0.6240 |

---

## Visual Highlights

| Model Benchmark | ROC & Precision-Recall Curves |
|---|---|
| ![Model Comparison](outputs/plots/05_model_comparison.png) | ![ROC and PR Curves](outputs/plots/07_roc_and_pr_curves.png) |

| Feature Importance (PR-AUC Drop) | Business Cost-Benefit Curve |
|---|---|
| ![Feature Importance](outputs/plots/08_feature_importance.png) | ![Threshold Cost Curve](outputs/plots/09_threshold_cost_curve.png) |

---

## Project Structure

```text
fraud-detection-aiml/
├── app.py                              # 4-tab Interactive Streamlit FinTech Dashboard
├── pyproject.toml                      # Project & pytest configuration
├── requirements.txt                    # Python dependencies
├── data/
│   └── transactions.csv                # 20,000 payment transactions (~1.43% fraud)
├── docs/
│   ├── Fraud_Detection_Project_Report.pdf   # Print-ready hard-copy report
│   ├── Fraud_Detection_Project_Report.docx  # Editable Word report
│   ├── Fraud_Detection_Project_Report.md    # Markdown summary
│   └── VIVA_INTERVIEW_GUIDE.md              # Presentation pitch & Q&A guide
├── models/
│   ├── fraud_pipeline.joblib           # Saved best sklearn Pipeline
│   └── model_metadata.json             # Optimal threshold & policy metadata
├── notebooks/
│   └── fraud_detection.ipynb           # End-to-end Jupyter Notebook
├── outputs/
│   ├── eda_summary.json                # Dataset stats & fraud comparisons
│   ├── metrics.json                    # Benchmark metrics & threshold sweep
│   └── plots/                          # 9 publication-ready charts (300 DPI)
├── src/
│   ├── config.py                       # Paths, features, sample profiles
│   ├── data_generator.py               # Reproducible financial transaction generator
│   ├── preprocess.py                   # Validation, stratified split, ColumnTransformer, resampling
│   ├── eda.py                          # Exploratory Data Analysis & plots
│   ├── explain.py                      # XAI risk driver & 3-tier decision engine
│   ├── train_and_evaluate.py           # Multi-model training, CV, ROI threshold optimizer
│   ├── predict.py                      # Single & batch inference + CLI
│   ├── build_notebook.py               # Jupyter Notebook generator
│   └── build_report.py                 # Printable DOCX/HTML/MD report generator
└── tests/
    └── test_pipeline.py                # Automated pytest verification suite
```

---

## Quick Start (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Regenerate data, EDA, models, and reports
python -m src.data_generator
python -m src.eda
python -m src.train_and_evaluate

# 4. Run CLI sample predictions
python -m src.predict --sample

# 5. Launch the interactive web dashboard
streamlit run app.py

# 6. Run automated tests
pytest -v
```
