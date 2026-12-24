"""Generate a clean, well-structured Jupyter Notebook for the Fraud Detection project."""

from __future__ import annotations

import nbformat as nbf

from src.config import NOTEBOOKS_DIR


def build_notebook() -> str:
    """Create notebooks/fraud_detection.ipynb covering EDA, modeling, and XAI."""
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# SentinelAI: Financial Fraud Detection Using Machine Learning\n\n"
            "**Course:** BCA AI & ML (1st Year Project Submission)  \n"
            "**Objective:** Detect fraudulent financial transactions under severe class imbalance, "
            "optimize business decision thresholds, and provide Explainable AI (XAI) risk reasons."
        ),
        nbf.v4.new_code_cell(
            "import sys\n"
            "from pathlib import Path\n\n"
            "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "if str(ROOT) not in sys.path:\n"
            "    sys.path.insert(0, str(ROOT))\n\n"
            "import pandas as pd\n"
            "from src.config import DATA_PATH, SAMPLE_PROFILES\n"
            "from src.data_generator import generate_transactions_dataset\n"
            "from src.eda import run_eda\n"
            "from src.train_and_evaluate import train_and_evaluate_all\n"
            "from src.predict import predict_transaction"
        ),
        nbf.v4.new_markdown_cell("## 1. Load or Generate Dataset"),
        nbf.v4.new_code_cell(
            "if not DATA_PATH.exists():\n"
            "    generate_transactions_dataset(output_path=DATA_PATH)\n\n"
            "df = pd.read_csv(DATA_PATH)\n"
            "print(f'Dataset Shape: {df.shape}')\n"
            "print('Class Distribution:\\n', df['is_fraud'].value_counts(normalize=True))\n"
            "df.head()"
        ),
        nbf.v4.new_markdown_cell("## 2. Exploratory Data Analysis (EDA)"),
        nbf.v4.new_code_cell(
            "eda_summary = run_eda()\n"
            "print('Total Fraud Exposure ($):', eda_summary['fraud_volume_usd'])\n"
            "pd.DataFrame(eda_summary['feature_comparison']).T"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Train, Benchmark Models & Optimize Decision Threshold\n"
            "We compare **Logistic Regression**, **Decision Tree**, **Random Forest**, "
            "and **HistGradientBoosting** using `class_weight='balanced'`, 5-Fold Stratified CV, "
            "PR-AUC, ROC-AUC, and business cost-savings optimization."
        ),
        nbf.v4.new_code_cell(
            "metrics = train_and_evaluate_all()\n"
            "print('Best Model:', metrics['best_model'])\n"
            "print('Optimal Threshold:', metrics['optimal_threshold'])\n"
            "pd.DataFrame(metrics['models'])"
        ),
        nbf.v4.new_markdown_cell("## 4. Explainable AI (XAI) Sample Predictions"),
        nbf.v4.new_code_cell(
            "for name, profile in SAMPLE_PROFILES.items():\n"
            "    res = predict_transaction(profile)\n"
            "    print(f'=== {name} ===')\n"
            "    print(f\"Probability: {res['fraud_probability']:.2%} | Decision: {res['decision_tier']}\")\n"
            "    for r in res['risk_reasons']:\n"
            "        print(f\"  - [{r['severity']}] {r['factor']}: {r['detail']}\")\n"
            "    print()"
        ),
    ]
    nb["cells"] = cells
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = NOTEBOOKS_DIR / "fraud_detection.ipynb"
    with out_path.open("w", encoding="utf-8") as fh:
        nbf.write(nb, fh)
    return str(out_path)


if __name__ == "__main__":
    path = build_notebook()
    print(f"Generated Jupyter Notebook: {path}")
