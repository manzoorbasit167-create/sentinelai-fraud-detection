"""Generate printable hard-copy documentation (DOCX, HTML, Markdown) with embedded charts."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from src.config import (
    DOCS_DIR,
    EDA_SUMMARY_PATH,
    FEATURE_INFO,
    METRICS_PATH,
    PLOTS_DIR,
    SAMPLE_PROFILES,
)
from src.predict import predict_transaction

REPORT_TITLE = "SentinelAI: Intelligent Financial Fraud Detection & Explainable Risk Scoring System"
REPORT_SUBTITLE = "Machine Learning & Explainable AI Capstone Project Report"
COURSE_LINE = "Bachelor of Computer Applications (BCA) — Artificial Intelligence & Machine Learning (1st Year)"


def _img_data_uri(path: Path) -> str:
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _add_styled_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    hdr_cells = table.rows[0].cells
    for idx, text in enumerate(headers):
        hdr_cells[idx].text = text
        for p in hdr_cells[idx].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9.5)
    for row_vals in rows:
        cells = table.add_row().cells
        for idx, val in enumerate(row_vals):
            cells[idx].text = str(val)
            for p in cells[idx].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)


def _add_docx_figure(doc: Document, plot_path: Path, caption: str, width: float = 6.0) -> None:
    if not plot_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.add_run().add_picture(str(plot_path), width=Inches(width))
    p_cap = doc.add_paragraph(caption)
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in p_cap.runs:
        run.italic = True
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(90, 90, 90)


def build_reports() -> dict[str, str]:
    """Generate Markdown, Word (.docx), and HTML (for PDF print) project documentation."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    eda = json.loads(EDA_SUMMARY_PATH.read_text(encoding="utf-8"))
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    best_model_name = metrics["best_model"]
    best_row = next(m for m in metrics["models"] if m["model"] == best_model_name)
    opt = metrics["optimal_operating_point"]
    unbal = metrics["imbalance_comparison"]["unbalanced_lr"]
    os_rf = metrics["imbalance_comparison"]["oversampled_rf"]

    sample_results = []
    for profile_name, profile in SAMPLE_PROFILES.items():
        pred = predict_transaction(profile)
        top_reason = pred["risk_reasons"][0]["factor"] if pred["risk_reasons"] else "Normal"
        sample_results.append((profile_name, profile, pred, top_reason))

    # ------------------------------------------------------------------ 1. DOCX REPORT
    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)

    # Cover Page
    for _ in range(3):
        doc.add_paragraph()
    p_org = doc.add_paragraph("PROJECT DOCUMENTATION REPORT")
    p_org.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_org.runs[0].bold = True
    p_org.runs[0].font.size = Pt(13)
    p_org.runs[0].font.color.rgb = RGBColor(21, 101, 192)

    p_title = doc.add_paragraph(REPORT_TITLE)
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.runs[0].bold = True
    p_title.runs[0].font.size = Pt(22)
    p_title.runs[0].font.color.rgb = RGBColor(13, 38, 76)

    p_sub = doc.add_paragraph(REPORT_SUBTITLE)
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.runs[0].italic = True
    p_sub.runs[0].font.size = Pt(12)

    doc.add_paragraph()
    meta_lines = [
        f"Program: {COURSE_LINE}",
        "Submitted By: Basit Manzoor (Roll No: [Enter Roll No])",
        "Submitted To: Faculty Coordinator & IBM Internship Evaluation Panel",
        "Submission Date: December 2026",
        "Technology Stack: Python 3.14, Scikit-Learn, Pandas, Streamlit, Pytest",
    ]
    for line in meta_lines:
        p_m = doc.add_paragraph(line)
        p_m.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_m.runs[0].font.size = Pt(11)

    doc.add_page_break()

    # Section 1: Abstract
    doc.add_heading("1. Abstract & Executive Summary", level=1)
    doc.add_paragraph(
        "Digital payment adoption has grown exponentially, making financial institutions prime targets "
        "for account takeover, card-not-present (CNP) abuse, and high-velocity card testing attacks. "
        "Conventional rule-only fraud filters suffer from high false-alarm rates that frustrate genuine "
        "customers, while naive machine learning classifiers trained on imbalanced transaction logs "
        "often achieve misleadingly high accuracy while missing actual fraud."
    )
    doc.add_paragraph(
        f"This project presents SentinelAI, an end-to-end Intelligent Financial Fraud Detection & "
        f"Explainable Risk Scoring System built on {eda['n_rows']:,} payment transactions "
        f"({eda['n_fraud']:,} fraudulent cases; {eda['fraud_rate']:.2%} fraud rate; "
        f"${eda['fraud_volume_usd']:,.2f} total fraud exposure). We systematically benchmark four "
        f"imbalance-aware algorithms—Logistic Regression, Decision Tree, Random Forest, and "
        f"HistGradientBoosting—using 5-Fold Stratified Cross-Validation. The top-performing "
        f"{best_model_name} pipeline achieves {best_row['pr_auc']:.4f} PR-AUC, "
        f"{best_row['roc_auc']:.4f} ROC-AUC, and {best_row['f1']:.4f} F1-Score. By optimizing the "
        f"business decision threshold to {metrics['optimal_threshold']:.2f}, the system delivers "
        f"${opt['net_savings_usd']:,.2f} in net fraud savings on the held-out test set while "
        f"generating human-readable Explainable AI (XAI) reason codes for every decision."
    )

    # Section 2: Problem Statement & Objectives
    doc.add_heading("2. Problem Statement & Project Objectives", level=1)
    doc.add_paragraph(
        "Detecting financial fraud poses three real-world engineering challenges: "
        "(1) Severe Class Imbalance, where over 97% of transactions are legitimate; "
        "(2) Asymmetric Financial Costs, where missing a $1,500 fraud is far costlier than "
        "reviewing a $15 false alarm; and (3) Lack of Transparency, where black-box scores without "
        "explanation cannot be trusted by banking analysts or customers."
    )
    objectives = [
        "Build a reproducible, modular machine learning pipeline tailored to imbalanced payment data.",
        "Demonstrate empirically why Precision-Recall AUC (PR-AUC) and Recall outperform raw Accuracy.",
        "Benchmark multiple interpretable and ensemble ML classifiers with 5-Fold Stratified CV.",
        "Optimize the probability decision threshold to maximize net financial savings.",
        "Provide Explainable AI (XAI) risk reason codes and 3-tier actions (Approve / Challenge OTP / Block).",
        "Deliver an interactive Streamlit web dashboard, batch CSV auditor, and automated pytest suite.",
    ]
    for obj in objectives:
        doc.add_paragraph(obj, style="List Bullet")

    # Section 3: Existing vs Proposed System
    doc.add_heading("3. Existing System vs. Proposed System", level=1)
    _add_styled_table(
        doc,
        ["Dimension", "Traditional / Naive Approach", "SentinelAI (Proposed System)"],
        [
            ["Decision Logic", "Static if-else rules or single threshold (0.50)", "ML probability + cost-optimized threshold & 3-tier routing"],
            ["Class Imbalance", "Ignored (leads to 97% accuracy but low fraud recall)", "Class-weighted training + oversampling comparison + PR-AUC"],
            ["Explainability", "Opaque score or raw PCA vectors (V1..V28)", "Human-readable behavioral reason codes (spend spike, velocity, trust)"],
            ["Evaluation Metric", "Accuracy only (misleading on fraud)", "PR-AUC, ROC-AUC, Recall, Precision, F1, Net Savings ($)"],
            ["Deployment", "Static notebook script", "Interactive Streamlit dashboard + Batch CSV Audit + CLI"],
        ],
    )

    # Section 4: System Architecture & Dataset
    doc.add_heading("4. System Architecture & Dataset Feature Dictionary", level=1)
    doc.add_paragraph(
        "The architecture follows a clean 5-stage pipeline: "
        "(1) Data Ingestion & Validation -> (2) ColumnTransformer Preprocessing "
        "(Median Imputation, Standard Scaling / One-Hot Encoding) -> (3) Imbalance-Aware Model "
        "Training & 5-Fold Stratified CV -> (4) Business Cost-Benefit Threshold Optimization -> "
        "(5) Real-Time / Batch Inference with Explainable AI Reason Codes."
    )

    feat_rows = []
    for fname, meta in FEATURE_INFO.items():
        feat_rows.append([fname, meta["label"], meta["description"]])
    _add_styled_table(doc, ["Feature Name", "Display Label", "Domain Meaning"], feat_rows)

    # Section 5: Exploratory Data Analysis
    doc.add_heading("5. Exploratory Data Analysis (EDA)", level=1)
    doc.add_paragraph(
        f"The dataset contains {eda['n_rows']:,} transactions: {eda['n_legit']:,} legitimate "
        f"({100 - eda['fraud_rate']*100:.2f}%) and {eda['n_fraud']:,} fraudulent ({eda['fraud_rate']:.2%}), "
        f"representing ${eda['fraud_volume_usd']:,.2f} in fraudulent volume. Fraudulent transactions "
        "exhibit substantially higher spend-to-average ratios, elevated 24-hour transaction velocity, "
        "lower device trust scores, greater geographic distance from home, and higher incidence in "
        "Card-Not-Present (online) and high-risk merchant categories."
    )

    eda_table_rows = []
    for feat, stats in eda["feature_comparison"].items():
        eda_table_rows.append([
            feat,
            f"{stats['legit_mean']:.2f}",
            f"{stats['fraud_mean']:.2f}",
            f"{stats['legit_median']:.2f}",
            f"{stats['fraud_median']:.2f}",
        ])
    _add_styled_table(
        doc,
        ["Feature", "Legit Mean", "Fraud Mean", "Legit Median", "Fraud Median"],
        eda_table_rows,
    )

    _add_docx_figure(doc, PLOTS_DIR / "01_class_imbalance.png", "Figure 1: Severe class imbalance between legitimate and fraudulent transactions.", 5.6)
    _add_docx_figure(doc, PLOTS_DIR / "02_behavioral_distributions.png", "Figure 2: Behavioral distribution shifts between legitimate and fraudulent transactions.", 6.1)
    _add_docx_figure(doc, PLOTS_DIR / "03_risk_by_merchant_and_channel.png", "Figure 3: Fraud rate across merchant categories and payment channels.", 6.1)
    _add_docx_figure(doc, PLOTS_DIR / "04_correlation_heatmap.png", "Figure 4: Correlation matrix across numerical risk indicators.", 5.8)

    # Section 6: Methodology & Model Benchmarking
    doc.add_heading("6. Imbalanced Learning & Model Benchmarking Results", level=1)
    doc.add_paragraph(
        f"To highlight the class-imbalance pitfall, an unbalanced Logistic Regression baseline achieved "
        f"{unbal['accuracy']:.2%} accuracy yet only {unbal['recall']:.2%} fraud recall "
        f"(PR-AUC = {unbal['pr_auc']:.4f}). Applying balanced class weighting and minority oversampling "
        f"(Oversampled Random Forest PR-AUC = {os_rf['pr_auc']:.4f}, Recall = {os_rf['recall']:.2%}) "
        "dramatically improves fraud capture."
    )

    model_rows = [
        [
            m["model"],
            f"{m['accuracy']:.4f}",
            f"{m['precision']:.4f}",
            f"{m['recall']:.4f}",
            f"{m['f1']:.4f}",
            f"{m['roc_auc']:.4f}",
            f"{m['pr_auc']:.4f}",
            f"{m['cv_pr_auc_mean']:.4f}",
        ]
        for m in metrics["models"]
    ]
    _add_styled_table(
        doc,
        ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "5-Fold CV PR-AUC"],
        model_rows,
    )

    _add_docx_figure(doc, PLOTS_DIR / "05_model_comparison.png", "Figure 5: Multi-metric comparison across balanced ML models.", 6.1)
    _add_docx_figure(doc, PLOTS_DIR / "06_confusion_matrix.png", f"Figure 6: Confusion matrix of {best_model_name} at optimal threshold ({metrics['optimal_threshold']:.2f}).", 4.6)
    _add_docx_figure(doc, PLOTS_DIR / "07_roc_and_pr_curves.png", "Figure 7: ROC and Precision-Recall curves across all candidate classifiers.", 6.1)
    _add_docx_figure(doc, PLOTS_DIR / "08_feature_importance.png", f"Figure 8: Permutation feature importance ranking ({best_model_name}).", 5.8)

    # Section 7: Business ROI & Cost Optimization
    doc.add_heading("7. Business Cost-Benefit Optimization", level=1)
    doc.add_paragraph(
        f"Using a realistic false-positive manual review cost of $15.00 per alert, sweeping decision "
        f"thresholds from 0.10 to 0.90 identifies {metrics['optimal_threshold']:.2f} as the profit-maximizing "
        f"cutoff. At this threshold on the 4,000-transaction test set, the system prevents "
        f"${opt['prevented_loss_usd']:,.2f} in fraud loss while incurring only ${opt['review_cost_usd']:,.2f} "
        f"in false-alarm review costs ({opt['false_positives']} false positives), yielding a net savings of "
        f"${opt['net_savings_usd']:,.2f} (Precision = {opt['precision']:.2%}, Recall = {opt['recall']:.2%})."
    )
    _add_docx_figure(doc, PLOTS_DIR / "09_threshold_cost_curve.png", "Figure 9: Net financial savings across probability decision thresholds.", 5.9)

    # Section 8: Sample XAI Predictions
    doc.add_heading("8. Sample Explainable AI (XAI) Predictions", level=1)
    sample_table_rows = []
    for profile_name, prof, pred, top_reason in sample_results:
        sample_table_rows.append([
            profile_name,
            f"${prof['transaction_amount']:,.2f} (avg ${prof['customer_avg_amount']:,.2f})",
            f"{pred['fraud_probability']:.2%}",
            pred["decision_tier"],
            top_reason,
        ])
    _add_styled_table(
        doc,
        ["Scenario Profile", "Amount Context", "Fraud Prob.", "Decision Tier", "Primary XAI Reason"],
        sample_table_rows,
    )

    # Section 9: Testing & Conclusion
    doc.add_heading("9. Software Verification, Conclusion & Future Scope", level=1)
    doc.add_paragraph(
        "All pipeline stages—data generation, stratified splitting, oversampling, model inference, "
        "batch CSV scoring, and XAI reason generation—are verified by an automated pytest test suite "
        "(tests/test_pipeline.py). In conclusion, SentinelAI demonstrates how a 1st-year AI/ML architecture "
        "can bridge academic machine learning rigor with real-world banking needs: imbalanced evaluation, "
        "cost-sensitive thresholding, and transparent decision explanations."
    )
    doc.add_paragraph(
        "Future Scope: (1) Streaming inference via FastAPI/Kafka for sub-50ms card authorization; "
        "(2) Graph Neural Networks (GNNs) to detect shared-device fraud rings; and "
        "(3) Automated drift monitoring to recalibrate thresholds as fraud tactics evolve."
    )
    doc.add_heading("10. References", level=1)
    refs = [
        "Scikit-Learn Developers, 'HistGradientBoostingClassifier & Imbalanced Learning Documentation', scikit-learn.org.",
        "Dal Pozzolo et al., 'Calibrating Probability with Undersampling for Unbalanced Classification', IEEE SSCI.",
        "IBM Corporation, 'AI Fairness & Explainability in Financial Services', IBM Research.",
        "Saito, T. & Rehmsmeier, M., 'The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets', PLOS ONE.",
    ]
    for r in refs:
        doc.add_paragraph(r, style="List Bullet")

    docx_path = DOCS_DIR / "Fraud_Detection_Project_Report.docx"
    doc.save(docx_path)

    # ------------------------------------------------------------------ 2. MARKDOWN REPORT
    md_lines = [
        f"# {REPORT_TITLE}",
        f"*{REPORT_SUBTITLE} — {COURSE_LINE}*",
        "",
        "## 1. Executive Summary",
        f"- **Dataset:** {eda['n_rows']:,} transactions ({eda['n_fraud']:,} frauds, {eda['fraud_rate']:.2%}, ${eda['fraud_volume_usd']:,.2f} fraud volume)",
        f"- **Best Model:** {best_model_name} (PR-AUC: {best_row['pr_auc']:.4f}, ROC-AUC: {best_row['roc_auc']:.4f}, F1: {best_row['f1']:.4f})",
        f"- **Optimal Business Threshold:** {metrics['optimal_threshold']:.2f} (Net Test Savings: ${opt['net_savings_usd']:,.2f})",
        "",
        "## 2. Model Benchmark Results",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in metrics["models"]:
        md_lines.append(
            f"| {m['model']} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"{m['f1']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} |"
        )
    md_lines.extend([
        "",
        "## 3. Sample XAI Predictions",
        "| Profile | Fraud Prob. | Decision Tier | Primary XAI Driver |",
        "|---|---:|---|---|",
    ])
    for pname, _, pred, top_reason in sample_results:
        md_lines.append(
            f"| {pname} | {pred['fraud_probability']:.2%} | {pred['decision_tier']} | {top_reason} |"
        )
    md_path = DOCS_DIR / "Fraud_Detection_Project_Report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # ------------------------------------------------------------------ 3. HTML FOR PRINT-READY PDF
    plot_files = [
        "01_class_imbalance.png",
        "02_behavioral_distributions.png",
        "03_risk_by_merchant_and_channel.png",
        "04_correlation_heatmap.png",
        "05_model_comparison.png",
        "06_confusion_matrix.png",
        "07_roc_and_pr_curves.png",
        "08_feature_importance.png",
        "09_threshold_cost_curve.png",
    ]
    uris = {
        name: _img_data_uri(PLOTS_DIR / name)
        for name in plot_files
        if (PLOTS_DIR / name).exists()
    }

    feat_html_rows = "\n".join(
        f"<tr><td><code>{f}</code></td><td>{m['label']}</td><td>{m['description']}</td></tr>"
        for f, m in FEATURE_INFO.items()
    )
    eda_html_rows = "\n".join(
        f"<tr><td><code>{f}</code></td><td>{s['legit_mean']:.2f}</td><td>{s['fraud_mean']:.2f}</td>"
        f"<td>{s['legit_median']:.2f}</td><td>{s['fraud_median']:.2f}</td></tr>"
        for f, s in eda["feature_comparison"].items()
    )
    model_html_rows = "\n".join(
        f"<tr><td><strong>{m['model']}</strong></td><td>{m['accuracy']:.4f}</td><td>{m['precision']:.4f}</td>"
        f"<td>{m['recall']:.4f}</td><td>{m['f1']:.4f}</td><td>{m['roc_auc']:.4f}</td>"
        f"<td><strong>{m['pr_auc']:.4f}</strong></td><td>{m['cv_pr_auc_mean']:.4f}</td></tr>"
        for m in metrics["models"]
    )
    sample_html_rows = "\n".join(
        f"<tr><td><strong>{pname}</strong></td><td>${prof['transaction_amount']:,.2f} "
        f"(avg ${prof['customer_avg_amount']:,.2f})</td><td>{pred['fraud_probability']:.2%}</td>"
        f"<td><strong>{pred['decision_tier']}</strong></td><td>{top_reason}</td></tr>"
        for pname, prof, pred, top_reason in sample_results
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{REPORT_TITLE}</title>
<style>
  @page {{ size: A4; margin: 18mm 16mm 18mm 16mm; }}
  body {{ font-family: 'Segoe UI', Calibri, Arial, sans-serif; color: #1e293b; line-height: 1.5; font-size: 10.5pt; }}
  .cover {{ page-break-after: always; text-align: center; padding-top: 90px; }}
  .cover .badge {{ color: #1565c0; font-weight: 700; letter-spacing: 1.5px; font-size: 11pt; text-transform: uppercase; }}
  .cover h1 {{ font-size: 23pt; color: #0f172a; margin: 18px 0 10px 0; }}
  .cover .subtitle {{ font-size: 12pt; color: #475569; font-style: italic; margin-bottom: 42px; }}
  .cover .meta-box {{ display: inline-block; text-align: left; border: 1px solid #cbd5e1; border-radius: 8px; padding: 18px 28px; background: #f8fafc; }}
  .cover .meta-box p {{ margin: 6px 0; }}
  h1 {{ color: #0f294a; border-bottom: 2px solid #1565c0; padding-bottom: 4px; font-size: 14pt; margin-top: 22px; page-break-after: avoid; }}
  h2 {{ color: #1e3a5f; font-size: 11.5pt; margin-top: 14px; page-break-after: avoid; }}
  table {{ width: 100%; border-collapse: collapse; margin: 10px 0 14px 0; font-size: 9pt; page-break-inside: avoid; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }}
  th {{ background: #e2e8f0; color: #0f172a; font-weight: 700; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .kpi-row {{ display: flex; gap: 10px; margin: 12px 0; }}
  .kpi {{ flex: 1; background: #f1f5f9; border-left: 4px solid #1565c0; padding: 8px 12px; border-radius: 4px; }}
  .kpi .k-label {{ font-size: 8.5pt; color: #475569; text-transform: uppercase; }}
  .kpi .k-val {{ font-size: 13pt; font-weight: 700; color: #0f172a; }}
  .fig {{ text-align: center; margin: 14px 0; page-break-inside: avoid; }}
  .fig img {{ max-width: 94%; height: auto; border: 1px solid #e2e8f0; border-radius: 4px; }}
  .fig-cap {{ font-size: 8.5pt; color: #475569; font-style: italic; margin-top: 4px; }}
  code {{ background: #f1f5f9; padding: 1px 4px; border-radius: 3px; font-size: 8.5pt; }}
</style>
</head>
<body>
  <div class="cover">
    <div class="badge">Project Documentation Report</div>
    <h1>{REPORT_TITLE}</h1>
    <div class="subtitle">{REPORT_SUBTITLE}</div>
    <div class="meta-box">
      <p><strong>Program:</strong> {COURSE_LINE}</p>
      <p><strong>Submitted By:</strong> Basit Manzoor (Roll No: ________________)</p>
      <p><strong>Submitted To:</strong> Department Faculty &amp; IBM Internship Panel</p>
      <p><strong>Submission Date:</strong> December 2026</p>
      <p><strong>Tech Stack:</strong> Python 3.14, Scikit-Learn, Pandas, Streamlit, Pytest</p>
    </div>
  </div>

  <h1>1. Abstract &amp; Executive Summary</h1>
  <p>Digital payment platforms face rapid growth in sophisticated financial fraud, including account takeovers, high-velocity card testing, and cross-border card-not-present attacks. Traditional rule engines generate excessive false alarms, while naive machine learning models trained on imbalanced logs suffer from the "accuracy paradox"—achieving high overall accuracy while missing actual fraud.</p>
  <p><strong>SentinelAI</strong> solves this with an imbalance-aware, cost-optimized, and explainable ML pipeline evaluated across {eda['n_rows']:,} payment transactions (${eda['fraud_volume_usd']:,.2f} total fraud exposure).</p>

  <div class="kpi-row">
    <div class="kpi"><div class="k-label">Best Model</div><div class="k-val">{best_model_name}</div></div>
    <div class="kpi"><div class="k-label">Test PR-AUC</div><div class="k-val">{best_row['pr_auc']:.4f}</div></div>
    <div class="kpi"><div class="k-label">Test ROC-AUC</div><div class="k-val">{best_row['roc_auc']:.4f}</div></div>
    <div class="kpi"><div class="k-label">Net Test Savings</div><div class="k-val">${opt['net_savings_usd']:,.2f}</div></div>
  </div>

  <h1>2. Problem Statement &amp; Existing vs. Proposed System</h1>
  <table>
    <tr><th>Dimension</th><th>Traditional / Naive Approach</th><th>SentinelAI (Proposed System)</th></tr>
    <tr><td>Decision Logic</td><td>Static rules or default 0.50 probability cutoff</td><td>ML scoring + cost-optimal threshold ({metrics['optimal_threshold']:.2f}) &amp; 3-tier routing</td></tr>
    <tr><td>Class Imbalance</td><td>Ignored (high accuracy, poor fraud recall)</td><td>Balanced weighting + oversampling benchmark + PR-AUC evaluation</td></tr>
    <tr><td>Explainability</td><td>Black-box score or opaque PCA features</td><td>Human-readable XAI reason codes (spend spike, velocity, device trust)</td></tr>
    <tr><td>Deployment</td><td>Offline script only</td><td>Interactive Streamlit Dashboard + Batch CSV Audit + CLI + Tests</td></tr>
  </table>

  <h1>3. System Architecture &amp; Feature Dictionary</h1>
  <p>Pipeline Flow: <code>Data Validation</code> &rarr; <code>ColumnTransformer (Imputation, Scaling, One-Hot Encoding)</code> &rarr; <code>Imbalance-Aware Classifiers &amp; 5-Fold Stratified CV</code> &rarr; <code>Cost-Benefit Threshold Optimizer</code> &rarr; <code>Real-Time Scoring &amp; XAI Reason Engine</code>.</p>
  <table>
    <tr><th>Feature Name</th><th>Label</th><th>Description</th></tr>
    {feat_html_rows}
  </table>

  <h1>4. Exploratory Data Analysis (EDA)</h1>
  <p>Dataset contains {eda['n_rows']:,} transactions ({eda['n_legit']:,} legitimate, {eda['n_fraud']:,} fraudulent = {eda['fraud_rate']:.2%}).</p>
  <table>
    <tr><th>Feature</th><th>Legit Mean</th><th>Fraud Mean</th><th>Legit Median</th><th>Fraud Median</th></tr>
    {eda_html_rows}
  </table>
  <div class="fig"><img src="{uris.get('01_class_imbalance.png', '')}" style="max-width:75%;" /><div class="fig-cap">Figure 1: Severe class imbalance in transaction logs.</div></div>
  <div class="fig"><img src="{uris.get('02_behavioral_distributions.png', '')}" /><div class="fig-cap">Figure 2: Behavioral differences between legitimate and fraudulent transactions.</div></div>
  <div class="fig"><img src="{uris.get('03_risk_by_merchant_and_channel.png', '')}" /><div class="fig-cap">Figure 3: Fraud incidence across merchant categories and payment channels.</div></div>
  <div class="fig"><img src="{uris.get('04_correlation_heatmap.png', '')}" style="max-width:78%;" /><div class="fig-cap">Figure 4: Feature correlation heatmap with fraud label.</div></div>

  <h1>5. Model Benchmarking &amp; Class Imbalance Study</h1>
  <p>An unbalanced Logistic Regression baseline achieved {unbal['accuracy']:.2%} accuracy but only {unbal['recall']:.2%} recall (PR-AUC = {unbal['pr_auc']:.4f}). Balanced weighting and minority oversampling (Oversampled RF PR-AUC = {os_rf['pr_auc']:.4f}, Recall = {os_rf['recall']:.2%}) resolve this failure mode.</p>
  <table>
    <tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th><th>PR-AUC</th><th>5-Fold CV PR-AUC</th></tr>
    {model_html_rows}
  </table>
  <div class="fig"><img src="{uris.get('05_model_comparison.png', '')}" /><div class="fig-cap">Figure 5: Model comparison across fraud detection metrics.</div></div>
  <div class="fig"><img src="{uris.get('06_confusion_matrix.png', '')}" style="max-width:58%;" /><div class="fig-cap">Figure 6: Confusion matrix at business-optimal threshold ({metrics['optimal_threshold']:.2f}).</div></div>
  <div class="fig"><img src="{uris.get('07_roc_and_pr_curves.png', '')}" /><div class="fig-cap">Figure 7: ROC and Precision-Recall curves.</div></div>
  <div class="fig"><img src="{uris.get('08_feature_importance.png', '')}" style="max-width:82%;" /><div class="fig-cap">Figure 8: Permutation feature importance ranking ({best_model_name}).</div></div>

  <h1>6. Business Cost-Benefit Optimization</h1>
  <p>Assuming a $15.00 manual review cost per false alarm, the optimal threshold of <strong>{metrics['optimal_threshold']:.2f}</strong> prevents <strong>${opt['prevented_loss_usd']:,.2f}</strong> in fraud with ${opt['review_cost_usd']:,.2f} review cost, achieving <strong>${opt['net_savings_usd']:,.2f}</strong> net savings on the test set.</p>
  <div class="fig"><img src="{uris.get('09_threshold_cost_curve.png', '')}" style="max-width:85%;" /><div class="fig-cap">Figure 9: Net financial savings vs. decision threshold.</div></div>

  <h1>7. Sample Explainable AI (XAI) Predictions</h1>
  <table>
    <tr><th>Profile</th><th>Transaction Context</th><th>Fraud Prob.</th><th>Decision Tier</th><th>Primary XAI Risk Reason</th></tr>
    {sample_html_rows}
  </table>

  <h1>8. Testing, Conclusion &amp; References</h1>
  <p>Automated unit &amp; integration tests (<code>tests/test_pipeline.py</code>) validate schema integrity, stratified splitting, oversampling, prediction ordering, batch CSV output, and XAI reason codes. Future enhancements include real-time FastAPI streaming and graph-based fraud ring detection.</p>
  <ul>
    <li>Scikit-Learn Documentation — Ensemble &amp; Imbalanced Classification Pipelines.</li>
    <li>Saito &amp; Rehmsmeier — The Precision-Recall Plot Is More Informative than ROC on Imbalanced Datasets (PLOS ONE).</li>
    <li>IBM Research — Trustworthy &amp; Explainable AI in Financial Services.</li>
  </ul>
</body>
</html>
"""
    html_path = DOCS_DIR / "Fraud_Detection_Project_Report.html"
    html_path.write_text(html, encoding="utf-8")

    return {
        "docx": str(docx_path),
        "markdown": str(md_path),
        "html": str(html_path),
    }


if __name__ == "__main__":
    outs = build_reports()
    for fmt, p in outs.items():
        print(f"Generated {fmt}: {p}")
