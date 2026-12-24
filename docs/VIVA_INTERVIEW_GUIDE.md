# Viva & IBM Internship Panel Defense Guide (BCA AI/ML 1st Year)

Use this sheet to present **SentinelAI: Financial Fraud Detection** confidently in under 3 minutes and answer any technical question from your professor or the IBM selection panel.

---

## 1. Your 45-Second Opening Pitch
> "Good morning/afternoon. For this project, I built **SentinelAI**, an Explainable Financial Fraud Detection system. In banking, over 97% of transactions are genuine and less than 3% are fraud. Most beginner ML projects make the mistake of optimizing for **Accuracy**—a model that says 'not fraud' for everything gets 97% accuracy but catches zero fraud!  
> Instead, I built a pipeline comparing four class-balanced ML algorithms evaluated on **Precision-Recall AUC**, added a **business cost-benefit threshold optimizer** that maximizes net dollar savings, and built an **Explainable AI (XAI) module** that tells analysts *why* a transaction was flagged—using a live Streamlit dashboard."

---

## 2. Live Demo Walkthrough (2 Minutes)
1. **Open the Streamlit App (`streamlit run app.py`) -> Tab 1 (Live Transaction Analyzer)**
   - Click **Load Legitimate Purchase** -> Show green `APPROVE` banner and normal profile.
   - Click **Load Borderline Travel** -> Show `CHALLENGE (OTP / 2FA)` or moderate risk score (demonstrates smart friction instead of blindly blocking good travelers!).
   - Click **Load Account Takeover Fraud** -> Show red `BLOCK & ALERT` banner and point to the **Explainable AI (XAI) Risk Drivers** table (e.g., low device trust, spend spike, odd hour, cross-border).
2. **Tab 2 (Batch CSV Fraud Audit)**
   - Click **Scan Sample 150-Tx Batch** -> Show instant KPIs (Blocked, Challenged, Dollar Exposure Protected) and downloadable audit CSV.
3. **Tab 3 (Model Benchmark & ROI)**
   - Point out the table comparing **Unbalanced Logistic Regression** (high accuracy, poor recall!) vs **Balanced Models** + show the **Net Financial Savings Curve**.

---

## 3. Top 10 Viva & IBM Panel Questions (With Simple, Strong Answers)

1. **Q: Why did you choose Fraud Detection out of the 7 topics?**  
   **A:** Financial fraud detection is a core enterprise AI use case (like IBM Safer Payments) that requires handling real-world challenges: severe class imbalance, asymmetric dollar costs, and explainable decisions—not just fitting one classifier on clean balanced data.

2. **Q: Why is Accuracy a bad metric for Fraud Detection?**  
   **A:** Because if 97.3% of transactions are legitimate, a lazy model that predicts "Legitimate" every time still scores 97.3% accuracy while catching 0% of frauds! So we use **Recall**, **Precision**, **F1-Score**, and **PR-AUC** (Precision-Recall Area Under Curve).

3. **Q: How did you handle Class Imbalance?**  
   **A:** Two ways: (1) Using `class_weight="balanced"` during training so the model penalizes missed frauds heavily, and (2) benchmarking minority-class oversampling on the training set only (never leaking test data).

4. **Q: What is the difference between Precision and Recall here?**  
   **A:** **Recall** measures "Out of all real frauds, how many did we catch?" (missing fraud loses money). **Precision** measures "Out of all transactions we blocked, how many were truly fraud?" (false alarms annoy genuine customers).

5. **Q: Why use 3 decision tiers (`APPROVE`, `CHALLENGE OTP`, `BLOCK`) instead of just Yes/No?**  
   **A:** In real banking, borderline transactions (like a loyal customer traveling abroad) shouldn't be hard-blocked immediately—sending an OTP/2FA verifies the user with minimal friction, while extreme scores get blocked immediately.

6. **Q: How did you choose the Decision Threshold instead of using 0.50?**  
   **A:** I ran a threshold sweep from 0.10 to 0.90 computing **Net Savings = Prevented Fraud Amount − (False Positives × $15 Review Cost)** and picked the threshold that maximizes net financial savings.

7. **Q: Why does your dataset use behavioral features instead of anonymous V1–V28 PCA columns?**  
   **A:** Anonymous PCA columns cannot be explained to a customer or fraud analyst. Using behavioral indicators like `amount_to_avg_ratio`, `tx_count_24h`, `distance_from_home_km`, and `device_trust_score` enables human-readable **Explainable AI (XAI)** reason codes.

8. **Q: What is `ColumnTransformer` and why use a scikit-learn `Pipeline`?**  
   **A:** A `Pipeline` bundles preprocessing (median imputation, scaling, one-hot encoding) with the classifier into one saved object. This guarantees zero **data leakage** between train and test splits and identical preprocessing during live inference.

9. **Q: What is `HistGradientBoostingClassifier` vs `RandomForestClassifier`?**  
   **A:** Random Forest builds many independent decision trees in parallel and averages them (bagging). HistGradientBoosting builds trees sequentially where each new tree corrects the errors of previous trees (boosting), often giving stronger accuracy and probability calibration.

10. **Q: How did you verify your code works reliably?**  
    **A:** I wrote automated tests using `pytest` (`tests/test_pipeline.py`) that test dataset integrity, stratified splitting, oversampling, model predictions, batch CSV scoring, and XAI reason outputs.
