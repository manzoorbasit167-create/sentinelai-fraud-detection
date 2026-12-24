"""Model training, imbalanced learning benchmark, threshold optimization, and plot export."""

from __future__ import annotations

import os
import json
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / ".mpl_cache"))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    DATA_PATH,
    FALSE_POSITIVE_REVIEW_COST,
    FEATURE_NAMES,
    METRICS_PATH,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    PLOTS_DIR,
    RANDOM_STATE,
)
from src.data_generator import generate_transactions_dataset
from src.preprocess import (
    build_preprocessor,
    load_dataset,
    make_train_test_split,
    resample_minority_training_data,
)

sns.set_theme(style="whitegrid", context="notebook")


def _save_fig(fig: plt.Figure, filename: str, plots_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(plots_dir / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _build_candidate_models() -> dict[str, tuple[Pipeline, bool]]:
    """Return candidate sklearn pipelines mapped to (pipeline, scale_numeric)."""
    return {
        "Logistic Regression": (
            Pipeline([
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]),
            True,
        ),
        "Decision Tree": (
            Pipeline([
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=8,
                        min_samples_leaf=15,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]),
            False,
        ),
        "Random Forest": (
            Pipeline([
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=140,
                        max_depth=14,
                        min_samples_leaf=5,
                        class_weight="balanced_subsample",
                        n_jobs=1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]),
            False,
        ),
        "HistGradientBoosting": (
            Pipeline([
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=140,
                        learning_rate=0.07,
                        max_depth=7,
                        min_samples_leaf=20,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]),
            False,
        ),
    }


def compute_threshold_economics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    review_cost: float = FALSE_POSITIVE_REVIEW_COST,
) -> tuple[pd.DataFrame, float]:
    """Sweep probability thresholds and compute net savings vs. naive no-model baseline."""
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)
    total_fraud_exposure = float(amounts[y_true == 1].sum())

    rows = []
    for thr in thresholds:
        preds = (y_prob >= thr).astype(int)
        tp_mask = (y_true == 1) & (preds == 1)
        fn_mask = (y_true == 1) & (preds == 0)
        fp_count = int(((y_true == 0) & (preds == 1)).sum())

        prevented_loss = float(amounts[tp_mask].sum())
        missed_loss = float(amounts[fn_mask].sum())
        fp_cost = float(fp_count * review_cost)
        net_savings = prevented_loss - fp_cost

        rows.append(
            {
                "threshold": float(thr),
                "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
                "false_positives": fp_count,
                "prevented_loss_usd": round(prevented_loss, 2),
                "missed_loss_usd": round(missed_loss, 2),
                "review_cost_usd": round(fp_cost, 2),
                "net_savings_usd": round(net_savings, 2),
                "total_fraud_exposure_usd": round(total_fraud_exposure, 2),
            }
        )

    sweep_df = pd.DataFrame(rows)
    best_row = sweep_df.loc[sweep_df["net_savings_usd"].idxmax()]
    return sweep_df, float(best_row["threshold"])


def train_and_evaluate_all(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
    metrics_path: Path = METRICS_PATH,
    plots_dir: Path = PLOTS_DIR,
) -> dict:
    """Train all models, compare class-imbalance handling, export plots & best pipeline."""
    if not data_path.exists():
        generate_transactions_dataset(output_path=data_path)

    df = load_dataset(data_path)
    X_train, X_test, y_train, y_test = make_train_test_split(df)
    test_amounts = X_test["transaction_amount"].to_numpy()

    # Demonstrate imbalance lesson: Unbalanced Logistic Regression vs Balanced Models
    unbalanced_lr = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=True)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    unbalanced_lr.fit(X_train, y_train)
    unbal_pred = unbalanced_lr.predict(X_test)
    unbal_prob = unbalanced_lr.predict_proba(X_test)[:, 1]
    imbalance_comparison = {
        "unbalanced_lr": {
            "accuracy": round(float(accuracy_score(y_test, unbal_pred)), 4),
            "precision": round(float(precision_score(y_test, unbal_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, unbal_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, unbal_pred, zero_division=0)), 4),
            "pr_auc": round(float(average_precision_score(y_test, unbal_prob)), 4),
        }
    }

    # Also evaluate Oversampled Random Forest variant on training fold for documentation insight
    X_res, y_res = resample_minority_training_data(X_train, y_train, target_fraud_ratio=0.25)
    oversampled_rf = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=False)),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=120,
                max_depth=14,
                min_samples_leaf=5,
                n_jobs=1,
                random_state=RANDOM_STATE,
            ),
        ),
    ])
    print("Training oversampled RF comparison...", flush=True)
    oversampled_rf.fit(X_res, y_res)
    os_pred = oversampled_rf.predict(X_test)
    os_prob = oversampled_rf.predict_proba(X_test)[:, 1]
    imbalance_comparison["oversampled_rf"] = {
        "accuracy": round(float(accuracy_score(y_test, os_pred)), 4),
        "precision": round(float(precision_score(y_test, os_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, os_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, os_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_test, os_prob)), 4),
    }

    candidates = _build_candidate_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    model_results: list[dict] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    test_probs: dict[str, np.ndarray] = {}

    for name, (pipe, _) in candidates.items():
        print(f"Benchmarking {name} (5-fold CV + fit)...", flush=True)
        cv_res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
            n_jobs=1,
        )
        cv_roc = cv_res["test_roc_auc"]
        cv_pr = cv_res["test_pr_auc"]
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.50).astype(int)

        fitted_pipelines[name] = pipe
        test_probs[name] = prob

        model_results.append(
            {
                "model": name,
                "accuracy": round(float(accuracy_score(y_test, pred)), 4),
                "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
                "pr_auc": round(float(average_precision_score(y_test, prob)), 4),
                "cv_roc_auc_mean": round(float(cv_roc.mean()), 4),
                "cv_pr_auc_mean": round(float(cv_pr.mean()), 4),
            }
        )

    results_df = pd.DataFrame(model_results).sort_values(
        by=["pr_auc", "f1", "roc_auc"], ascending=False
    )
    best_model_name = str(results_df.iloc[0]["model"])
    best_pipeline = fitted_pipelines[best_model_name]
    best_prob = test_probs[best_model_name]

    # Threshold & cost-benefit sweep for best model
    sweep_df, optimal_threshold = compute_threshold_economics(
        y_test.to_numpy(), best_prob, test_amounts
    )
    optimal_preds = (best_prob >= optimal_threshold).astype(int)
    optimal_cm = confusion_matrix(y_test, optimal_preds)
    optimal_row = sweep_df.loc[sweep_df["threshold"] == optimal_threshold].iloc[0].to_dict()

    # Permutation Feature Importance on PR-AUC
    print(f"Computing permutation importance for {best_model_name}...", flush=True)
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=3,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    feat_imp_df = pd.DataFrame(
        {
            "feature": FEATURE_NAMES,
            "importance": np.round(perm.importances_mean, 4),
            "std": np.round(perm.importances_std, 4),
        }
    ).sort_values(by="importance", ascending=False)

    # Save Plots
    # Plot 05: Model Comparison
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    plot_metrics = results_df.melt(
        id_vars="model",
        value_vars=["precision", "recall", "f1", "roc_auc", "pr_auc"],
        var_name="Metric",
        value_name="Score",
    )
    sns.barplot(data=plot_metrics, x="model", y="Score", hue="Metric", ax=ax, palette="viridis")
    ax.set_title("Model Benchmark Across Fraud Detection Metrics (Test Set)", fontweight="bold", pad=12)
    ax.set_xlabel("")
    ax.set_ylim(0, 1.12)
    ax.legend(title="Metric", ncol=5, loc="upper center")
    _save_fig(fig, "05_model_comparison.png", plots_dir)

    # Plot 06: Confusion Matrix at Optimal Threshold
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    sns.heatmap(
        optimal_cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Legitimate (0)", "Fraud (1)"],
        yticklabels=["Legitimate (0)", "Fraud (1)"],
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(
        f"Confusion Matrix: {best_model_name}\n(Optimal Business Threshold = {optimal_threshold:.2f})",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    _save_fig(fig, "06_confusion_matrix.png", plots_dir)

    # Plot 07: ROC and PR Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.0))
    for name, prob in test_probs.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        roc_val = roc_auc_score(y_test, prob)
        ax1.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_val:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, prob)
        pr_val = average_precision_score(y_test, prob)
        ax2.plot(rec, prec, lw=2, label=f"{name} (PR-AUC = {pr_val:.3f})")

    ax1.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
    ax1.set_title("ROC Curves", fontweight="bold")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.legend(loc="lower right", fontsize=8.5)

    baseline_rate = float(y_test.mean())
    ax2.axhline(baseline_rate, color="gray", linestyle="--", label=f"No-Skill ({baseline_rate:.3f})")
    ax2.set_title("Precision-Recall Curves (Imbalanced Benchmark)", fontweight="bold")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    _save_fig(fig, "07_roc_and_pr_curves.png", plots_dir)

    # Plot 08: Permutation Feature Importance
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ordered_fi = feat_imp_df.sort_values(by="importance", ascending=True)
    colors = ["#1E88E5" if v > 0 else "#90A4AE" for v in ordered_fi["importance"]]
    ax.barh(ordered_fi["feature"], ordered_fi["importance"], color=colors)
    ax.set_title(
        f"Permutation Feature Importance ({best_model_name}, PR-AUC Drop)",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Mean PR-AUC Drop When Feature Shuffled")
    _save_fig(fig, "08_feature_importance.png", plots_dir)

    # Plot 09: Threshold Cost-Benefit Curve
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.plot(
        sweep_df["threshold"],
        sweep_df["net_savings_usd"],
        marker="o",
        lw=2.5,
        color="#2E7D32",
        label="Net Fraud Savings ($)",
    )
    ax.axvline(
        optimal_threshold,
        color="#E53935",
        linestyle="--",
        lw=1.8,
        label=f"Optimal Threshold = {optimal_threshold:.2f} (${optimal_row['net_savings_usd']:,.0f})",
    )
    ax.set_title("Business Cost-Benefit Analysis Across Decision Thresholds", fontweight="bold", pad=12)
    ax.set_xlabel("Fraud Probability Decision Threshold")
    ax.set_ylabel("Net Savings ($) = Prevented Fraud - Alert Review Cost")
    ax.legend()
    _save_fig(fig, "09_threshold_cost_curve.png", plots_dir)

    # Save trained pipeline and metadata
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_path)

    metadata = {
        "best_model": best_model_name,
        "optimal_threshold": optimal_threshold,
        "challenge_threshold": round(min(0.25, optimal_threshold * 0.6), 2),
        "features": FEATURE_NAMES,
        "false_positive_review_cost_usd": FALSE_POSITIVE_REVIEW_COST,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    metrics_payload = {
        "dataset_split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_fraud_count": int(y_train.sum()),
            "test_fraud_count": int(y_test.sum()),
        },
        "best_model": best_model_name,
        "optimal_threshold": optimal_threshold,
        "optimal_operating_point": {
            **optimal_row,
            "accuracy": round(float(accuracy_score(y_test, optimal_preds)), 4),
            "confusion_matrix": optimal_cm.tolist(),
        },
        "imbalance_comparison": imbalance_comparison,
        "models": results_df.to_dict(orient="records"),
        "threshold_sweep": sweep_df.to_dict(orient="records"),
        "feature_importance": feat_imp_df.to_dict(orient="records"),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


if __name__ == "__main__":
    summary = train_and_evaluate_all()
    best = summary["models"][0]
    opt = summary["optimal_operating_point"]
    print(
        f"Best Model: {summary['best_model']} | PR-AUC: {best['pr_auc']:.4f} | "
        f"ROC-AUC: {best['roc_auc']:.4f} | Optimal Threshold: {summary['optimal_threshold']:.2f} | "
        f"Net Savings on Test Set: ${opt['net_savings_usd']:,.2f}"
    )
