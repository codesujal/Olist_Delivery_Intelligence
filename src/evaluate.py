import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "features.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

NUMERIC_COLS = [
    "estimated_window_days",
    "item_count",
    "seller_count",
    "distinct_product_count",
    "total_item_price",
    "total_freight_value",
    "total_order_value",
    "freight_ratio",
    "avg_weight_g",
    "avg_volume_cm3",
    "max_installments",
    "purchase_hour",
    "purchase_dow",
    "is_weekend",
    "is_same_state",
    "distance_km",
]
CAT_COLS = ["primary_category", "customer_state", "seller_state"]

FP_COST = 15.0
FN_COST = 120.0


def calibrate_platt(val_prob, y_val, target_prob):
    eps = 1e-6
    p_val = np.clip(val_prob, eps, 1 - eps)
    p_tgt = np.clip(target_prob, eps, 1 - eps)
    logit_val = np.log(p_val / (1 - p_val)).reshape(-1, 1)
    logit_tgt = np.log(p_tgt / (1 - p_tgt)).reshape(-1, 1)
    cal = LogisticRegression()
    cal.fit(logit_val, y_val)
    return cal.predict_proba(logit_tgt)[:, 1], cal


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH, parse_dates=["order_purchase_timestamp", "order_approved_at"])
    df = df.sort_values("order_approved_at").reset_index(drop=True)

    n = len(df)
    train_end, val_end = int(n * 0.70), int(n * 0.85)
    train_df, val_df, test_df = df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]

    X_tr, y_tr = train_df[NUMERIC_COLS + CAT_COLS], train_df["is_late"].values
    X_va, y_va = val_df[NUMERIC_COLS + CAT_COLS], val_df["is_late"].values
    X_te, y_te = test_df[NUMERIC_COLS + CAT_COLS], test_df["is_late"].values

    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])
    pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])
    pipe.fit(X_tr, y_tr)

    val_prob = pipe.predict_proba(X_va)[:, 1]
    test_prob = pipe.predict_proba(X_te)[:, 1]
    test_prob_cal, cal = calibrate_platt(val_prob, y_va, test_prob)

    # Save the actual winning model (LogReg Base + Platt calibrator)
    joblib.dump(
        {
            "pipeline": pipe,
            "calibrator": cal,
            "numeric_cols": NUMERIC_COLS,
            "cat_cols": CAT_COLS,
            "model_name": "Logistic Regression (Base, Platt-Calibrated)",
            "fp_cost": FP_COST,
            "fn_cost": FN_COST,
        },
        ARTIFACTS_DIR / "best_model.joblib",
    )

    # 1. ROC & PR Curves
    fpr, tpr, _ = roc_curve(y_te, test_prob_cal)
    prec, rec, _ = precision_recall_curve(y_te, test_prob_cal)
    roc_auc = roc_auc_score(y_te, test_prob_cal)
    pr_auc = average_precision_score(y_te, test_prob_cal)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(fpr, tpr, label=f"LogReg (AUC = {roc_auc:.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Random")
    axes[0].set_title("ROC Curve (Test Holdout)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    axes[1].plot(rec, prec, label=f"LogReg (PR-AUC = {pr_auc:.3f})")
    axes[1].axhline(y_te.mean(), linestyle="--", color="gray", label=f"Baseline ({y_te.mean():.3f})")
    axes[1].set_title("Precision-Recall Curve (Test Holdout)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "roc_pr_curves.png", dpi=150)
    plt.close()

    # 2. Calibration Curve (10 quantile bins)
    bins = pd.qcut(test_prob_cal, q=10, duplicates="drop")
    cal_df = pd.DataFrame({"pred": test_prob_cal, "actual": y_te, "bin": bins}).groupby("bin", observed=True).mean()
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(cal_df["pred"], cal_df["actual"], "o-", label="Platt-Calibrated LogReg")
    lim = max(cal_df["pred"].max(), cal_df["actual"].max()) * 1.1
    ax.plot([0, lim], [0, lim], "--", color="gray", label="Perfect Calibration")
    ax.set_title(f"Calibration Curve (Brier = {brier_score_loss(y_te, test_prob_cal):.4f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Late Rate")
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "calibration_curve.png", dpi=150)
    plt.close()

    # 3. Expected Business Cost vs. Alert Threshold
    thresholds = np.linspace(0.05, 0.40, 71)
    baseline_cost = y_te.sum() * FN_COST
    savings = []
    for t in thresholds:
        y_pred = (test_prob_cal >= t).astype(int)
        _, fp, fn, _ = confusion_matrix(y_te, y_pred).ravel()
        savings.append(baseline_cost - (fp * FP_COST + fn * FN_COST))

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(thresholds, savings, color="#1f77b4", lw=2)
    ax.axhline(0, color="red", linestyle="--", label="Do-Nothing Break-Even (R$ 0)")
    ax.set_title("Net Savings vs. Alert Threshold (FP=R$15, FN=R$120)")
    ax.set_xlabel("Probability Threshold")
    ax.set_ylabel("Savings vs. Do-Nothing (BRL)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "cost_curve.png", dpi=150)
    plt.close()

    # 4. Top Logistic Regression Feature Coefficients
    feat_names = pipe.named_steps["pre"].get_feature_names_out()
    coefs = pd.Series(pipe.named_steps["clf"].coef_[0], index=feat_names)
    top = pd.concat([coefs.nlargest(10), coefs.nsmallest(10)]).sort_values()

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2ca02c" if v < 0 else "#d62728" for v in top.values]
    top.plot(kind="barh", color=colors, ax=ax)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Top Drivers of Late Delivery Risk (LogReg Coefficients)")
    ax.set_xlabel("Log-Odds Impact (Red = Higher Risk, Green = Lower Risk)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "feature_coefficients.png", dpi=150)
    plt.close()

    print(f"Saved winning LogReg model -> {ARTIFACTS_DIR / 'best_model.joblib'}")
    print(f"Saved 4 plots -> {PLOTS_DIR}/")
    print(f"Test ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f} | Brier: {brier_score_loss(y_te, test_prob_cal):.4f}")
    print(f"Best Test Savings: R$ {max(savings):,.2f} at threshold {thresholds[int(np.argmax(savings))]:.2f}")


if __name__ == "__main__":
    main()
