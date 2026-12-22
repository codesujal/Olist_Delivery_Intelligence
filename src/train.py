import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "features.csv"
ARTIFACTS_DIR = ROOT / "artifacts"

# Removed purchase_month, seller_hist_orders, route_hist_orders (monotonic time proxies)
BASE_NUMERIC_COLS = [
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
HIST_COLS = ["seller_hist_late_rate", "route_hist_late_rate"]
CAT_COLS = ["primary_category", "customer_state", "seller_state"]

FP_COST = 15.0
FN_COST = 120.0


def find_optimal_threshold(y_true, y_prob, fp_cost=FP_COST, fn_cost=FN_COST):
    thresholds = np.linspace(0.03, 0.50, 95)
    best_t, best_cost = 0.11, float("inf")
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        cost = fp * fp_cost + fn * fn_cost
        if cost < best_cost:
            best_cost = cost
            best_t = float(t)
    return best_t, float(best_cost)


def eval_metrics(name, y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    total_cost = fp * FP_COST + fn * FN_COST
    baseline_cost = y_true.sum() * FN_COST
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    return {
        "model": name,
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "prec": round(float(precision), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "thresh": round(threshold, 2),
        "tp": int(tp),
        "fp": int(fp),
        "savings_brl": round(float(baseline_cost - total_cost), 2),
    }


def make_ohe_pre(num_cols):
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])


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
    df = pd.read_csv(DATA_PATH, parse_dates=["order_purchase_timestamp", "order_approved_at"])
    df = df.sort_values("order_approved_at").reset_index(drop=True)

    n = len(df)
    train_end, val_end = int(n * 0.70), int(n * 0.85)
    train_df, val_df, test_df = df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy()

    y_train = train_df["is_late"].values
    y_val = val_df["is_late"].values
    y_test = test_df["is_late"].values

    print(f"Split late rates -> Train: {y_train.mean()*100:.2f}% | Val: {y_val.mean()*100:.2f}% | Test: {y_test.mean()*100:.2f}%")

    results = []

    # 1. Dummy Baseline
    dummy = DummyClassifier(strategy="prior").fit(train_df[BASE_NUMERIC_COLS], y_train)
    results.append(eval_metrics("Dummy (Prior)", y_test, dummy.predict_proba(test_df[BASE_NUMERIC_COLS])[:, 1], 0.50))

    # 2. Logistic Regression (no hist rates) vs (+ hist rates)
    for label, num_cols in [
        ("LogReg (Base)", BASE_NUMERIC_COLS),
        ("LogReg (+Hist)", BASE_NUMERIC_COLS + HIST_COLS),
    ]:
        pipe = Pipeline([("pre", make_ohe_pre(num_cols)), ("clf", LogisticRegression(max_iter=1000))])
        pipe.fit(train_df[num_cols + CAT_COLS], y_train)
        vp = pipe.predict_proba(val_df[num_cols + CAT_COLS])[:, 1]
        tp = pipe.predict_proba(test_df[num_cols + CAT_COLS])[:, 1]
        tp_cal, _ = calibrate_platt(vp, y_val, tp)
        t_opt, _ = find_optimal_threshold(y_val, calibrate_platt(vp, y_val, vp)[0])
        results.append(eval_metrics(label, y_test, tp_cal, t_opt))

    # 3. LightGBM (one-hot encoded to avoid native cat overfit, no time proxies)
    best_model = None
    best_auc = -1.0
    best_meta = None
    for label, num_cols in [
        ("LightGBM (Base)", BASE_NUMERIC_COLS),
        ("LightGBM (+Hist)", BASE_NUMERIC_COLS + HIST_COLS),
    ]:
        pre = make_ohe_pre(num_cols)
        X_tr = pre.fit_transform(train_df[num_cols + CAT_COLS])
        X_va = pre.transform(val_df[num_cols + CAT_COLS])
        X_te = pre.transform(test_df[num_cols + CAT_COLS])

        lgbm = LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.02,
            num_leaves=15,
            max_depth=4,
            min_child_samples=150,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=10.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        lgbm.fit(
            X_tr, y_train,
            eval_set=[(X_va, y_val)],
            callbacks=[early_stopping(50, verbose=False), log_evaluation(0)],
        )
        vp = lgbm.predict_proba(X_va)[:, 1]
        tp = lgbm.predict_proba(X_te)[:, 1]
        vp_cal, cal = calibrate_platt(vp, y_val, vp)
        tp_cal, _ = calibrate_platt(vp, y_val, tp)
        t_opt, _ = find_optimal_threshold(y_val, vp_cal)
        m = eval_metrics(label, y_test, tp_cal, t_opt)
        results.append(m)
        print(f"{label} best_iteration={lgbm.best_iteration_} | val_auc={roc_auc_score(y_val, vp):.4f} | test_auc={m['roc_auc']:.4f}")
        if m["roc_auc"] > best_auc:
            best_auc = m["roc_auc"]
            best_model = (pre, lgbm, cal)
            best_meta = {"label": label, "num_cols": num_cols, "optimal_threshold": t_opt}

    print("\n=== TEST SET ABLATION (Chronological Holdout, Platt-Calibrated) ===")
    print(pd.DataFrame(results).to_string(index=False))

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pre": best_model[0],
            "model": best_model[1],
            "calibrator": best_model[2],
            "numeric_cols": best_meta["num_cols"],
            "cat_cols": CAT_COLS,
            "optimal_threshold": best_meta["optimal_threshold"],
            "model_name": best_meta["label"],
            "fp_cost": FP_COST,
            "fn_cost": FN_COST,
        },
        ARTIFACTS_DIR / "best_model.joblib",
    )
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved best model ({best_meta['label']}) & metrics -> {ARTIFACTS_DIR}/")


if __name__ == "__main__":
    main()
