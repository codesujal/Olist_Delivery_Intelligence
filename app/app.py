import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "artifacts" / "best_model.joblib"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"
PLOTS_DIR = ROOT / "artifacts" / "plots"
FEATURES_PATH = ROOT / "data" / "processed" / "features.csv"

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

st.set_page_config(
    page_title="Olist Delivery Intelligence",
    layout="wide",
)


@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_reference_data():
    df = pd.read_csv(FEATURES_PATH)
    return {
        "categories": sorted(df["primary_category"].dropna().astype(str).unique().tolist()),
        "cust_states": sorted(df["customer_state"].dropna().astype(str).unique().tolist()),
        "sell_states": sorted(df["seller_state"].dropna().astype(str).unique().tolist()),
        "late_rate": float(df["is_late"].mean()),
        "n_orders": len(df),
    }


def predict_calibrated(bundle, input_df: pd.DataFrame) -> float:
    raw_prob = bundle["pipeline"].predict_proba(input_df)[:, 1]
    eps = 1e-6
    p = np.clip(raw_prob, eps, 1 - eps)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    return float(bundle["calibrator"].predict_proba(logit)[0, 1])


def main():
    st.title("Olist Delivery Intelligence")
    st.caption(
        "Checkout-time late delivery risk engine trained on PostgreSQL-audited Olist orders "
        "(chronological split, Platt-calibrated Logistic Regression)."
    )

    if not MODEL_PATH.exists():
        st.error("Model artifact not found. Run `python src/evaluate.py` first.")
        return

    bundle = load_artifact()
    ref = load_reference_data()

    with st.sidebar:
        st.header("Order Inputs")
        primary_category = st.selectbox("Product Category", ref["categories"], index=0)
        seller_state = st.selectbox(
            "Seller State",
            ref["sell_states"],
            index=ref["sell_states"].index("SP") if "SP" in ref["sell_states"] else 0,
        )
        customer_state = st.selectbox(
            "Customer State",
            ref["cust_states"],
            index=ref["cust_states"].index("RJ") if "RJ" in ref["cust_states"] else 0,
        )
        estimated_window_days = st.slider("Promised Window (days)", 3.0, 60.0, 18.0, 1.0)
        distance_km = st.number_input("Distance (km)", min_value=1.0, max_value=4500.0, value=450.0, step=25.0)
        total_item_price = st.number_input("Item Price (R$)", min_value=1.0, max_value=10000.0, value=140.0, step=10.0)
        total_freight_value = st.number_input("Freight Value (R$)", min_value=0.0, max_value=2000.0, value=25.0, step=5.0)
        item_count = st.number_input("Item Count", min_value=1, max_value=20, value=1, step=1)
        seller_count = st.number_input("Distinct Sellers", min_value=1, max_value=10, value=1, step=1)
        max_installments = st.number_input("Installments", min_value=1, max_value=24, value=3, step=1)
        avg_weight_g = st.number_input("Avg Weight (g)", min_value=10.0, max_value=40000.0, value=1200.0, step=100.0)
        avg_volume_cm3 = st.number_input("Avg Volume (cm³)", min_value=100.0, max_value=300000.0, value=8000.0, step=500.0)
        purchase_hour = st.slider("Purchase Hour", 0, 23, 14)
        day_label = st.selectbox("Day of Week", DAYS, index=2)
        purchase_dow = DAYS.index(day_label)
        threshold = st.slider("Alert Threshold", 0.05, 0.50, 0.32, 0.01)

    total_order_value = total_item_price + total_freight_value
    freight_ratio = total_freight_value / total_order_value if total_order_value > 0 else 0.0

    row = pd.DataFrame([{
        "estimated_window_days": estimated_window_days,
        "item_count": item_count,
        "seller_count": seller_count,
        "distinct_product_count": item_count,
        "total_item_price": total_item_price,
        "total_freight_value": total_freight_value,
        "total_order_value": total_order_value,
        "freight_ratio": freight_ratio,
        "avg_weight_g": avg_weight_g,
        "avg_volume_cm3": avg_volume_cm3,
        "max_installments": max_installments,
        "purchase_hour": purchase_hour,
        "purchase_dow": purchase_dow,
        "is_weekend": int(purchase_dow >= 5),
        "is_same_state": int(seller_state == customer_state),
        "distance_km": distance_km,
        "primary_category": primary_category,
        "customer_state": customer_state,
        "seller_state": seller_state,
    }])

    tab_pred, tab_eval = st.tabs(["Risk Predictor", "Model & Evaluation"])

    with tab_pred:
        prob = predict_calibrated(bundle, row)
        fp_cost = bundle["fp_cost"]
        fn_cost = bundle["fn_cost"]
        expected_loss_ignore = prob * fn_cost

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Late Delivery Risk", f"{prob * 100:.1f}%")
        m2.metric("Dataset Baseline", f"{ref['late_rate'] * 100:.1f}%")
        m3.metric("Expected Loss (No Action)", f"R$ {expected_loss_ignore:.2f}")
        m4.metric("Proactive Action Cost", f"R$ {fp_cost:.2f}")

        if prob >= threshold:
            st.error(
                f"HIGH RISK — Predicted risk ({prob * 100:.1f}%) exceeds alert threshold ({threshold * 100:.0f}%). "
                "Recommended action: buffer promised ETA and send a proactive tracking alert."
            )
        else:
            st.success(
                f"LOW RISK — Predicted risk ({prob * 100:.1f}%) is below alert threshold ({threshold * 100:.0f}%). "
                "Recommended action: standard fulfillment flow."
            )

        st.subheader("Active Order Summary")
        summary_df = pd.DataFrame([
            {"Field": "Route", "Value": f"{seller_state} → {customer_state} ({distance_km:.0f} km)"},
            {"Field": "Category", "Value": primary_category},
            {"Field": "Promised Window", "Value": f"{estimated_window_days:.0f} days"},
            {"Field": "Order Value", "Value": f"R$ {total_order_value:.2f} (freight ratio: {freight_ratio * 100:.1f}%)"},
            {"Field": "Timing", "Value": f"{day_label} at {purchase_hour:02d}:00"},
        ])
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    with tab_eval:
        st.subheader("Chronological Holdout Performance")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Clean Orders", f"{ref['n_orders']:,}")
        c2.metric("Test ROC-AUC", "0.6749")
        c3.metric("Test PR-AUC", "0.1223")
        c4.metric("Brier Score", "0.0640")

        if METRICS_PATH.exists():
            st.markdown("**Model Ablation Comparison (Test Holdout)**")
            metrics_df = pd.DataFrame(json.loads(METRICS_PATH.read_text(encoding="utf-8")))
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        p1, p2 = st.columns(2)
        for col, fname, caption in [
            (p1, "roc_pr_curves.png", "ROC & Precision-Recall Curves"),
            (p2, "calibration_curve.png", "Platt Calibration Curve"),
            (p1, "cost_curve.png", "Net Savings vs. Alert Threshold"),
            (p2, "feature_coefficients.png", "Top LogReg Risk Drivers"),
        ]:
            path = PLOTS_DIR / fname
            if path.exists():
                col.image(str(path), caption=caption, use_container_width=True)


if __name__ == "__main__":
    main()
