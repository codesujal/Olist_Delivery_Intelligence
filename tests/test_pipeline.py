from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import FEATURE_COLS, haversine_km


def test_haversine_zero_and_known_distance():
    # Identical coordinates -> 0 km
    assert np.isclose(haversine_km(-23.5505, -46.6333, -23.5505, -46.6333), 0.0, atol=1e-6)
    # Sao Paulo -> Rio de Janeiro is roughly 355–365 km straight-line
    dist = haversine_km(-23.5505, -46.6333, -22.9068, -43.1729)
    assert 350.0 < dist < 370.0


def test_no_post_checkout_leakage_in_features():
    forbidden = {
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "actual_delivery_days",
        "delay_days",
        "review_score",
        "is_late",
    }
    assert forbidden.isdisjoint(set(FEATURE_COLS))


def test_saved_model_artifact_outputs_valid_probability():
    model_path = ROOT / "artifacts" / "best_model.joblib"
    assert model_path.exists(), "Run `python src/evaluate.py` to generate best_model.joblib"

    bundle = joblib.load(model_path)
    sample = pd.DataFrame([{
        "estimated_window_days": 18.0,
        "item_count": 1,
        "seller_count": 1,
        "distinct_product_count": 1,
        "total_item_price": 140.0,
        "total_freight_value": 25.0,
        "total_order_value": 165.0,
        "freight_ratio": 25.0 / 165.0,
        "avg_weight_g": 1200.0,
        "avg_volume_cm3": 8000.0,
        "max_installments": 3,
        "purchase_hour": 14,
        "purchase_dow": 2,
        "is_weekend": 0,
        "is_same_state": 0,
        "distance_km": 450.0,
        "primary_category": "bed_bath_table",
        "customer_state": "RJ",
        "seller_state": "SP",
    }])

    raw_prob = bundle["pipeline"].predict_proba(sample)[:, 1]
    p = np.clip(raw_prob, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    cal_prob = float(bundle["calibrator"].predict_proba(logit)[0, 1])

    assert 0.0 <= cal_prob <= 1.0
