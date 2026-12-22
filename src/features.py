import os
import time
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "processed" / "features.csv"

# Features allowed at checkout / order approval time ONLY
FEATURE_COLS = [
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
    "purchase_month",
    "is_weekend",
    "is_same_state",
    "distance_km",
    "seller_hist_orders",
    "seller_hist_late_rate",
    "route_hist_orders",
    "route_hist_late_rate",
    "primary_category",
    "customer_state",
    "seller_state",
]


def get_engine():
    user = os.getenv("PG_USER", "postgres")
    password = quote_plus(os.getenv("PG_PASSWORD", ""))
    host = os.getenv("PG_HOST", "localhost")
    port = os.getenv("PG_PORT", "5432")
    db = os.getenv("PG_DB", "olist_db")
    return create_engine(f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}")


def haversine_km(lat1, lng1, lat2, lng2):
    """Vectorized great-circle distance in kilometers."""
    r = 6371.0
    lat1, lng1, lat2, lng2 = map(np.radians, [lat1, lng1, lat2, lng2])
    dlat = lat2 - lat1
    dlng = lng2 - lng1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlng / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def add_smoothed_historical_rate(df: pd.DataFrame, group_col: str, target_col: str, prefix: str, prior_weight: float = 10.0):
    """
    Leakage-free expanding historical late rate using ONLY strictly earlier orders.
    Uses Laplace/Bayesian smoothing toward the global expanding mean.
    """
    df = df.sort_values("order_approved_at").reset_index(drop=True)

    global_past_sum = df[target_col].cumsum().shift(1).fillna(0.0)
    global_past_cnt = pd.Series(np.arange(len(df)), index=df.index, dtype=float)
    global_prior = np.where(global_past_cnt > 0, global_past_sum / global_past_cnt, 0.08)

    grp = df.groupby(group_col, sort=False)[target_col]
    past_cnt = grp.cumcount().astype(float)
    past_late = grp.cumsum() - df[target_col]

    df[f"{prefix}_hist_orders"] = past_cnt.astype(int)
    df[f"{prefix}_hist_late_rate"] = (past_late + prior_weight * global_prior) / (past_cnt + prior_weight)
    return df


def build_features() -> pd.DataFrame:
    t0 = time.time()
    engine = get_engine()
    try:
        print("1/3 Loading vw_clean_delivered_orders ...")
        orders = pd.read_sql(
            "SELECT * FROM vw_clean_delivered_orders ORDER BY order_approved_at;",
            engine,
        )
        print(f"    Loaded {len(orders):,} orders in {time.time() - t0:.1f}s")

        t1 = time.time()
        print("2/3 Aggregating geolocation centroids ...")
        geo = pd.read_sql(
            """
            SELECT
                geolocation_zip_code_prefix AS zip_prefix,
                AVG(geolocation_lat) AS lat,
                AVG(geolocation_lng) AS lng
            FROM geolocation
            GROUP BY geolocation_zip_code_prefix;
            """,
            engine,
        )
        print(f"    Loaded {len(geo):,} zip centroids in {time.time() - t1:.1f}s")
    finally:
        engine.dispose()

    print("3/3 Engineering checkout-time features ...")
    orders = orders.merge(
        geo.rename(columns={"zip_prefix": "customer_zip_code_prefix", "lat": "cust_lat", "lng": "cust_lng"}),
        on="customer_zip_code_prefix",
        how="left",
    ).merge(
        geo.rename(columns={"zip_prefix": "seller_zip_code_prefix", "lat": "sell_lat", "lng": "sell_lng"}),
        on="seller_zip_code_prefix",
        how="left",
    )

    orders["distance_km"] = haversine_km(
        orders["sell_lat"], orders["sell_lng"], orders["cust_lat"], orders["cust_lng"]
    )
    orders["distance_km"] = orders["distance_km"].fillna(orders["distance_km"].median())

    ts = pd.to_datetime(orders["order_purchase_timestamp"])
    orders["purchase_hour"] = ts.dt.hour
    orders["purchase_dow"] = ts.dt.dayofweek
    orders["purchase_month"] = ts.dt.month
    orders["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    orders["is_same_state"] = (orders["seller_state"] == orders["customer_state"]).astype(int)

    orders["route"] = orders["seller_state"].fillna("UNK") + "_" + orders["customer_state"].fillna("UNK")

    for col in ["avg_weight_g", "avg_volume_cm3", "max_installments", "freight_ratio", "estimated_window_days"]:
        orders[col] = pd.to_numeric(orders[col], errors="coerce")
        orders[col] = orders[col].fillna(orders[col].median())

    orders = add_smoothed_historical_rate(orders, "primary_seller_id", "is_late", "seller", prior_weight=10.0)
    orders = add_smoothed_historical_rate(orders, "route", "is_late", "route", prior_weight=20.0)

    keep_cols = ["order_id", "order_purchase_timestamp", "order_approved_at", "review_score", "is_late"] + FEATURE_COLS
    out_df = orders[keep_cols].copy()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_PATH, index=False)
    print(f"\nSaved {len(out_df):,} rows x {len(out_df.columns)} cols -> {OUT_PATH} ({time.time() - t0:.1f}s total)")
    print(f"Overall late rate: {out_df['is_late'].mean() * 100:.2f}%")
    return out_df


if __name__ == "__main__":
    build_features()
