import io
import os
from pathlib import Path

import pandas as pd
import psycopg2
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
SCHEMA_FILE = ROOT / "sql" / "01_schema.sql"

# Load order respects foreign key dependencies
TABLES = [
    ("customers", "olist_customers_dataset.csv"),
    ("sellers", "olist_sellers_dataset.csv"),
    ("category_translation", "product_category_name_translation.csv"),
    ("products", "olist_products_dataset.csv"),
    ("orders", "olist_orders_dataset.csv"),
    ("order_items", "olist_order_items_dataset.csv"),
    ("order_payments", "olist_order_payments_dataset.csv"),
    ("order_reviews", "olist_order_reviews_dataset.csv"),
    ("geolocation", "olist_geolocation_dataset.csv"),
]

ZIP_COLS = {
    "customer_zip_code_prefix",
    "seller_zip_code_prefix",
    "geolocation_zip_code_prefix",
}

INT_COLS = {
    "product_name_lenght",
    "product_description_lenght",
    "product_photos_qty",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
    "order_item_id",
    "payment_sequential",
    "payment_installments",
    "review_score",
}


def get_conn():
    return psycopg2.connect(
        host=os.getenv("PG_HOST", "localhost"),
        port=os.getenv("PG_PORT", "5432"),
        dbname=os.getenv("PG_DB", "olist_db"),
        user=os.getenv("PG_USER", "postgres"),
        password=os.getenv("PG_PASSWORD", ""),
    )


def load_table(cur, table_name: str, csv_name: str):
    path = RAW_DIR / csv_name
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV: {path}")

    df = pd.read_csv(path, dtype={col: str for col in ZIP_COLS})

    # Keep zip codes zero-padded to 5 characters
    for col in ZIP_COLS:
        if col in df.columns:
            df[col] = df[col].str.strip().str.zfill(5)

    # Convert nullable float-parsed ints cleanly to pandas Int64 so COPY gets integers, not "10.0"
    for col in INT_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    # Strip embedded newlines in text fields that break raw CSV COPY
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].apply(
            lambda x: x.replace("\r", " ").replace("\n", " ") if isinstance(x, str) else x
        )

    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False, na_rep="")
    buf.seek(0)

    cols = ", ".join(df.columns)
    cur.copy_expert(
        f"COPY {table_name} ({cols}) FROM STDIN WITH (FORMAT CSV, NULL '')",
        buf,
    )
    print(f"Loaded {len(df):>10,} rows -> {table_name}")


def main():
    conn = get_conn()
    try:
        with conn:
            with conn.cursor() as cur:
                print("Applying schema from sql/01_schema.sql ...")
                cur.execute(SCHEMA_FILE.read_text(encoding="utf-8"))
                for table_name, csv_name in TABLES:
                    load_table(cur, table_name, csv_name)
        print("\nDone! All 9 tables loaded into PostgreSQL.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
