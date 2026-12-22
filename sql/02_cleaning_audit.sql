-- ============================================================
-- 02_cleaning_audit.sql
-- Data quality audit + clean analytical view for Olist DB
-- ============================================================

-- 1. Row counts across all 9 loaded tables
SELECT 'customers'            AS table_name, COUNT(*) AS row_count FROM customers
UNION ALL SELECT 'sellers',              COUNT(*) FROM sellers
UNION ALL SELECT 'category_translation', COUNT(*) FROM category_translation
UNION ALL SELECT 'products',             COUNT(*) FROM products
UNION ALL SELECT 'orders',               COUNT(*) FROM orders
UNION ALL SELECT 'order_items',          COUNT(*) FROM order_items
UNION ALL SELECT 'order_payments',       COUNT(*) FROM order_payments
UNION ALL SELECT 'order_reviews',        COUNT(*) FROM order_reviews
UNION ALL SELECT 'geolocation',          COUNT(*) FROM geolocation
ORDER BY table_name;

-- 2. Order status distribution & missing timestamps
SELECT
    order_status,
    COUNT(*) AS orders,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_orders,
    COUNT(*) FILTER (WHERE order_approved_at IS NULL)             AS missing_approved,
    COUNT(*) FILTER (WHERE order_delivered_carrier_date IS NULL)  AS missing_carrier,
    COUNT(*) FILTER (WHERE order_delivered_customer_date IS NULL) AS missing_delivered
FROM orders
GROUP BY order_status
ORDER BY orders DESC;

-- 3. Timestamp anomalies in delivered orders
SELECT
    COUNT(*) FILTER (WHERE order_delivered_customer_date < order_purchase_timestamp) AS delivered_before_purchase,
    COUNT(*) FILTER (WHERE order_delivered_customer_date < order_delivered_carrier_date) AS delivered_before_carrier,
    COUNT(*) FILTER (WHERE order_approved_at < order_purchase_timestamp) AS approved_before_purchase,
    COUNT(*) FILTER (WHERE order_estimated_delivery_date <= order_purchase_timestamp) AS est_before_purchase
FROM orders
WHERE order_status = 'delivered';

-- 4. Products missing category or English translation
SELECT
    COUNT(*) AS total_products,
    COUNT(*) FILTER (WHERE p.product_category_name IS NULL) AS missing_category,
    COUNT(*) FILTER (WHERE p.product_category_name IS NOT NULL
                       AND ct.product_category_name_english IS NULL) AS untranslated_category
FROM products p
LEFT JOIN category_translation ct
    ON p.product_category_name = ct.product_category_name;

-- 5. Orders with multiple reviews or duplicate items
SELECT
    COUNT(*) AS orders_with_multiple_reviews
FROM (
    SELECT order_id
    FROM order_reviews
    GROUP BY order_id
    HAVING COUNT(*) > 1
) t;

-- 6. Clean reusable view for downstream analytics & ML
--    - Only delivered orders with valid purchase, approval, and delivery timestamps
--    - Aggregates item-level and payment-level metrics to 1 row per order
--    - Creates binary target: is_late (1 if delivered after estimated date)
DROP VIEW IF EXISTS vw_clean_delivered_orders;

CREATE VIEW vw_clean_delivered_orders AS
WITH item_agg AS (
    SELECT
        oi.order_id,
        COUNT(*) AS item_count,
        COUNT(DISTINCT oi.seller_id) AS seller_count,
        COUNT(DISTINCT oi.product_id) AS distinct_product_count,
        SUM(oi.price) AS total_item_price,
        SUM(oi.freight_value) AS total_freight_value,
        SUM(oi.price + oi.freight_value) AS total_order_value,
        ROUND(
            SUM(oi.freight_value) / NULLIF(SUM(oi.price + oi.freight_value), 0),
            4
        ) AS freight_ratio,
        AVG(p.product_weight_g) AS avg_weight_g,
        AVG(p.product_length_cm * p.product_height_cm * p.product_width_cm) AS avg_volume_cm3,
        MIN(oi.seller_id) AS primary_seller_id,
        COALESCE(MIN(ct.product_category_name_english), MIN(p.product_category_name), 'unknown') AS primary_category
    FROM order_items oi
    LEFT JOIN products p ON oi.product_id = p.product_id
    LEFT JOIN category_translation ct ON p.product_category_name = ct.product_category_name
    GROUP BY oi.order_id
),
payment_agg AS (
    SELECT
        order_id,
        SUM(payment_value) AS total_payment_value,
        MAX(payment_installments) AS max_installments,
        STRING_AGG(DISTINCT payment_type, ',') AS payment_types
    FROM order_payments
    GROUP BY order_id
),
review_agg AS (
    SELECT DISTINCT ON (order_id)
        order_id,
        review_score,
        review_creation_date
    FROM order_reviews
    ORDER BY order_id, review_creation_date DESC
)
SELECT
    o.order_id,
    o.customer_id,
    c.customer_unique_id,
    c.customer_state,
    c.customer_zip_code_prefix,
    ia.primary_seller_id,
    s.seller_state,
    s.seller_zip_code_prefix,
    ia.primary_category,
    o.order_purchase_timestamp,
    o.order_approved_at,
    o.order_delivered_carrier_date,
    o.order_delivered_customer_date,
    o.order_estimated_delivery_date,
    -- Durations in days
    ROUND(EXTRACT(EPOCH FROM (o.order_delivered_customer_date - o.order_purchase_timestamp)) / 86400.0, 2) AS actual_delivery_days,
    ROUND(EXTRACT(EPOCH FROM (o.order_estimated_delivery_date - o.order_approved_at)) / 86400.0, 2) AS estimated_window_days,
    ROUND(EXTRACT(EPOCH FROM (o.order_delivered_customer_date - o.order_estimated_delivery_date)) / 86400.0, 2) AS delay_days,
    -- Binary target (1 = late, 0 = on time)
    CASE WHEN o.order_delivered_customer_date > o.order_estimated_delivery_date THEN 1 ELSE 0 END AS is_late,
    ia.item_count,
    ia.seller_count,
    ia.distinct_product_count,
    ia.total_item_price,
    ia.total_freight_value,
    ia.total_order_value,
    ia.freight_ratio,
    ia.avg_weight_g,
    ia.avg_volume_cm3,
    pa.total_payment_value,
    pa.max_installments,
    pa.payment_types,
    ra.review_score
FROM orders o
JOIN customers c ON o.customer_id = c.customer_id
JOIN item_agg ia ON o.order_id = ia.order_id
LEFT JOIN sellers s ON ia.primary_seller_id = s.seller_id
LEFT JOIN payment_agg pa ON o.order_id = pa.order_id
LEFT JOIN review_agg ra ON o.order_id = ra.order_id
WHERE o.order_status = 'delivered'
  AND o.order_approved_at IS NOT NULL
  AND o.order_delivered_customer_date IS NOT NULL
  AND o.order_delivered_customer_date >= o.order_purchase_timestamp;

SELECT COUNT(*) AS clean_delivered_orders FROM vw_clean_delivered_orders;
