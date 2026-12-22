-- ============================================================
-- 03_business_kpis.sql
-- Executive KPIs, SLA bottlenecks, review impact & cohorts
-- ============================================================

-- 1. Executive Summary KPIs
SELECT
    COUNT(*) AS total_orders,
    ROUND(SUM(total_order_value), 2) AS total_gmv,
    ROUND(AVG(total_order_value), 2) AS avg_order_value,
    ROUND(100.0 * AVG(is_late), 2) AS late_delivery_pct,
    ROUND(AVG(actual_delivery_days), 2) AS avg_delivery_days,
    ROUND(AVG(review_score), 2) AS avg_review_score,
    ROUND(100.0 * AVG(CASE WHEN review_score <= 2 THEN 1.0 ELSE 0.0 END), 2) AS low_review_pct,
    ROUND(SUM(total_order_value) FILTER (WHERE is_late = 1), 2) AS late_order_gmv
FROM vw_clean_delivered_orders;

-- 2. Monthly Trend: GMV, MoM Growth, Late Rate, 3-Month Rolling Late Rate
WITH monthly AS (
    SELECT
        DATE_TRUNC('month', order_purchase_timestamp)::DATE AS order_month,
        COUNT(*) AS orders,
        ROUND(SUM(total_order_value), 2) AS gmv,
        ROUND(100.0 * AVG(is_late), 2) AS late_pct,
        ROUND(AVG(review_score), 2) AS avg_review
    FROM vw_clean_delivered_orders
    GROUP BY 1
)
SELECT
    order_month,
    orders,
    gmv,
    ROUND(
        100.0 * (gmv - LAG(gmv) OVER (ORDER BY order_month))
        / NULLIF(LAG(gmv) OVER (ORDER BY order_month), 0),
        2
    ) AS mom_gmv_growth_pct,
    late_pct,
    ROUND(
        AVG(late_pct) OVER (ORDER BY order_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW),
        2
    ) AS rolling_3m_late_pct,
    avg_review
FROM monthly
ORDER BY order_month;

-- 3. Business Impact: Late vs On-Time Review Scores & Revenue
SELECT
    CASE WHEN is_late = 1 THEN 'Late' ELSE 'On Time' END AS delivery_status,
    COUNT(*) AS orders,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_orders,
    ROUND(AVG(review_score), 2) AS avg_review_score,
    ROUND(100.0 * AVG(CASE WHEN review_score = 1 THEN 1.0 ELSE 0.0 END), 2) AS one_star_pct,
    ROUND(100.0 * AVG(CASE WHEN review_score <= 2 THEN 1.0 ELSE 0.0 END), 2) AS low_review_pct,
    ROUND(SUM(total_order_value), 2) AS total_gmv
FROM vw_clean_delivered_orders
WHERE review_score IS NOT NULL
GROUP BY 1
ORDER BY delivery_status DESC;

-- 4. Worst Product Categories by Late Rate (min 200 orders)
SELECT
    primary_category,
    COUNT(*) AS orders,
    ROUND(100.0 * AVG(is_late), 2) AS late_pct,
    ROUND(AVG(actual_delivery_days), 2) AS avg_delivery_days,
    ROUND(AVG(delay_days) FILTER (WHERE is_late = 1), 2) AS avg_days_late,
    ROUND(AVG(review_score), 2) AS avg_review,
    RANK() OVER (ORDER BY AVG(is_late) DESC) AS delay_rank
FROM vw_clean_delivered_orders
GROUP BY primary_category
HAVING COUNT(*) >= 200
ORDER BY late_pct DESC
LIMIT 15;

-- 5. Worst Inter-State Shipping Routes (min 150 orders)
SELECT
    seller_state || ' -> ' || customer_state AS route,
    COUNT(*) AS orders,
    ROUND(100.0 * AVG(is_late), 2) AS late_pct,
    ROUND(AVG(actual_delivery_days), 2) AS avg_delivery_days,
    ROUND(AVG(estimated_window_days), 2) AS avg_est_days,
    ROUND(AVG(review_score), 2) AS avg_review
FROM vw_clean_delivered_orders
GROUP BY seller_state, customer_state
HAVING COUNT(*) >= 150
ORDER BY late_pct DESC
LIMIT 15;

-- 6. Worst Sellers by Delay Rate (min 50 orders)
SELECT
    primary_seller_id,
    seller_state,
    COUNT(*) AS orders,
    ROUND(100.0 * AVG(is_late), 2) AS late_pct,
    ROUND(SUM(total_order_value) FILTER (WHERE is_late = 1), 2) AS late_gmv,
    ROUND(AVG(review_score), 2) AS avg_review
FROM vw_clean_delivered_orders
GROUP BY primary_seller_id, seller_state
HAVING COUNT(*) >= 50
ORDER BY late_pct DESC
LIMIT 15;

-- 7. Repeat Customer Rate & First-Order Late Impact (Cohort-style check)
WITH customer_orders AS (
    SELECT
        customer_unique_id,
        order_id,
        is_late,
        order_purchase_timestamp,
        ROW_NUMBER() OVER (PARTITION BY customer_unique_id ORDER BY order_purchase_timestamp) AS order_num,
        COUNT(*) OVER (PARTITION BY customer_unique_id) AS lifetime_orders
    FROM vw_clean_delivered_orders
)
SELECT
    CASE WHEN is_late = 1 THEN 'First Order Late' ELSE 'First Order On Time' END AS first_order_status,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(CASE WHEN lifetime_orders > 1 THEN 1.0 ELSE 0.0 END), 2) AS repeat_rate_pct
FROM customer_orders
WHERE order_num = 1
GROUP BY 1;
