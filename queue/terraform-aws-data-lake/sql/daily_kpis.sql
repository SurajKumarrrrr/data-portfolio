-- Daily KPIs per trip start date. Filtering on the partition column `dt`
-- lets Athena prune partitions, so a query only scans the days it needs.
SELECT
    dt,
    COUNT(*) AS trips,
    ROUND(AVG(duration_min), 1) AS avg_duration_min,
    ROUND(SUM(price_eur), 2) AS revenue_eur,
    ROUND(100.0 * AVG(CASE WHEN bike_type = 'ebike' THEN 1.0 ELSE 0.0 END), 1) AS ebike_share_pct
FROM trips
WHERE dt BETWEEN '2026-11-16' AND '2026-11-29'
GROUP BY dt
ORDER BY dt
