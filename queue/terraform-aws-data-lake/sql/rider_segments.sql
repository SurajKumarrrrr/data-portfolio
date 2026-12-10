-- Members vs casual riders by bike type: volume, ride length and price.
SELECT
    user_type,
    bike_type,
    COUNT(*) AS trips,
    ROUND(AVG(duration_min), 1) AS avg_duration_min,
    ROUND(AVG(price_eur), 2) AS avg_price_eur
FROM trips
WHERE dt BETWEEN '2026-11-16' AND '2026-11-29'
GROUP BY user_type, bike_type
ORDER BY user_type, bike_type
