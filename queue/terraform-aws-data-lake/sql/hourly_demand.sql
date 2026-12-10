-- Trips by hour of day: shows the commuter peaks used for rebalancing planning.
SELECT
    HOUR(started_at) AS start_hour,
    COUNT(*) AS trips,
    ROUND(AVG(duration_min), 1) AS avg_duration_min
FROM trips
WHERE dt BETWEEN '2026-11-16' AND '2026-11-29'
GROUP BY HOUR(started_at)
ORDER BY start_hour
