-- Busiest start stations and how many of their trips end somewhere else.
SELECT
    start_station_id,
    COUNT(*) AS trips,
    CAST(SUM(CASE WHEN end_station_id <> start_station_id THEN 1 ELSE 0 END) AS BIGINT) AS trips_leaving
FROM trips
WHERE dt BETWEEN '2026-11-16' AND '2026-11-29'
GROUP BY start_station_id
ORDER BY trips DESC, start_station_id
LIMIT 10
