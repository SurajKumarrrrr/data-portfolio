-- Headway (gap between consecutive departures) per stop, route and direction.
-- Gaps are computed over the whole day, then summarised for departures
-- inside the analysis window [?, ?) given in seconds after midnight.
WITH deps AS (
    SELECT
        st.stop_id,
        t.route_id,
        t.direction_id,
        st.departure_s,
        st.stop_sequence,
        max(st.stop_sequence) OVER (PARTITION BY st.trip_id) AS last_seq
    FROM stop_times AS st
    JOIN trips_active AS t USING (trip_id)
),
gaps AS (
    SELECT
        stop_id,
        route_id,
        direction_id,
        departure_s,
        departure_s - lag(departure_s) OVER (
            PARTITION BY stop_id, route_id, direction_id ORDER BY departure_s
        ) AS gap_s
    FROM deps
    WHERE stop_sequence < last_seq
)
SELECT
    stop_id,
    route_id,
    direction_id,
    count(*) AS departures,
    median(gap_s) / 60.0 AS median_headway_min,
    max(gap_s) / 60.0 AS max_gap_min
FROM gaps
WHERE departure_s >= ? AND departure_s < ? AND gap_s IS NOT NULL
GROUP BY ALL
ORDER BY stop_id, route_id, direction_id
