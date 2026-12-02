-- Per-route operating KPIs for the analysed service day.
-- Distances are straight-line haversine between consecutive stops, so speeds
-- are a lower bound of real track speed but comparable across routes.
WITH legs AS (
    SELECT
        st.trip_id,
        st.arrival_s,
        st.departure_s,
        s.stop_lat AS lat,
        s.stop_lon AS lon,
        lag(s.stop_lat) OVER w AS prev_lat,
        lag(s.stop_lon) OVER w AS prev_lon
    FROM stop_times AS st
    JOIN stops AS s USING (stop_id)
    JOIN trips_active AS t USING (trip_id)
    WINDOW w AS (PARTITION BY st.trip_id ORDER BY st.stop_sequence)
),
trip_stats AS (
    SELECT
        trip_id,
        min(departure_s) AS start_s,
        max(arrival_s) AS end_s,
        sum(
            CASE WHEN prev_lat IS NULL THEN 0 ELSE
                2 * 6371000 * asin(sqrt(
                    pow(sin(radians(lat - prev_lat) / 2), 2)
                    + cos(radians(prev_lat)) * cos(radians(lat))
                    * pow(sin(radians(lon - prev_lon) / 2), 2)
                ))
            END
        ) AS dist_m
    FROM legs
    GROUP BY trip_id
),
joined AS (
    SELECT
        r.route_id,
        r.route_short_name,
        r.mode,
        ts.*,
        ts.start_s BETWEEN 7 * 3600 AND 9 * 3600 - 1 AS is_peak,
        ts.start_s BETWEEN 10 * 3600 AND 15 * 3600 - 1 AS is_offpeak
    FROM trip_stats AS ts
    JOIN trips_active AS t USING (trip_id)
    JOIN routes AS r USING (route_id)
)
SELECT
    route_id,
    route_short_name,
    mode,
    count(*) AS trips,
    min(start_s) AS first_departure_s,
    max(end_s) AS last_arrival_s,
    round(avg(end_s - start_s) / 60.0, 1) AS avg_trip_min,
    round(avg(dist_m) / 1000.0, 2) AS avg_trip_km,
    round(sum(dist_m) / 1000.0, 1) AS vehicle_km,
    round(sum(end_s - start_s) / 3600.0, 1) AS vehicle_hours,
    round(sum(dist_m) / nullif(sum(end_s - start_s), 0) * 3.6, 1) AS speed_kmh,
    round(sum(CASE WHEN is_peak THEN dist_m END)
          / nullif(sum(CASE WHEN is_peak THEN end_s - start_s END), 0) * 3.6, 1)
        AS speed_peak_kmh,
    round(sum(CASE WHEN is_offpeak THEN dist_m END)
          / nullif(sum(CASE WHEN is_offpeak THEN end_s - start_s END), 0) * 3.6, 1)
        AS speed_offpeak_kmh
FROM joined
GROUP BY route_id, route_short_name, mode
ORDER BY mode, route_id
