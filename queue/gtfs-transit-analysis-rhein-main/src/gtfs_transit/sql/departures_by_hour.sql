-- Boardable departures per stop, mode and hour on the analysed service day.
-- The final stop of a trip is excluded: nobody can board there.
WITH st AS (
    SELECT
        st.stop_id,
        st.departure_s,
        st.stop_sequence,
        t.route_id,
        max(st.stop_sequence) OVER (PARTITION BY st.trip_id) AS last_seq
    FROM stop_times AS st
    JOIN trips_active AS t USING (trip_id)
)
SELECT
    st.stop_id,
    r.mode,
    CAST(floor(st.departure_s / 3600) AS INTEGER) AS hour,
    count(*) AS departures
FROM st
JOIN routes AS r USING (route_id)
WHERE st.stop_sequence < st.last_seq
GROUP BY ALL
ORDER BY st.stop_id, r.mode, hour
