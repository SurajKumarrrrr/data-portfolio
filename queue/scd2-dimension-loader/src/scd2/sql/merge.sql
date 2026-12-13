-- SCD Type 2 merge, executed statement by statement inside ONE transaction by loader.py.
-- Parameters: $snapshot_date (DATE), $load_id (INTEGER).
-- The source snapshot is registered by Python as the relation `src_snapshot`.

-- name: stage
-- Normalise the snapshot and hash the Type 2 columns. NULLs get a sentinel so that
-- NULL -> 'x' and '' -> NULL are both detected as changes.
CREATE OR REPLACE TEMP TABLE stg_customer AS
SELECT
    trim(customer_id)                     AS customer_id,
    trim(name)                            AS name,
    nullif(lower(trim(email)), '')        AS email,
    nullif(trim(city), '')                AS city,
    nullif(trim(segment), '')             AS segment,
    md5(concat_ws('|',
        coalesce(nullif(lower(trim(email)), ''), '<null>'),
        coalesce(nullif(trim(city), ''), '<null>'),
        coalesce(nullif(trim(segment), ''), '<null>')
    ))                                    AS row_hash
FROM src_snapshot;

-- name: classify
-- One action per business key, comparing the snapshot with the CURRENT dimension rows.
CREATE OR REPLACE TEMP TABLE stg_actions AS
SELECT
    coalesce(s.customer_id, d.customer_id) AS customer_id,
    CASE
        WHEN d.customer_id IS NULL                    THEN 'new'
        WHEN s.customer_id IS NULL AND d.is_deleted   THEN 'still_deleted'
        WHEN s.customer_id IS NULL                    THEN 'deleted'
        WHEN d.is_deleted                             THEN 'reactivated'
        WHEN s.row_hash <> d.row_hash                 THEN 'changed'
        ELSE 'unchanged'
    END AS action,
    (d.customer_id IS NOT NULL AND s.customer_id IS NOT NULL
        AND s.name IS DISTINCT FROM d.name)        AS name_changed
FROM stg_customer AS s
FULL OUTER JOIN (SELECT * FROM dim_customer WHERE is_current) AS d
    ON s.customer_id = d.customer_id;

-- name: type1_update
-- Type 1 attribute: corrections overwrite the value on every version of the key.
UPDATE dim_customer AS d
SET name = s.name
FROM stg_customer AS s
WHERE d.customer_id = s.customer_id
  AND d.name IS DISTINCT FROM s.name;

-- name: insert_versions
-- New keys, changed keys and keys that came back after a delete get a fresh current version.
INSERT INTO dim_customer
    (customer_id, name, email, city, segment, row_hash,
     valid_from, valid_to, is_current, is_deleted, load_id)
SELECT
    s.customer_id, s.name, s.email, s.city, s.segment, s.row_hash,
    $snapshot_date, DATE '9999-12-31', TRUE, FALSE, $load_id
FROM stg_customer AS s
JOIN stg_actions  AS a ON a.customer_id = s.customer_id
WHERE a.action IN ('new', 'changed', 'reactivated');

-- name: insert_tombstones
-- Keys missing from the full snapshot are soft-deleted: the last known attributes are
-- copied into a current version flagged is_deleted, so history stays queryable.
INSERT INTO dim_customer
    (customer_id, name, email, city, segment, row_hash,
     valid_from, valid_to, is_current, is_deleted, load_id)
SELECT
    d.customer_id, d.name, d.email, d.city, d.segment, d.row_hash,
    $snapshot_date, DATE '9999-12-31', TRUE, TRUE, $load_id
FROM dim_customer AS d
JOIN stg_actions  AS a ON a.customer_id = d.customer_id
WHERE a.action = 'deleted'
  AND d.is_current
  AND d.load_id <> $load_id;

-- name: expire
-- Close the previous current version of every key that received a new version in this load.
UPDATE dim_customer AS d
SET valid_to = $snapshot_date,
    is_current = FALSE
FROM stg_actions AS a
WHERE d.customer_id = a.customer_id
  AND a.action IN ('changed', 'reactivated', 'deleted')
  AND d.is_current
  AND d.load_id <> $load_id;
