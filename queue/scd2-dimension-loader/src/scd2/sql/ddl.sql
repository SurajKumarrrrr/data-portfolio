-- Target dimension and audit tables. Safe to run repeatedly.

CREATE SEQUENCE IF NOT EXISTS seq_customer_sk START 1;

CREATE TABLE IF NOT EXISTS dim_customer (
    customer_sk  BIGINT  NOT NULL DEFAULT nextval('seq_customer_sk'),  -- surrogate key
    customer_id  VARCHAR NOT NULL,                                     -- natural / business key
    name         VARCHAR NOT NULL,                                     -- SCD Type 1 (overwrite)
    email        VARCHAR,                                              -- SCD Type 2 (tracked)
    city         VARCHAR,                                              -- SCD Type 2 (tracked)
    segment      VARCHAR,                                              -- SCD Type 2 (tracked)
    row_hash     VARCHAR NOT NULL,                                     -- md5 of Type 2 columns
    valid_from   DATE    NOT NULL,                                     -- inclusive
    valid_to     DATE    NOT NULL DEFAULT DATE '9999-12-31',           -- exclusive
    is_current   BOOLEAN NOT NULL,
    is_deleted   BOOLEAN NOT NULL DEFAULT FALSE,                       -- tombstone version
    load_id      INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS load_audit (
    load_id        INTEGER   NOT NULL,
    snapshot_date  DATE      NOT NULL,
    source_rows    INTEGER   NOT NULL,
    new_keys       INTEGER   NOT NULL,
    changed        INTEGER   NOT NULL,
    deleted        INTEGER   NOT NULL,
    reactivated    INTEGER   NOT NULL,
    unchanged      INTEGER   NOT NULL,
    type1_updates  INTEGER   NOT NULL,
    loaded_at      TIMESTAMP NOT NULL DEFAULT current_timestamp
);
