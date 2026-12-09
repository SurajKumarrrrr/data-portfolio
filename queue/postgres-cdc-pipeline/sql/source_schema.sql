-- OLTP source schema for a small web shop (the system we capture changes from).
-- Requires: wal_level = logical (see docker-compose.yml).

DROP TABLE IF EXISTS shop.orders;
DROP TABLE IF EXISTS shop.customers;
CREATE SCHEMA IF NOT EXISTS shop;

CREATE TABLE shop.customers (
    customer_id  BIGSERIAL PRIMARY KEY,
    full_name    TEXT        NOT NULL,
    city         TEXT        NOT NULL,
    is_business  BOOLEAN     NOT NULL DEFAULT FALSE,
    created_at   TIMESTAMPTZ NOT NULL
);

CREATE TABLE shop.orders (
    order_id     BIGSERIAL PRIMARY KEY,
    customer_id  BIGINT        NOT NULL REFERENCES shop.customers (customer_id),
    status       TEXT          NOT NULL
        CHECK (status IN ('pending', 'paid', 'shipped', 'delivered', 'cancelled')),
    amount_eur   NUMERIC(10, 2) NOT NULL,
    notes        TEXT,
    created_at   TIMESTAMPTZ   NOT NULL,
    updated_at   TIMESTAMPTZ   NOT NULL
);

-- Store long notes out of line without compression so updates that do not touch them
-- produce "unchanged TOAST" markers in the replication stream (the sink must handle that).
ALTER TABLE shop.orders ALTER COLUMN notes SET STORAGE EXTERNAL;
