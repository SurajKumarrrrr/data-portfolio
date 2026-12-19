# data-vault-duckdb

A metadata-driven **Data Vault 2.0** loader on DuckDB: hash keys, hubs, links and insert-only satellites, plus a business vault with a point-in-time (PIT) table and as-of information marts.

[![CI](https://github.com/SurajKumarrrrr/data-vault-duckdb/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajKumarrrrr/data-vault-duckdb/actions/workflows/ci.yml)

## Problem

Enterprise data warehouses in Germany (banks, insurers, retail, automotive) often use Data Vault, because it handles many source systems, changing attributes and full auditability better than loading straight into a star schema. The hard part is the boring part. Business keys come in messy, extracts get re-delivered, duplicates show up in the same file, attributes change, and analysts still need "what did this customer look like *when they ordered*?".

This project builds a small but complete vault for three simulated source systems (CRM, product catalogue, web shop) and shows that the loading is **idempotent, auditable and correct over time**.

## Approach

```mermaid
flowchart LR
    subgraph Sources["Daily extracts (synthetic)"]
        CRM[crm_customers<br/>CRM]
        PIM[catalog_products<br/>PIM]
        SHOP[shop_orders<br/>SHOP]
    end
    subgraph Staging
        STG["_stage<br/>typed columns<br/>normalised BKs<br/>hash keys + hashdiffs"]
    end
    subgraph Raw["Raw vault (insert-only)"]
        HC[hub_customer]
        HP[hub_product]
        HO[hub_order]
        LOC[link_order_customer]
        LOP[link_order_product]
        SC[sat_customer_crm]
        SPC[sat_product_catalog]
        SO[sat_order_shop]
        SOL[sat_order_line]
    end
    subgraph Business["Business vault and marts"]
        CUR[bv_*_current views]
        PIT[pit_customer]
        MART[mart_order_lines<br/>mart_daily_revenue]
    end
    CRM & PIM & SHOP --> STG --> HC & HP & HO & LOC & LOP & SC & SPC & SO & SOL
    HC & SC --> PIT
    Raw --> CUR --> MART
    PIT -.-> MART
```

**Metadata-driven.** `model.py` declares hubs, links, satellites and which source feeds which entity. DDL, staging SQL and every `INSERT` are generated from that metadata, which is the same idea that dbt packages like AutomateDV/datavault4dbt use. Adding a satellite takes about five lines.

**Hashing conventions** (`hashing.py`):
- Business keys are `UPPER(TRIM(...))`. NULL or empty keys become the unknown member `-1` (guest checkouts still get a stable key and are not dropped).
- Composite keys are joined with `||` before MD5, so `("AB","C")` and `("A","BC")` don't collide.
- Hashdiffs are case-sensitive but trimmed.
- There is a Python reference implementation, and tests assert it produces the **same hashes as the SQL**, so other systems can compute the keys independently.

**Loading rules** (`loader.py`):
- Hubs and links insert only hash keys they haven't seen before.
- Satellites keep the last row per key within a batch, then insert it only if its hashdiff differs from the latest stored version. This is delta detection without updates or deletes.
- Each batch runs as **one transaction** and writes a row per target to `load_audit`.
- Batches must arrive in load-date order. Re-delivering the latest batch is a no-op, and an older batch is rejected instead of silently corrupting history.

**Business vault** (`business_vault.py`):
- `bv_customer_current`, `bv_product_current` and `bv_order_current` show the latest satellite version for each key.
- `pit_customer` has one row per customer per day, pointing at the satellite version valid at the end of that day. "As of" queries become plain equi-joins.
- `mart_order_lines` joins customer attributes **as of the order timestamp** (DuckDB `ASOF JOIN`) *and* current attributes, so the two can be compared.
- `checks.py` generates 18 integrity checks from the model: duplicate keys, malformed hashes, orphan links and satellites, and consecutive unchanged satellite versions.

**Synthetic sources** (`generate.py`, fixed seed): 200 customers and 40 products on day 0, then daily deltas. These include moves and segment changes, unchanged re-sends, an exact duplicate row per CRM file, 10 % of keys with messy formatting (`" c0042 "`), price changes, about 4 % guest orders, and orders re-sent as their status moves from placed to shipped to delivered (or cancelled).

## Results

The numbers below come from `make run` (14 simulated days, seed 42). **The data is synthetic**, so the numbers show how the loader behaves. They are not business findings.

- 6,275 source rows in 42 batches loaded in about 1 s on a laptop-class sandbox (DuckDB in-process).
- **Idempotency:** re-delivering the last day's three extracts inserted **0** rows.
- **Integrity:** **18/18** generated checks passed.

| table | rows |
|---|---:|
| hub_customer | 278 |
| hub_product | 42 |
| hub_order | 849 |
| link_order_customer | 849 |
| link_order_product | 2,157 |
| sat_customer_crm | 360 |
| sat_product_catalog | 67 |
| sat_order_shop | 2,258 |
| sat_order_line | 2,157 |
| pit_customer | 3,328 |
| mart_order_lines | 2,157 |

`hub_customer` has 278 rows: 277 customers plus the unknown member `-1`.

**Delta detection.** "Source rows" is the number of extract rows that touched the satellite. The shop feed has one row per order *line*, so most of the rows not inserted into `sat_order_shop` are repeated order headers. The rest are unchanged re-sends.

| satellite | source rows | rows inserted | not inserted (dupes + unchanged) | avg / max versions per key |
|---|---:|---:|---:|---|
| sat_customer_crm | 431 | 360 | 16.5% | 1.3 / 3 |
| sat_order_line | 5,777 | 2,157 | 62.7% | 1.0 / 1 |
| sat_order_shop | 5,777 | 2,258 | 60.9% | 2.66 / 3 |
| sat_product_catalog | 67 | 67 | 0.0% | 1.595 / 3 |

Order lines never change after they are placed, so `sat_order_line` has exactly one version per line. Status changes produce up to 3 versions in `sat_order_shop` (placed, then shipped, then delivered).

**Why history matters.** Of 2,157 order lines, **112** belong to customers who moved city after ordering, and **74** to customers whose segment changed. Attributing revenue with *current* attributes instead of *as-of-order* attributes shifts revenue between segments (non-cancelled orders):

| segment | revenue as of order (EUR) | revenue with current attributes (EUR) |
|---|---:|---:|
| consumer | 128,651.43 | 127,882.91 |
| corporate | 14,906.82 | 15,414.82 |
| small_business | 33,997.25 | 34,257.77 |
| unknown (guest) | 5,443.62 | 5,443.62 |

Current order status: 629 delivered, 95 shipped, 69 placed, 56 cancelled.

## How to run

```bash
make install        # pip install -r requirements.txt (Python 3.11+)
make test           # 42 pytest tests, no network needed
make lint           # ruff
make run            # 14 days -> data/vault.duckdb and reports/summary.md
```

Explore the result:

```bash
duckdb data/vault.duckdb "SELECT * FROM mart_daily_revenue LIMIT 10"
```

Or from Python:

```python
import duckdb
con = duckdb.connect("data/vault.duckdb")
con.sql("SELECT customer_id, city, segment, load_dts FROM bv_customer_current LIMIT 5").show()
```

## Project structure

```
src/datavault/
  hashing.py         hash key / hashdiff conventions (Python + SQL)
  model.py           hubs, links, satellites, source mappings, generated DDL
  loader.py          staging + generated hub/link/satellite inserts, transactions, audit
  business_vault.py  current views, PIT table, as-of marts
  checks.py          model-generated integrity checks
  generate.py        deterministic simulator of CRM / PIM / shop extracts
  pipeline.py        end-to-end run and Markdown report (CLI)
tests/               42 tests: hashing parity, loading rules, rollback, PIT, checks, e2e
```

## What I'd do next

- **Out-of-order and late-arriving data**: handle backdated batches by inserting into the middle of satellite history (and re-pointing PITs) instead of rejecting them.
- **Record-tracking / effectivity satellites** to capture deletes in source systems and link validity (e.g. an order reassigned to another customer).
- **Multi-active satellites** for things like several addresses per customer.
- Port the generated SQL to **dbt + datavault4dbt** and compare, and run it against Snowflake or Postgres.
- Binary hash keys (`md5_number` / BLOB) to halve storage and speed up joins at scale.

## Interview notes

- **Why Data Vault instead of loading a star schema directly?** Sources are integrated on business keys, history is insert-only and auditable (`load_dts`, `record_source`, `load_audit`), and a new source adds tables instead of changing existing ones. Stars are then built on top as marts.
- **Hash keys:** they're deterministic, so hubs, links and satellites can load in parallel without lookups against sequences. Normalising keys (`" c0042 "` and `C0042` hash the same) is what makes integration work. I test that the Python and SQL implementations agree.
- **Idempotency and safety:** every batch is one transaction, satellites only insert on hashdiff change, and re-delivery inserts 0 rows. An out-of-order batch is rejected loudly rather than writing a wrong history.
- **Metadata-driven:** DDL, loads and integrity checks are all generated from one model definition, so 18 checks came for free and a new satellite is a few lines.
- **PIT and as-of joins:** in this simulation, 112 order lines would be attributed to the wrong city if I joined current attributes. The `ASOF JOIN` and the PIT table make "as it was then" queries correct and cheap.
