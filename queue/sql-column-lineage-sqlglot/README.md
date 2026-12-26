# sql-column-lineage-sqlglot

Column-level lineage for a folder of SQL models, built on [sqlglot](https://github.com/tobymao/sqlglot): a lineage graph, "what breaks if I change this column?" impact analysis, and a CI check that fails a pull request that would break downstream models.

[![CI](https://github.com/SurajKumarrrrr/sql-column-lineage-sqlglot/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajKumarrrrr/sql-column-lineage-sqlglot/actions/workflows/ci.yml)

## Problem

In a warehouse with dozens of SQL models, nobody can say from memory which dashboards depend on `raw.orders.shipping_cost`, or whether renaming a staging column is safe. Table-level lineage (what dbt's DAG gives you) is too coarse: `fct_orders` depends on `stg_orders`, but *which columns*? The result is that people either don't refactor at all, or they find out from a broken dashboard on Monday morning.

This project answers three questions for every column, without running the warehouse:

1. **Trace:** which raw columns is this column computed from, and how (passed through, renamed, transformed, aggregated)?
2. **Impact:** if I change this column, which downstream columns and models are affected, including models that only use it in a `JOIN` or `WHERE`?
3. **Check:** does this pull request remove or retype a column that something downstream still reads?

## Approach

```mermaid
flowchart LR
  A[models/**/*.sql<br/>sources.yml] --> B[parse + table refs<br/>sqlglot.parse]
  B --> C[topological order<br/>of models]
  C --> D[qualify each model against<br/>upstream schemas<br/>expands SELECT *, binds columns]
  D --> E[sqlglot.lineage per output column<br/>through CTEs and subqueries]
  E --> F[(column graph<br/>networkx DiGraph)]
  F --> G[trace / impact /<br/>hygiene reports]
  F --> H[check: base vs PR<br/>errors, warnings, exit code]
  D --> I[verify: rebuild every model<br/>as a DuckDB view, compare schemas]
```

- **Project format:** dbt-like without Jinja. Every `.sql` file under `models/` is one model named after the file; models reference each other by bare name, raw tables as `raw.<table>` and are declared with types in `sources.yml`. The example warehouse (`examples/warehouse/`) has 5 sources and 13 models in staging / intermediate / marts layers, using CTEs, `SELECT *` through CTEs, `i.*` through a join, window-free aggregates, `CASE`, `COALESCE`, and marts joining other marts.
- **Resolution in dependency order:** each model is resolved against the schema of everything upstream of it, so the output columns of `stg_orders` become the schema `fct_orders` is checked against. That is what makes `SELECT *` expansion and unknown-column detection work across files.
- **Edge labels:** each (upstream column → output column) edge is classified as `direct`, `rename`, `transform` or `aggregate`. When several paths link the same pair (e.g. `amount` and `amount / sum(amount) over ()`), the strongest label wins.
- **Filter dependencies:** columns read only in `JOIN`, `WHERE` or `GROUP BY` don't flow into any output but still break the model when removed, so they are tracked separately via sqlglot's scope traversal and included in impact analysis.
- **CI check:** the PR is built the same way as the base. Models that no longer resolve are errors (with the removed column that caused it), models downstream of a broken one are errors, removed or retyped public (mart) columns are warnings, and a public column whose raw inputs changed under the same name is a warning. Exit code 1 on errors (or on warnings with `--strict`), and the Markdown output is meant to be posted as a PR comment.
- **Engine cross-check:** static inference can be confidently wrong, so `verify` creates the sources as empty DuckDB tables, creates every model as a view in order, and compares DuckDB's column names and types with what sqlglot inferred.

## Results

All numbers below come from `make run` on the bundled example warehouse. The SQL models and schema are a hand-written e-commerce example, not a real company's warehouse, so read them as a demonstration of the tool rather than findings about real data. No data rows are needed: lineage is computed from SQL and schemas only.

**Lineage extraction**

| metric | value |
|---|---|
| models / sources | 13 / 5 |
| model columns / source columns | 82 / 28 |
| column edges | 89 (41 direct, 7 rename, 22 transform, 19 aggregate) |
| resolve + lineage time, whole project | 0.15 s |
| longest column path | 7 hops: `raw.order_items.discount_pct` → `stg_order_items.line_revenue` → `int_order_items_enriched.line_revenue` → `int_order_totals.items_revenue` → `fct_orders.order_total` → `dim_customers.lifetime_value` → `mart_country_revenue.avg_lifetime_value` |

Upstream trace of `fct_orders.order_total` (output of `collineage trace`, thick arrows are computed steps):

```mermaid
flowchart LR
  fct_orders_order_total["fct_orders.order_total"]
  int_order_items_enriched_line_revenue["int_order_items_enriched.line_revenue"]
  int_order_totals_items_revenue["int_order_totals.items_revenue"]
  raw_order_items_discount_pct["raw.order_items.discount_pct"]
  raw_order_items_quantity["raw.order_items.quantity"]
  raw_order_items_unit_price["raw.order_items.unit_price"]
  raw_orders_shipping_cost["raw.orders.shipping_cost"]
  stg_order_items_line_revenue["stg_order_items.line_revenue"]
  stg_orders_shipping_cost["stg_orders.shipping_cost"]
  int_order_items_enriched_line_revenue ==>|aggregate| int_order_totals_items_revenue
  int_order_totals_items_revenue ==>|transform| fct_orders_order_total
  raw_order_items_discount_pct ==>|transform| stg_order_items_line_revenue
  raw_order_items_quantity ==>|transform| stg_order_items_line_revenue
  raw_order_items_unit_price ==>|transform| stg_order_items_line_revenue
  raw_orders_shipping_cost -->|direct| stg_orders_shipping_cost
  stg_order_items_line_revenue -->|direct| int_order_items_enriched_line_revenue
  stg_orders_shipping_cost ==>|transform| fct_orders_order_total
  style fct_orders_order_total stroke-width:3px
```

**Impact analysis.** Changing `raw.orders.shipping_cost` affects **10 columns in 5 models**, 9 of them in marts (`fct_orders.order_total`, `mart_revenue_daily.revenue`, `dim_customers.customer_segment`, ...). Changing `raw.orders.status` only touches `status` columns directly, but `dim_customers` and `mart_revenue_daily` filter on it (`where status = 'completed'`). A column-only lineage tool would miss those two models.

**CI check on two example pull requests** (`examples/changes/`, each folder contains only the changed files):

| PR | change | result |
|---|---|---|
| additive | add `email_domain` to `stg_customers` | PASSED (`--strict`): 0 errors, 0 warnings, 1 info |
| breaking | rename `stg_orders.shipping_cost` → `shipping_fee`, drop `status` | FAILED, exit 1: 4 errors. `fct_orders` no longer resolves ("reads removed column(s): stg_orders.shipping_cost, stg_orders.status") and `dim_customers`, `mart_revenue_daily`, `mart_country_revenue` can't be built on top of it |

**Hygiene findings:** 1 source column never read (`raw.orders._loaded_at`), 7 internal model columns nobody downstream reads (e.g. `stg_products.sku`, `stg_payments.paid_at`), and 3 columns with no upstream column at all (all `count(*)`).

**Cross-check against DuckDB:** inferred column names and order match DuckDB for **13/13 models**. Types match for **66/82 columns**. All 16 mismatches are numeric widening that sqlglot's type annotator doesn't model: `DECIMAL * DOUBLE` becomes `DOUBLE` in DuckDB (15 columns derived from `discount_pct`), and `SUM(INTEGER)` becomes `HUGEINT` (1 column). That's why the check treats type changes as warnings, not errors.

## How to run

```bash
make install   # pip install -r requirements.txt
make test      # 33 pytest tests
make run       # writes reports/lineage.json, lineage.md, impact_*.md, check_*.md
```

CLI (`PYTHONPATH=src python -m collineage ...`, or `collineage ...` after `pip install .`):

```bash
collineage build examples/warehouse --out reports --focus fct_orders.order_total
collineage trace examples/warehouse mart_revenue_daily.revenue
collineage impact examples/warehouse raw.orders.status
collineage verify examples/warehouse
# in CI on a real repo: base branch checkout vs PR checkout
collineage check --base ../base-checkout/warehouse --head warehouse --out lineage_comment.md
```

## Project structure

```
src/collineage/
  project.py   load models + sources.yml, table refs (CTE-aware), topological order, PR overlay
  lineage.py   qualify against upstream schemas, per-column lineage, edge kinds, filter refs
  graph.py     networkx column + table graphs: trace, impact, public models, hygiene, stats
  check.py     base vs PR comparison -> errors / warnings / infos
  render.py    JSON, Mermaid (table DAG, column trace), Markdown reports
  verify.py    rebuild models as DuckDB views and compare schemas
  cli.py       build | trace | impact | check | verify
examples/warehouse/       5 sources, 13 models (staging / intermediate / marts)
examples/changes/         additive and breaking example PRs (changed files only)
tests/                    33 tests: parsing, lineage kinds, impact, check, DuckDB, CLI
```

## What I'd do next

- Read a dbt `manifest.json` so compiled SQL from real dbt projects works directly (Jinja, `ref()`, `source()`).
- Emit OpenLineage column-lineage facets so Marquez or DataHub can show the graph.
- Turn the check into a GitHub Action that checks out the base branch and posts the Markdown as a PR comment.
- Map known numeric widening rules per dialect so the DuckDB type mismatches disappear.
- Cache per-model results by file hash so large projects only re-resolve changed models and their descendants.

## Interview notes

- **Why resolve in topological order?** Lineage across files only works if each model is checked against the real output schema of its parents. Processing in dependency order turns the previous model's inferred columns into the next model's schema, which is also what makes `SELECT *` expansion and "unknown column" errors work.
- **Why track filter columns separately?** `WHERE status = 'completed'` doesn't flow into any output column, but dropping `status` still breaks the model. Pure output lineage would report zero impact, so filter and join references are part of impact analysis.
- **Errors vs warnings in the check:** something that can't resolve is a sure breakage, so it fails the build. A removed mart column might be read by a BI tool we can't see, and a type change can be harmless widening, so both are warnings, with `--strict` for teams that want them blocking.
- **Not trusting the static analysis blindly:** the DuckDB cross-check found that sqlglot gets every column name right but 16 of 82 types differ (numeric widening). That result decided how strictly type changes are treated.
- **Trade-off vs running the warehouse:** static analysis is instant (0.15 s for the project) and needs no credentials or data, so it can run on every PR. The cost is that dynamic SQL and macros need to be compiled first; that's why a dbt manifest reader is the next step.
