# Data Science & Data Engineering Portfolio

Suraj Kumar Ajampudi (SK) · M.Sc. Data Science, Hochschule Fulda · ~2 years Data Engineering experience · Frankfurt am Main

Each project below is a standalone repo with runnable code, tests, CI and a README explaining the problem, approach and results.
Stack across the projects: Python, SQL, pandas/Polars, PySpark, dbt, Airflow, DuckDB/PostgreSQL, Docker, FastAPI, scikit-learn, Streamlit, GitHub Actions.

## Projects

| Project | What it shows | Added |
|---|---|---|
| [db-delay-etl-pipeline](https://github.com/SurajKumarrrrr/db-delay-etl-pipeline) | Idempotent batch ETL for Deutsche Bahn-style train delay data: Python, pandas, DuckDB star schema, punctuality KPIs, CI | 2026-11-16 |
| [sql-interview-case-studies](https://github.com/SurajKumarrrrr/sql-interview-case-studies) | 15 SQL case studies (window functions, cohorts, gaps & islands) on e-commerce data, auto-tested on PostgreSQL + DuckDB | 2026-11-16 |
| [fastapi-churn-prediction-service](https://github.com/SurajKumarrrrr/fastapi-churn-prediction-service) | Churn model (scikit-learn) served via FastAPI + Docker: validated API, tests, CI and a generated model card | 2026-11-17 |
| [dbt-duckdb-ecommerce-analytics](https://github.com/SurajKumarrrrr/dbt-duckdb-ecommerce-analytics) | dbt + DuckDB ELT project: raw → staging → star schema marts for e-commerce, 67 data tests, CI | 2026-11-18 |
| [airflow-energy-price-pipeline](https://github.com/SurajKumarrrrr/airflow-energy-price-pipeline) | Airflow 3 DAG loading German day-ahead power prices (SMARD-style) into DuckDB: idempotent, DST-safe, tested | 2026-11-19 |
| [frankfurt-rent-price-analysis](https://github.com/SurajKumarrrrr/frankfurt-rent-price-analysis) | Rent analysis for Frankfurt-style listings: data cleaning, EDA, Ridge vs gradient boosting, effect recovery | 2026-11-20 |
| [streamlit-retail-kpi-dashboard](https://github.com/SurajKumarrrrr/streamlit-retail-kpi-dashboard) | Interactive Streamlit retail KPI dashboard on DuckDB: parameterised SQL, filters, cached queries, tested | 2026-11-21 |
| [pyspark-batch-taxi-processing](https://github.com/SurajKumarrrrr/pyspark-batch-taxi-processing) | PySpark batch job for NYC-TLC-style taxi trips: data-quality quarantine, broadcast joins, window ranks, partitioned Parquet | 2026-11-22 |
| [data-quality-pandera-checks](https://github.com/SurajKumarrrrr/data-quality-pandera-checks) | Reusable data-quality layer: pandera contracts, cross-table checks, quarantine + failing-row reports, CI gate | 2026-11-23 |
| [kafka-sensor-streaming-pipeline](https://github.com/SurajKumarrrrr/kafka-sensor-streaming-pipeline) | Kafka IoT sensor streaming pipeline: event-time tumbling windows, watermarks, DLQ, idempotent SQLite sink, docker-compose | 2026-11-24 |
| [german-review-sentiment-nlp](https://github.com/SurajKumarrrrr/german-review-sentiment-nlp) | German product-review sentiment: TF-IDF + negation baselines vs a tiny PyTorch Transformer, slice eval | 2026-11-25 |
| [energy-demand-forecasting](https://github.com/SurajKumarrrrr/energy-demand-forecasting) | Day-ahead forecasting of German-style hourly electricity load: naive baselines, SARIMA, gradient boosting, rolling backtest | 2026-11-26 |
| [ab-test-analysis-toolkit](https://github.com/SurajKumarrrrr/ab-test-analysis-toolkit) | A/B testing toolkit: power analysis, z/Welch tests, CUPED, Bayesian Beta-Binomial, SRM checks, peeking simulation | 2026-11-27 |
| [mlflow-experiment-tracking](https://github.com/SurajKumarrrrr/mlflow-experiment-tracking) | Reproducible ML training with MLflow: config-driven experiments, model registry with champion/challenger gate, reports | 2026-11-28 |
| [customer-segmentation-rfm](https://github.com/SurajKumarrrrr/customer-segmentation-rfm) | RFM + KMeans customer segmentation: quintile scoring, k selection, named segments, CRM action profiles | 2026-11-29 |
| [fraud-detection-imbalanced](https://github.com/SurajKumarrrrr/fraud-detection-imbalanced) | Credit-card fraud detection on imbalanced data: SMOTE vs class weights, PR-AUC, cost-based threshold tuning | 2026-11-30 |
| [incremental-api-ingestion](https://github.com/SurajKumarrrrr/incremental-api-ingestion) | Incremental REST API ingestion into DuckDB: watermarks, keyset pagination, retries with backoff, crash-safe resume | 2026-12-01 |
| [gtfs-transit-analysis-rhein-main](https://github.com/SurajKumarrrrr/gtfs-transit-analysis-rhein-main) | GTFS transit analysis for Rhein-Main: headways, coverage, CSA travel-time maps with DuckDB SQL + pandas | 2026-12-02 |
| [polars-vs-pandas-benchmark](https://github.com/SurajKumarrrrr/polars-vs-pandas-benchmark) | Reproducible benchmark of pandas vs Polars vs DuckDB on 7 analytics queries, with cross-engine result validation | 2026-12-03 |
| [delta-lake-local-lakehouse](https://github.com/SurajKumarrrrr/delta-lake-local-lakehouse) | Local Delta Lake lakehouse with delta-rs: bronze/silver/gold, MERGE upserts, time travel, schema evolution | 2026-12-04 |
| [data-contracts-pydantic](https://github.com/SurajKumarrrrr/data-contracts-pydantic) | Versioned data contracts with Pydantic v2: compatibility checker, semver CI gate, DLQ validation, upcasters | 2026-12-05 |
| [cli-data-profiler](https://github.com/SurajKumarrrrr/cli-data-profiler) | Installable Python CLI that profiles CSV/Parquet files into a static HTML report with data-quality alerts and a CI gate | 2026-12-06 |
| [iot-anomaly-detection](https://github.com/SurajKumarrrrr/iot-anomaly-detection) | Anomaly detection on synthetic CNC machine sensor data: seasonality-aware rolling z-scores + Isolation Forest, event-level eval | 2026-12-07 |
| [recommender-system-implicit](https://github.com/SurajKumarrrrr/recommender-system-implicit) | Implicit-feedback product recommender: ALS from scratch in NumPy vs baselines, offline eval (precision@k, NDCG) | 2026-12-08 |
| [postgres-cdc-pipeline](https://github.com/SurajKumarrrrr/postgres-cdc-pipeline) | PostgreSQL change data capture via pgoutput logical replication into a DuckDB analytics sink, exactly-once apply | 2026-12-09 |
| [terraform-aws-data-lake](https://github.com/SurajKumarrrrr/terraform-aws-data-lake) | Terraform AWS data lake (S3, Glue, Athena) with a tested Glue ETL job, policy-as-code tests, checkov + tflint CI | 2026-12-10 |
| [geo-analysis-germany](https://github.com/SurajKumarrrrr/geo-analysis-germany) | GeoPandas analysis of population vs public services per district: spatial joins, accessibility, Moran's I, maps | 2026-12-11 |
| [local-rag-document-qa](https://github.com/SurajKumarrrrr/local-rag-document-qa) | Offline Q&A over German PDFs: pypdf ingestion, BM25 + local LSA embeddings, hybrid RRF retrieval, evaluation set | 2026-12-12 |
| [scd2-dimension-loader](https://github.com/SurajKumarrrrr/scd2-dimension-loader) | SCD Type 2 dimension loader in DuckDB SQL + Python: idempotent loads, deletes, audit log, history reconciliation | 2026-12-13 |
| [data-pipeline-observability](https://github.com/SurajKumarrrrr/data-pipeline-observability) | Pipeline observability in pure Python: run metadata, freshness/volume/duration checks, deduped webhook alerts | 2026-12-14 |
| [feature-store-point-in-time](https://github.com/SurajKumarrrrr/feature-store-point-in-time) | Point-in-time correct mini feature store: DuckDB ASOF joins, SQLite online store, leakage and skew tests | 2026-12-15 |
| [ml-drift-monitoring](https://github.com/SurajKumarrrrr/ml-drift-monitoring) | Batch data & prediction drift monitoring for ML models: PSI, KS, chi² with alert policy, delayed-label checks, CLI gate | 2026-12-16 |
