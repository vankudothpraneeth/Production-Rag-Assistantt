# Robot Data Platform Overview

## Ingestion

Robots stream telemetry to the data platform over MQTT, publishing joint states, battery levels, and task events every second. An ingestion service validates each message against a schema and writes it to partitioned storage.

## Storage Layers

Raw telemetry lands in object storage partitioned by date and robot identifier. Cleaned, deduplicated records are loaded into the warehouse, where analysts query them with SQL for fleet reporting and reliability analysis.

## Data Quality Checks

Hourly data quality jobs check for missing intervals, duplicate messages, and out-of-range sensor values. Records that fail validation are quarantined with a reason code instead of being silently dropped.

## Retention

Raw telemetry is retained for 13 months to support year-over-year comparisons. Aggregated hourly summaries are kept indefinitely, while camera images are retained for 30 days unless attached to an incident report.

## Access Control

Analysts access warehouse data through role-based permissions. Customer-identifiable fields are masked by default, and every query against production tables is logged with the user and timestamp.

## Dashboards

The fleet health dashboard refreshes every five minutes and shows task throughput, charging time, and fault counts per robot. Reliability engineers use it to spot degrading components before they fail.
