# Debezium CDC Replication Lag & Binlog Troubleshooting

## Overview
Change Data Capture (CDC) streams MySQL 8.0 row-based binlogs into Kafka topics (`cdc.orders.*`) for downstream analytics and search indexing.

## Diagnostic Codes
| Code | Layer | Root Cause | Action |
| --- | --- | --- | --- |
| CDC_LAG_504 | Connector | Large single-transaction DDL (`ALTER TABLE` without pt-osc) stalled binlog reader | Pause non-critical sinks and set `max.batch.size=4096` with `poll.interval.ms=200` |
| CDC_GTID_611 | MySQL Source | Purged binlog segment before connector offset commit (`gtid_purged` gap) | Execute incremental snapshot via signal table `debezium_signal` with mode `execute-snapshot` |
| CDC_AVRO_422 | SchemaRegistry | Incompatible column default removal broke BACKWARD Avro compatibility | Restore default value in schema v+1 or register under new subject suffix |

## Key Metrics
Track `MilliSecondsBehindSource` and `QueueRemainingCapacity` before performing primary failover.
