# PostgreSQL Primary Failover & Rollback SOP

## Scope & Preconditions
This Standard Operating Procedure governs planned and unplanned PostgreSQL 16 primary-to-standby failover managed by Patroni across production financial clusters. Before starting, verify that at least two synchronous standbys report `streaming` state with replication lag under 2 MB and that PgBouncer admin credentials are loaded in your terminal session.

## Operational Parameter Matrix
| Parameter | Pre-Failover Baseline | Failover Maintenance Value | Post-Recovery Target | Owner |
| --- | --- | --- | --- | --- |
| `synchronous_commit` | `on` | `remote_write` | `on` | DBA On-Call |
| `pgbouncer_pause_timeout` | `30s` | `15s` | `30s` | Platform SRE |
| `patroni_ttl` | `30s` | `45s` | `30s` | DBA On-Call |
| `archive_timeout` | `60s` | `120s` | `60s` | Storage Ops |

## Execution & Rollback Steps
Step 1: Announce maintenance window in `#incident-bridge` and freeze automated Liquibase schema migrations via CI lock flag `DB_MIGRATION_FREEZE=true`.
Step 2: Drain read-write traffic gracefully by running `pgbouncer -c "PAUSE prod_rw"` on every connection pooler node and confirming active transaction count reaches zero within 15 seconds.
Step 3: Execute controlled switchover using `patronictl -c /etc/patroni.yml switchover --master pg-prod-01 --candidate pg-prod-02 --force`.
Step 4: Validate write availability by inserting a canary row into `ops_heartbeat` and verify `pg_stat_replication` shows the former primary rejoined as an async replica.
Step 5 (Emergency Rollback): If p99 query latency exceeds 250ms for 3 consecutive minutes after switchover, DO NOT run `pg_rewind` manually; instead invoke `patronictl failover --candidate pg-prod-01 --force`, resume poolers with `RESUME prod_rw`, and restore `synchronous_commit=on` only after WAL replay lag drops below 512 KB.
