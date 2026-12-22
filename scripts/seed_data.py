"""Deterministic generator for the simulated enterprise knowledge base and Dev/Holdout eval sets."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.schemas.eval import EvalCategory, EvalSample  # noqa: E402

DOCS_DIR = ROOT_DIR / "data" / "docs"
EVAL_DIR = ROOT_DIR / "data" / "eval_sets"

ENTERPRISE_DOCS: list[dict[str, str]] = [
    # --- 1. Terminology & Error Code Docs (8 docs) ---
    {
        "doc_id": "doc_01_gateway_errors",
        "title": "API Gateway Error Code Reference (ERR_GW Series)",
        "body": """# API Gateway Error Code Reference (ERR_GW Series)

## Overview
Edge API Gateway enforces tenant quotas, mTLS handshake validation, and circuit breaking across all North-South HTTP/2 routes.

## Error Codes
| Code | HTTP | Sub-Component | Root Cause | Immediate Remediation |
| --- | --- | --- | --- | --- |
| ERR_GW_4291 | 429 | TokenBucketLimiter | Tenant burst bucket exhausted (>200 req/s per POP) | Increase `X-Quota-Burst` override or enable adaptive backoff with `Retry-After` jitter |
| ERR_GW_5024 | 502 | UpstreamPool | Upstream keep-alive socket reset during TLS 1.3 renegotiation | Set `upstream_keepalive_timeout=55s` below ALB idle timeout (60s) |
| ERR_GW_4950 | 495 | MTLSValidator | Client leaf certificate missing `OID 1.3.6.1.5.5.7.3.2` clientAuth EKU | Re-issue workload cert via internal PKI profile `svc-mtls-v2` |

## Headers & Telemetry
Gateway injects `X-Edge-Trace-ID` and `X-RateLimit-Bucket` on every rejected call for rapid log correlation in Loki.
""",
    },
    {
        "doc_id": "doc_02_kms_rotation",
        "title": "KMS Envelope Key Rotation & HSM Fault Codes",
        "body": """# KMS Envelope Key Rotation & HSM Fault Codes

## Overview
Central Key Management Service (KMS) rotates Data Encryption Keys (DEKs) every 90 days using dual-epoch wrapping under CloudHSM Master Keys (CMKs).

## Fault Catalog
| Code | Severity | Description | Mitigation |
| --- | --- | --- | --- |
| KMS_ROT_903 | P1 | Dual-epoch grace window expired while legacy workers still cache `v1` DEK | Trigger `kmsctl epoch-extend --window 24h` and recycle stale pods |
| KMS_HSM_712 | P1 | PKCS#11 session pool saturation on HSM slot 0 | Raise `hsm_max_sessions` from 64 to 128 and enable local DEK cache TTL=300s |
| KMS_ACL_4038 | P2 | Service account lacks `kms:ReEncryptFrom` permission on target CMK alias | Bind IAM policy `kms-envelope-writer` to workload identity |

## Audit Notes
All envelope unwrap calls emit `kms_unwrap_latency_ms` histograms tagged by `key_epoch`.
""",
    },
    {
        "doc_id": "doc_03_cdc_pipeline",
        "title": "Debezium CDC Replication Lag & Binlog Troubleshooting",
        "body": """# Debezium CDC Replication Lag & Binlog Troubleshooting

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
""",
    },
    {
        "doc_id": "doc_04_sso_saml_oidc",
        "title": "Enterprise SSO SAML 2.0 & OIDC Assertion Diagnostics",
        "body": """# Enterprise SSO SAML 2.0 & OIDC Assertion Diagnostics

## Overview
Identity Broker bridges corporate Okta/ADFS Identity Providers (IdPs) with internal OAuth2/OIDC microservices.

## Assertion Failure Codes
| Code | Protocol | Symptom | Resolution |
| --- | --- | --- | --- |
| SAML_AUD_401 | SAML 2.0 | `<AudienceRestriction>` URI mismatch (`https://sso.corp/sp` vs `https://sso.corp/sp/v2`) | Align SP EntityID in IdP metadata XML and clear IdP metadata cache |
| SAML_SKEW_408 | SAML 2.0 | `NotBefore` timestamp rejected due to clock drift > 120 seconds | Sync NTP daemon (`chronyc makestep`) and configure `allowed_clock_skew_sec=180` |
| OIDC_PKCE_4007 | OIDC | `code_verifier` SHA-256 digest does not match authorization request `code_challenge` | Enforce `S256` method and disable double-URL encoding on callback proxy |

## Token Binding
Access tokens carry `amr=["mfa","hwk"]` claims when hardware FIDO2 verification is enforced.
""",
    },
    {
        "doc_id": "doc_05_container_oom_cgroups",
        "title": "Kubernetes Container OOMKill & cgroups v2 Diagnostics",
        "body": """# Kubernetes Container OOMKill & cgroups v2 Diagnostics

## Overview
Production workloads run on containerd with Linux cgroups v2 memory accounting (`memory.high` throttling and `memory.max` hard limits).

## Kernel & Runtime Signals
| Signal / Code | Meaning | Root Cause | Fix |
| --- | --- | --- | --- |
| OOM_CGRP_137 | Exit code 137 (SIGKILL) | Container RSS + page cache exceeded `memory.max` limit | Inspect `memory.events` (`oom_kill`), set JVM `-XX:MaxRAMPercentage=70.0`, raise pod memory limit |
| PSI_MEM_88 | Memory pressure stall > 25% | Aggressive reclaim under tight `memory.high` causing tail-latency spikes | Increase `memory.high` to 90% of `memory.max` or disable swapiness |
| PID_MAX_412 | `pthread_create` EAGAIN | Pod exceeded `podPidsLimit=1024` due to leaked gRPC worker threads | Cap thread pool size and enable idle thread eviction (`keepAliveTime=30s`) |

## Verification
Check `dmesg -T | grep -i oom-killer` on the worker node to confirm cgroup path.
""",
    },
    {
        "doc_id": "doc_06_raft_etcd_quorum",
        "title": "etcd Raft Consensus & Quorum Recovery Reference",
        "body": """# etcd Raft Consensus & Quorum Recovery Reference

## Overview
Control-plane metadata clusters rely on 5-node etcd v3.5 Raft groups deployed across three Availability Zones (AZ-a, AZ-b, AZ-c).

## Raft Anomaly Codes
| Code | State | Cause | Recovery |
| --- | --- | --- | --- |
| RAFT_TERM_302 | Leader Churn | Disk fsync p99 > 50ms caused heartbeat timeout (`--heartbeat-interval=100ms`) | Move WAL directory to dedicated NVMe IOPS volume and tune `--election-timeout=1500` |
| ETCD_MVCC_204 | Quota Alarm | Backend DB hit `--quota-backend-bytes` (8GiB) triggering `NOSPACE` read-only mode | Run `etcdctl compact <rev>`, `etcdctl defrag`, then `etcdctl alarm disarm` |
| SNAP_TX_509 | Follower Lag | Slow follower fell > 10,000 entries behind leader compaction horizon | Increase `--snapshot-count=50000` and verify cross-AZ bandwidth |

## Quorum Rule
A 5-node cluster tolerates at most 2 node failures; losing 3 nodes requires snapshot restore with `--initial-cluster-token`.
""",
    },
    {
        "doc_id": "doc_07_bgp_anycast_edge",
        "title": "Edge Anycast BGP Session Flap & Route Dampening Guide",
        "body": """# Edge Anycast BGP Session Flap & Route Dampening Guide

## Overview
Global POP ingress nodes announce `/24` Anycast prefixes via eBGP with BFD (Bidirectional Forwarding Detection) enabled for sub-second failover.

## BGP Diagnostic Codes
| Code | Component | Cause | Remediation |
| --- | --- | --- | --- |
| BGP_FLAP_208 | FRR / BFD | Micro-burst packet loss on transit link triggered 3x100ms BFD holddown | Raise BFD `min-rx` to 300ms and apply BGP graceful-restart (`restart-time 120`) |
| BGP_RPKI_603 | Route Filter | ROA (Route Origin Authorization) marked prefix `Invalid` due to mismatched maxLength | Update RPKI ROA record in RIR portal to match `/24` maxLength |
| ECMP_HASH_419 | L4 LB | Asymmetric TCP SYN-ACK path after ECMP weight rebalance | Enable consistent Maglev hashing (`lb_hash=maglev_v2`) across POP load balancers |

## Escalation
Capture `vtysh -c "show bgp summary"` before draining an edge POP.
""",
    },
    {
        "doc_id": "doc_08_tls_sni_mtls",
        "title": "Service Mesh TLS SNI Routing & Certificate Pinning Reference",
        "body": """# Service Mesh TLS SNI Routing & Certificate Pinning Reference

## Overview
Internal Envoy sidecars terminate SPIFFE-based mTLS and route passthrough traffic using TLS Server Name Indication (SNI).

## TLS Fault Codes
| Code | Layer | Cause | Resolution |
| --- | --- | --- | --- |
| TLS_SNI_495 | Envoy Ingress | Client sent HTTP/1.1 Host header without matching TLS ClientHello SNI extension | Enable `sni_auto_host_rewrite: true` or upgrade client SDK to send SNI |
| SPIFFE_EXP_4012 | SDS Agent | Workload SVID expired after 1-hour TTL because spire-agent lost upstream connectivity | Restart `spire-agent` DaemonSet and check `spire-server` gRPC port 8081 |
| CIPHER_NEG_525 | TLS Handshake | Legacy partner client offered only TLS 1.1 ciphers rejected by strict TLS 1.2+ policy | Provision isolated legacy ingress listener with allow-listed partner CIDR |

## Verification
Use `openssl s_client -servername api.internal -connect 10.0.4.12:443 -showcerts` to inspect negotiated SANs.
""",
    },
    # --- 2. Long Table & Multi-Step SOP Docs (>1000 chars so chunk_512 splits key tails!) (8 docs) ---
    {
        "doc_id": "doc_09_db_failover_sop",
        "title": "PostgreSQL Primary Failover & Rollback SOP",
        "body": """# PostgreSQL Primary Failover & Rollback SOP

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
""",
    },
    {
        "doc_id": "doc_10_release_canary_sop",
        "title": "Progressive Canary Deployment & Auto-Rollback SOP",
        "body": """# Progressive Canary Deployment & Auto-Rollback SOP

## Overview
All Tier-1 microservices roll out via Argo Rollouts progressive traffic shifting backed by Prometheus SLO analysis templates. Direct blue-green cutovers are prohibited for payment and identity services without VP Engineering sign-off.

## Traffic Stage & SLO Gate Table
| Canary Stage | Weight (%) | Soak Duration | Max 5xx Error Rate | Max p99 Latency Ratio | Action on Breach |
| --- | --- | --- | --- | --- | --- |
| Stage 1 (Smoke) | 5% | 10 min | 0.20% | 1.15x baseline | Immediate Abort |
| Stage 2 (Validation) | 25% | 20 min | 0.15% | 1.20x baseline | Immediate Abort |
| Stage 3 (Scale) | 50% | 30 min | 0.10% | 1.20x baseline | Pause + PagerDuty |
| Stage 4 (Full) | 100% | N/A | 0.10% | 1.25x baseline | Emergency Revert |

## Step-by-Step Rollout & Rollback Protocol
Step 1: Verify container image provenance (`cosign verify`) and confirm feature flags default to dark-launch mode in LaunchDarkly.
Step 2: Apply the rollout manifest (`kubectl argo rollouts promote checkout-svc`) to enter Stage 1 at 5% ingress weight.
Step 3: Monitor golden signals (5xx rate, p99 latency, gRPC deadline exceeded, pod restarts) across all canary pods during the 10-minute soak.
Step 4: Advance sequentially through Stage 2 (25%) and Stage 3 (50%) only after Prometheus `AnalysisRun` reports `Successful` for two consecutive 5-minute windows.
Step 5 (Rollback & Post-Abort Cleanup): If any SLO gate breaches, execute `kubectl argo rollouts abort checkout-svc` followed by `kubectl argo rollouts undo checkout-svc --to-revision=0`, purge corrupted Redis canary cache namespace `canary:v2:*`, and attach the Grafana snapshot URL to the Jira release ticket before re-attempting.
""",
    },
    {
        "doc_id": "doc_11_redis_eviction_sop",
        "title": "Redis Memory Pressure & Cache Stampede Mitigation SOP",
        "body": """# Redis Memory Pressure & Cache Stampede Mitigation SOP

## Context
Session and product catalog caches run on dedicated Redis 7.2 shards. Unbounded key growth or synchronized TTL expiration can cause memory eviction storms (`evicted_keys` spike) and cascading database overload.

## Memory & Eviction Tuning Table
| Workload Tier | `maxmemory-policy` | `active-defrag-threshold-lower` | `hz` | Stampede Protection |
| --- | --- | --- | --- | --- |
| Session Store | `volatile-lru` | `10` | `15` | Sliding TTL + 15% random jitter |
| Product Catalog | `allkeys-lfu` | `15` | `10` | Singleflight mutex (`lock_ttl=3s`) |
| Rate Limiter | `noeviction` | `10` | `20` | Dedicated isolated shard |
| Feature Cache | `allkeys-lfu` | `10` | `10` | Background probabilistic early refresh |

## Mitigation Procedure
Step 1: Run `redis-cli --bigkeys --i 0.1` against a read replica (NEVER against the primary shard during peak traffic) to identify top memory-consuming key prefixes.
Step 2: Inspect fragmentation ratio (`mem_fragmentation_ratio`); if above 1.8 with RSS > 16 GB, enable active defragmentation dynamically via `CONFIG SET activedefrag yes`.
Step 3: Verify client libraries apply TTL jitter (`base_ttl * uniform(0.85, 1.15)`) so hot keys do not expire simultaneously.
Step 4: If `used_memory` exceeds 88% of `maxmemory`, temporarily enable stale-while-revalidate fallback in the API tier (`CACHE_STALE_GRACE_SEC=120`) to shield MySQL primaries.
Step 5 (Emergency Key Purge): Use `UNLINK` (non-blocking asynchronous delete) rather than `DEL` when purging large hash sets exceeding 10,000 fields; confirm `instantaneous_ops_per_sec` stabilizes before scaling shard memory vertically.
""",
    },
    {
        "doc_id": "doc_12_incident_sev1_sop",
        "title": "SEV-1 Production Incident Command & Communication SOP",
        "body": """# SEV-1 Production Incident Command & Communication SOP

## Classification Criteria
A SEV-1 incident is declared when customer-facing checkout, authentication, or core API availability drops below 99.0% for more than 5 minutes, or when active data corruption / security breach is suspected.

## Escalation SLA & Role Matrix
| Role | Assignment SLA | Primary Responsibility | Update Cadence | Escalation Target |
| --- | --- | --- | --- | --- |
| Incident Commander (IC) | <= 5 min | Coordinates war room, owns go/no-go mitigation calls | Every 15 min | VP Engineering |
| Communications Lead | <= 10 min | Updates external Statuspage & executive Slack `#exec-alerts` | Every 20 min | Head of Support |
| Technical Lead (TL) | <= 5 min | Leads root-cause triage and delegates subsystem checks | Continuous | Principal SRE |
| Scribe | <= 15 min | Logs timeline timestamps, action items, and metric snapshots | Real-time | IC |

## Incident Lifecycle Steps
Step 1: Trigger PagerDuty SEV-1 escalation policy (`pd-sev1-global`) and open a dedicated Slack channel `#inc-YYYYMMDD-shortslug` plus Zoom war room bridge.
Step 2: Incident Commander confirms role assignments within 5 minutes and establishes a single hypothesis board to prevent duplicated debugging.
Step 3: Prioritize customer mitigation (rollback, traffic drain, feature-flag kill switch) ahead of deep root-cause forensics.
Step 4: Publish the initial external Statuspage notice within 15 minutes of declaration, even if root cause is still under investigation.
Step 5 (Resolution & Postmortem): After 30 minutes of clean SLO recovery, mark incident `Monitoring` then `Resolved`, and schedule a blameless COE (Correction of Error) postmortem within 48 business hours with mandatory 5-Whys and owner-assigned preventive Jira actions due within 14 days.
""",
    },
    {
        "doc_id": "doc_13_dr_backup_restore_sop",
        "title": "Cross-Region Disaster Recovery (DR) Drill & RPO/RTO SOP",
        "body": """# Cross-Region Disaster Recovery (DR) Drill & RPO/RTO SOP

## Objective
Validate quarterly that Tier-0 services can fail over from Primary Region (`us-east-1`) to Warm-Standby DR Region (`us-west-2`) within contractual Recovery Point Objective (RPO) and Recovery Time Objective (RTO) bounds.

## Tiered RPO / RTO Commitment Table
| Service Tier | Target RPO | Target RTO | Replication Mechanism | DNS Cutover TTL |
| --- | --- | --- | --- | --- |
| Tier-0 Ledger & Auth | <= 1 min | <= 15 min | Async cross-region WAL + Aurora Global DB | 30 seconds |
| Tier-1 Order API | <= 5 min | <= 30 min | Kafka MirrorMaker 2 + S3 CRR | 60 seconds |
| Tier-2 Analytics Warehouse | <= 60 min | <= 4 hours | Hourly Iceberg snapshot sync | 300 seconds |

## DR Cutover & Failback Steps
Step 1: Verify DR region Terraform state drift is zero and confirm S3 Cross-Region Replication (CRR) backlog metric `OperationsPendingReplication` is below 100.
Step 2: Promote Aurora Global secondary cluster in `us-west-2` using `aws rds failover-global-cluster` and record exact LSN promotion timestamp for RPO audit.
Step 3: Scale EKS node groups in `us-west-2` from warm-standby capacity (25%) to full production baseline (100%) via `eksctl scale nodegroup --nodes 40`.
Step 4: Switch Route53 weighted routing policy (`weight=100` to `us-west-2`, `weight=0` to `us-east-1`) and verify synthetic probes from 6 global POPs return HTTP 200.
Step 5 (Failback Gate): Never fail back automatically when `us-east-1` recovers; wait for a 4-hour stability bake, run bidirectional ledger checksum reconciliation (`ledger-audit --verify-checksums`), and schedule a controlled reverse switchover during the Sunday 02:00 UTC maintenance window.
""",
    },
    {
        "doc_id": "doc_14_elasticsearch_reindex_sop",
        "title": "Elasticsearch Zero-Downtime Reindex & Shard Rebalancing SOP",
        "body": """# Elasticsearch Zero-Downtime Reindex & Shard Rebalancing SOP

## Purpose
Schema mapping changes (such as switching a field from `text` to `keyword` or altering analyzer tokenizers) require creating a new target index and migrating documents via aliases without interrupting live search traffic.

## Cluster Throttling Parameter Table
| Setting | Default Value | Reindex Safe Value | Post-Migration Value | Scope |
| --- | --- | --- | --- | --- |
| `refresh_interval` | `1s` | `-1` (disabled) | `1s` | Target index |
| `number_of_replicas` | `2` | `0` | `2` | Target index |
| `requests_per_second` | unlimited | `1500` | N/A | Reindex API |
| `cluster.routing.allocation.node_concurrent_recoveries` | `2` | `4` | `2` | Cluster transient |

## Zero-Downtime Migration Steps
Step 1: Create the new index `products_v2` with updated mappings, setting `refresh_interval=-1` and `number_of_replicas=0` to maximize bulk indexing throughput.
Step 2: Enable dual-write in the ingestion pipeline so real-time updates write to both `products_v1` and `products_v2` simultaneously.
Step 3: Launch asynchronous reindex with slicing (`POST _reindex?slices=auto&wait_for_completion=false`) throttled at `requests_per_second=1500` to protect hot-node CPU under 70%.
Step 4: Once the task completes, restore `number_of_replicas=2` and `refresh_interval=1s`, wait for cluster health `GREEN`, and verify document count parity (`_count` diff < 0.01%).
Step 5 (Atomic Alias Swap): Execute a single `_aliases` atomic transaction removing `products_read` from `products_v1` and adding it to `products_v2`, keeping `products_v1` frozen (not deleted) for 72 hours as an instant rollback safety net.
""",
    },
    {
        "doc_id": "doc_15_grpc_circuit_breaker_sop",
        "title": "gRPC Retry Budget & Circuit Breaker Configuration SOP",
        "body": """# gRPC Retry Budget & Circuit Breaker Configuration SOP

## Rationale
Unbounded client retries during partial backend degradation trigger retry storms that multiply load by 5x–10x. Every internal gRPC client MUST enforce bounded retry budgets, exponential backoff with full jitter, and Envoy outlier detection.

## Standard gRPC Resilience Parameter Table
| Parameter | Read-Only RPC (`GET`) | Idempotent Mutation (`PUT`) | Non-Idempotent RPC (`POST`) |
| --- | --- | --- | --- |
| `maxAttempts` | `3` | `2` | `1` (retries disabled) |
| `initialBackoff` | `50ms` | `100ms` | N/A |
| `maxBackoff` | `400ms` | `800ms` | N/A |
| `retryableStatusCodes` | `UNAVAILABLE, DEADLINE_EXCEEDED` | `UNAVAILABLE` | None |
| `retryThrottling.maxTokens` | `100` | `50` | N/A |

## Rollout & Tuning Steps
Step 1: Propagate end-to-end request deadlines via `grpc-timeout` metadata so downstream hops cancel immediately once the caller budget expires.
Step 2: Configure client-side retry throttling (`tokenRatio=0.1`) so retries automatically halt whenever failure rate exceeds 10% of total traffic.
Step 3: Enable Envoy Outlier Detection on upstream clusters with `consecutive_5xx: 5`, `interval: 10s`, `base_ejection_time: 30s`, and `max_ejection_percent: 35`.
Step 4: Run chaos injection (`fault_abort_pct=15%`) in staging to confirm client QPS amplifies by no more than 1.15x under partial outage.
Step 5 (Breaker Trip Response): If circuit breaker ejection exceeds 35% of endpoints, Envoy enters panic mode and routes to all hosts; on-call engineers must immediately trigger upstream shed-load flag `SHED_NON_CRITICAL_TRAFFIC=true` rather than disabling outlier detection.
""",
    },
    {
        "doc_id": "doc_16_gpu_inference_autoscale_sop",
        "title": "LLM Inference Cluster Autoscaling & KV-Cache Tuning SOP",
        "body": """# LLM Inference Cluster Autoscaling & KV-Cache Tuning SOP

## Overview
Internal vLLM inference clusters serve embedding and chat completions on A100/H100 node pools. Scaling decisions rely on queue depth and KV-cache utilization rather than raw GPU SM utilization.

## Inference Pool Parameter Table
| Parameter | Interactive Chat Pool | Batch Eval Pool | Safety Limit |
| --- | --- | --- | --- |
| `gpu_memory_utilization` | `0.88` | `0.93` | `<= 0.95` |
| `max_num_seqs` | `64` | `128` | `256` |
| `max_model_len` | `8192` | `16384` | `32768` |
| `kv_cache_scale_up_threshold` | `75%` | `85%` | `90%` |
| `scale_down_stabilization_sec` | `600s` | `300s` | `>= 180s` |

## Capacity & Degradation Steps
Step 1: Monitor `vllm:num_requests_waiting` and `vllm:gpu_cache_usage_perc` in Prometheus every 15 seconds via KEDA ScaledObject triggers.
Step 2: Trigger horizontal replica scale-up whenever `gpu_cache_usage_perc > 75%` or `num_requests_waiting > 12` for 60 consecutive seconds.
Step 3: Keep warm pre-pulled container images on NVMe host cache to cut cold-start model loading from 180 seconds down to 42 seconds.
Step 4: Enforce per-tenant token-per-minute (TPM) quotas at the LLM proxy to prevent batch evaluation jobs from starving interactive chat pools.
Step 5 (OOM / Preemption Recovery): If `vllm:num_preemptions_total` spikes above 5/min, reduce `max_num_seqs` by 25%, cap incoming `max_tokens` to 1024 via gateway policy `LLM_DEGRADE_MAX_TOKENS=1024`, and verify prefix caching (`--enable-prefix-caching`) is active for shared system prompts.
""",
    },
    # --- 3. Similar / Distractor Document Pairs (8 docs = 4 closely related pairs) ---
    {
        "doc_id": "doc_17_ratelimit_v2_legacy",
        "title": "API Gateway Rate Limiting v2 (Fixed Window Legacy)",
        "body": """# API Gateway Rate Limiting v2 (Fixed Window Legacy)

## Scope
Applies ONLY to legacy `/api/v2/*` partner endpoints scheduled for deprecation in Q4. New services must use Rate Limiting v3.

## Algorithm & Headers
Rate Limiting v2 uses a per-minute Redis fixed-window counter (`INCR` + `EXPIRE 60`). Because counters reset at wall-clock minute boundaries, partners can experience 2x boundary bursts.
- Header returned: `X-Legacy-RateLimit-Remaining`
- Default tier limit: 600 requests/minute per API key
- Config key in Helm chart: `gateway.v2.fixedWindowPerMin: 600`
- Penalty behavior: Immediate HTTP 429 with static `Retry-After: 60` (no exponential jitter).
""",
    },
    {
        "doc_id": "doc_18_ratelimit_v3_sliding",
        "title": "API Gateway Rate Limiting v3 (Sliding Token Bucket)",
        "body": """# API Gateway Rate Limiting v3 (Sliding Token Bucket)

## Scope
Standard rate limiting engine for all `/api/v3/*` production traffic using Envoy Global RateLimit Service backed by Redis Lua atomic token buckets.

## Algorithm & Headers
Rate Limiting v3 smooths bursts with a continuous refill token bucket supporting burst allowance and tenant tier overrides.
- Header returned: `X-RateLimit-Remaining` and `X-RateLimit-Reset-Ms`
- Default tier limit: 1200 requests/minute with `burst_capacity: 200`
- Config key in Helm chart: `gateway.v3.tokenBucket.refillPerSec: 20`
- Penalty behavior: HTTP 429 with error code `ERR_GW_4291` and dynamic jittered `Retry-After`.
""",
    },
    {
        "doc_id": "doc_19_payment_webhook_retry",
        "title": "Payment Real-Time Webhook Delivery & Retry Policy",
        "body": """# Payment Real-Time Webhook Delivery & Retry Policy

## Scope
Covers asynchronous HTTP POST webhook notifications (`payment.succeeded`, `payment.failed`, `refund.created`) sent to merchant callback URLs in real time.

## Delivery Guarantees & Backoff
- Signature verification header: `X-Pay-Signature-256` (HMAC-SHA256 over `timestamp + "." + raw_body`)
- Timeout per attempt: 5 seconds connect + read
- Retry schedule: 6 attempts over 4 hours (`30s, 2m, 10m, 30m, 1h, 2h`)
- Dead-letter handling: After 6 consecutive non-2xx responses, events move to `webhook_dlq` and merchant receives an email alert; replay via `POST /v3/webhooks/{event_id}/replay`.
""",
    },
    {
        "doc_id": "doc_20_payment_settlement_batch",
        "title": "Payment Daily Settlement Batch Reconciliation Policy",
        "body": """# Payment Daily Settlement Batch Reconciliation Policy

## Scope
Covers end-of-day (T+1) financial clearing and bank settlement batch files (`ACH` / `SEPA` / `SWIFT`) generated at 01:30 UTC daily. This is NOT real-time webhook delivery.

## Batch Window & Retry Schedule
- File integrity verification: Detached PGP signature (`settlement_YYYYMMDD.csv.asc`) + SHA-512 manifest
- SFTP upload timeout: 120 seconds per batch archive
- Retry schedule: 3 attempts spaced 45 minutes apart (`45m, 90m, 135m`) before paging Finance Ops
- Discrepancy threshold: Any ledger variance exceeding `$0.01` halts automated payout release and opens a `FIN-RECON` Jira blocker.
""",
    },
    {
        "doc_id": "doc_21_kafka_producer_tuning",
        "title": "Kafka Producer Throughput & Durability Tuning Guide",
        "body": """# Kafka Producer Throughput & Durability Tuning Guide

## Scope
Guidelines for Java/Go services publishing events into production Kafka brokers (Producer side only).

## Recommended Producer Settings
- `acks=all` combined with broker `min.insync.replicas=2` for zero acknowledged message loss
- `enable.idempotence=true` and `max.in.flight.requests.per.connection=5` to prevent out-of-order duplicates on retry
- `linger.ms=15` and `batch.size=65536` (64 KB) with `compression.type=zstd` to reduce broker network I/O by ~55%
- `delivery.timeout.ms=120000` with `buffer.memory=67108864` (64 MB) to absorb brief broker leader elections.
""",
    },
    {
        "doc_id": "doc_22_kafka_consumer_tuning",
        "title": "Kafka Consumer Group Rebalance & Backpressure Tuning Guide",
        "body": """# Kafka Consumer Group Rebalance & Backpressure Tuning Guide

## Scope
Guidelines for downstream worker pools reading events from Kafka partitions (Consumer side only).

## Recommended Consumer Settings
- `partition.assignment.strategy=CooperativeStickyAssignor` to eliminate stop-the-world consumer group rebalances
- `max.poll.records=250` and `max.poll.interval.ms=300000` (5 minutes) so slow DB writes do not trigger false heartbeat evictions
- `session.timeout.ms=45000` with `heartbeat.interval.ms=10000`
- `enable.auto.commit=false`; commit offsets manually only after idempotent sink persistence succeeds to guarantee at-least-once processing.
""",
    },
    {
        "doc_id": "doc_23_k8s_hpa_scaling",
        "title": "Kubernetes Horizontal Pod Autoscaler (HPA) Policy",
        "body": """# Kubernetes Horizontal Pod Autoscaler (HPA) Policy

## Scope
Controls replica count scaling (`minReplicas` / `maxReplicas`) for stateless HTTP and gRPC services. Do NOT combine CPU-based HPA with VPA `Auto` mode on the same deployment.

## Standard HPA Configuration
- Target average CPU utilization: `65%` (or custom Prometheus QPS metric `http_requests_per_second=120`)
- Scale-up policy: Add up to `100%` current replicas or `4` pods per 60 seconds, `stabilizationWindowSeconds: 0`
- Scale-down policy: Remove at most `15%` replicas per 60 seconds, `stabilizationWindowSeconds: 300` to avoid thrashing
- PodDisruptionBudget requirement: Every HPA-managed Tier-1 workload must define `minAvailable: 60%`.
""",
    },
    {
        "doc_id": "doc_24_k8s_vpa_scaling",
        "title": "Kubernetes Vertical Pod Autoscaler (VPA) Rightsizing Policy",
        "body": """# Kubernetes Vertical Pod Autoscaler (VPA) Rightsizing Policy

## Scope
Adjusts per-pod CPU and memory `requests`/`limits` recommendations for stateful or batch workloads. Never enable VPA `updateMode: Auto` alongside CPU/Memory HPA.

## Standard VPA Configuration
- Default production mode: `updateMode: Off` (recommendation-only) reviewed weekly by FinOps; `updateMode: Initial` allowed for CronJobs
- Resource bounds: `minAllowed: {cpu: 100m, memory: 256Mi}`, `maxAllowed: {cpu: 8, memory: 32Gi}`
- Safety margin: Apply `+20%` memory headroom above VPA `upperBound` when updating Terraform/Helm manifests to prevent `OOM_CGRP_137` kills
- Eviction constraint: VPA recommender never evicts single-replica pods unless `minReplicas: 1` override is explicitly approved.
""",
    },
]


DEV_SAMPLES: list[dict[str, Any]] = [
    # --- Terminology (8) ---
    {
        "id": "dev-001",
        "query": "What causes error code ERR_GW_4291 and how should we remediate it?",
        "expected_doc_ids": ["doc_01_gateway_errors"],
        "expected_answer": (
            "ERR_GW_4291 occurs when the TokenBucketLimiter tenant burst bucket exceeds 200 req/s per POP; "
            "remediate by increasing X-Quota-Burst override or enabling adaptive backoff with Retry-After jitter."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.TERMINOLOGY.value,
    },
    {
        "id": "dev-002",
        "query": "How do we mitigate KMS_ROT_903 when legacy workers still cache a v1 DEK?",
        "expected_doc_ids": ["doc_02_kms_rotation"],
        "expected_answer": (
            "Trigger `kmsctl epoch-extend --window 24h` to extend the dual-epoch grace window and recycle stale pods."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.TERMINOLOGY.value,
    },
    {
        "id": "dev-003",
        "query": "What is the fix for CDC_GTID_611 binlog gap in Debezium?",
        "expected_doc_ids": ["doc_03_cdc_pipeline"],
        "expected_answer": (
            "Execute an incremental snapshot via the `debezium_signal` signal table with mode `execute-snapshot`."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.TERMINOLOGY.value,
    },
    {
        "id": "dev-004",
        "query": "Why does SAML_AUD_401 happen in Enterprise SSO and how is it resolved?",
        "expected_doc_ids": ["doc_04_sso_saml_oidc"],
        "expected_answer": (
            "SAML_AUD_401 is caused by an AudienceRestriction URI mismatch between SP EntityID and IdP metadata; "
            "align the SP EntityID in IdP metadata XML and clear the IdP metadata cache."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.TERMINOLOGY.value,
    },
    {
        "id": "dev-005",
        "query": "What does OOM_CGRP_137 indicate and what JVM flag is recommended?",
        "expected_doc_ids": ["doc_05_container_oom_cgroups"],
        "expected_answer": (
            "OOM_CGRP_137 indicates exit code 137 (SIGKILL) because container RSS plus page cache exceeded memory.max; "
            "set `-XX:MaxRAMPercentage=70.0` and raise the pod memory limit."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.TERMINOLOGY.value,
    },
    {
        "id": "dev-006",
        "query": "How should operators clear ETCD_MVCC_204 NOSPACE quota alarm?",
        "expected_doc_ids": ["doc_06_raft_etcd_quorum"],
        "expected_answer": (
            "Run `etcdctl compact <rev>`, then `etcdctl defrag`, and finally `etcdctl alarm disarm`."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.TERMINOLOGY.value,
    },
    {
        "id": "dev-007",
        "query": "How do we remediate BGP_FLAP_208 on edge Anycast POP nodes?",
        "expected_doc_ids": ["doc_07_bgp_anycast_edge"],
        "expected_answer": (
            "Raise BFD min-rx to 300ms and enable BGP graceful-restart with restart-time 120."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.TERMINOLOGY.value,
    },
    {
        "id": "dev-008",
        "query": "What causes TLS_SNI_495 at Envoy Ingress and how can it be resolved?",
        "expected_doc_ids": ["doc_08_tls_sni_mtls"],
        "expected_answer": (
            "TLS_SNI_495 happens when a client sends an HTTP/1.1 Host header without a matching TLS ClientHello SNI extension; "
            "enable `sni_auto_host_rewrite: true` or upgrade the client SDK to send SNI."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.TERMINOLOGY.value,
    },
    # --- Long Table / Multi-Step SOP (8) ---
    {
        "id": "dev-009",
        "query": "In the PostgreSQL Primary Failover SOP, what is the Step 5 emergency rollback command and WAL lag threshold before restoring synchronous_commit=on?",
        "expected_doc_ids": ["doc_09_db_failover_sop"],
        "expected_answer": (
            "Do not run pg_rewind manually; invoke `patronictl failover --candidate pg-prod-01 --force`, "
            "resume poolers with `RESUME prod_rw`, and restore `synchronous_commit=on` only after WAL replay lag drops below 512 KB."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.LONG_TABLE_SOP.value,
    },
    {
        "id": "dev-010",
        "query": "During Progressive Canary Deployment rollback (Step 5), which kubectl commands and Redis cache cleanup are required?",
        "expected_doc_ids": ["doc_10_release_canary_sop"],
        "expected_answer": (
            "Run `kubectl argo rollouts abort checkout-svc`, then `kubectl argo rollouts undo checkout-svc --to-revision=0`, "
            "purge Redis cache namespace `canary:v2:*`, and attach the Grafana snapshot URL to the Jira ticket."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.LONG_TABLE_SOP.value,
    },
    {
        "id": "dev-011",
        "query": "In the Redis Cache Stampede SOP, which non-blocking command should be used in Step 5 to purge large hash sets over 10,000 fields?",
        "expected_doc_ids": ["doc_11_redis_eviction_sop"],
        "expected_answer": (
            "Use `UNLINK` instead of `DEL` for non-blocking asynchronous deletion of large hash sets exceeding 10,000 fields."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.LONG_TABLE_SOP.value,
    },
    {
        "id": "dev-012",
        "query": "For SEV-1 production incidents, what is the postmortem deadline and preventive Jira action due window in Step 5?",
        "expected_doc_ids": ["doc_12_incident_sev1_sop"],
        "expected_answer": (
            "Schedule a blameless COE postmortem within 48 business hours with mandatory 5-Whys and owner-assigned preventive Jira actions due within 14 days."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.LONG_TABLE_SOP.value,
    },
    {
        "id": "dev-013",
        "query": "In the Cross-Region DR SOP, what are the Step 5 failback gate requirements before returning traffic to us-east-1?",
        "expected_doc_ids": ["doc_13_dr_backup_restore_sop"],
        "expected_answer": (
            "Wait for a 4-hour stability bake, run `ledger-audit --verify-checksums` bidirectional reconciliation, "
            "and schedule a controlled reverse switchover during the Sunday 02:00 UTC maintenance window."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.LONG_TABLE_SOP.value,
    },
    {
        "id": "dev-014",
        "query": "How long must products_v1 remain frozen after the Step 5 atomic alias swap in the Elasticsearch Zero-Downtime Reindex SOP?",
        "expected_doc_ids": ["doc_14_elasticsearch_reindex_sop"],
        "expected_answer": (
            "Keep `products_v1` frozen (not deleted) for 72 hours after the atomic `_aliases` swap as an instant rollback safety net."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.LONG_TABLE_SOP.value,
    },
    {
        "id": "dev-015",
        "query": "In the gRPC Circuit Breaker SOP, what should on-call engineers do in Step 5 when Envoy enters panic mode above 35% endpoint ejection?",
        "expected_doc_ids": ["doc_15_grpc_circuit_breaker_sop"],
        "expected_answer": (
            "Trigger the upstream shed-load flag `SHED_NON_CRITICAL_TRAFFIC=true` immediately rather than disabling outlier detection."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.LONG_TABLE_SOP.value,
    },
    {
        "id": "dev-016",
        "query": "In the LLM Inference Autoscaling SOP, what recovery actions are required in Step 5 if vllm:num_preemptions_total exceeds 5/min?",
        "expected_doc_ids": ["doc_16_gpu_inference_autoscale_sop"],
        "expected_answer": (
            "Reduce `max_num_seqs` by 25%, cap incoming `max_tokens` to 1024 via `LLM_DEGRADE_MAX_TOKENS=1024`, "
            "and verify `--enable-prefix-caching` is active."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.LONG_TABLE_SOP.value,
    },
    # --- Similar Distractor Pairs (8) ---
    {
        "id": "dev-017",
        "query": "What is the default requests/minute limit and burst capacity for API Gateway Rate Limiting v3 sliding token bucket?",
        "expected_doc_ids": ["doc_18_ratelimit_v3_sliding"],
        "expected_answer": (
            "Rate Limiting v3 defaults to 1200 requests/minute with burst_capacity 200 and refillPerSec 20."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.DISTRACTOR.value,
    },
    {
        "id": "dev-018",
        "query": "Which response header and static Retry-After value are used by legacy API Gateway Rate Limiting v2 fixed window?",
        "expected_doc_ids": ["doc_17_ratelimit_v2_legacy"],
        "expected_answer": (
            "Legacy Rate Limiting v2 returns `X-Legacy-RateLimit-Remaining` and a static `Retry-After: 60`."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.DISTRACTOR.value,
    },
    {
        "id": "dev-019",
        "query": "What is the retry schedule and dead-letter replay endpoint for real-time payment webhook delivery?",
        "expected_doc_ids": ["doc_19_payment_webhook_retry"],
        "expected_answer": (
            "Real-time webhooks retry 6 times over 4 hours (30s, 2m, 10m, 30m, 1h, 2h), then move to `webhook_dlq` "
            "and can be replayed via `POST /v3/webhooks/{event_id}/replay`."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.DISTRACTOR.value,
    },
    {
        "id": "dev-020",
        "query": "What discrepancy threshold halts automated payout release in the daily payment settlement batch reconciliation?",
        "expected_doc_ids": ["doc_20_payment_settlement_batch"],
        "expected_answer": (
            "Any ledger variance exceeding $0.01 halts automated payout release and opens a FIN-RECON Jira blocker."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.DISTRACTOR.value,
    },
    {
        "id": "dev-021",
        "query": "What compression.type and linger.ms are recommended for Kafka producers?",
        "expected_doc_ids": ["doc_21_kafka_producer_tuning"],
        "expected_answer": (
            "Kafka producers should use `linger.ms=15`, `batch.size=65536`, and `compression.type=zstd`."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.DISTRACTOR.value,
    },
    {
        "id": "dev-022",
        "query": "Which partition assignment strategy eliminates stop-the-world rebalances for Kafka consumers?",
        "expected_doc_ids": ["doc_22_kafka_consumer_tuning"],
        "expected_answer": (
            "Configure `partition.assignment.strategy=CooperativeStickyAssignor` on Kafka consumers."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.DISTRACTOR.value,
    },
    {
        "id": "dev-023",
        "query": "What is the scale-down stabilizationWindowSeconds and PDB requirement for Kubernetes HPA?",
        "expected_doc_ids": ["doc_23_k8s_hpa_scaling"],
        "expected_answer": (
            "HPA uses `stabilizationWindowSeconds: 300` for scale-down (max 15% per 60s) and requires a PodDisruptionBudget with `minAvailable: 60%`."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.DISTRACTOR.value,
    },
    {
        "id": "dev-024",
        "query": "What default updateMode and memory headroom margin are specified for Kubernetes VPA rightsizing?",
        "expected_doc_ids": ["doc_24_k8s_vpa_scaling"],
        "expected_answer": (
            "Default production VPA mode is `updateMode: Off` (recommendation-only) with a `+20%` memory headroom margin above VPA upperBound."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.DISTRACTOR.value,
    },
    # --- Unanswerable / Abstain (6) ---
    {
        "id": "dev-025",
        "query": "What is the corporate HR annual paid parental leave policy for European subsidiaries?",
        "expected_doc_ids": [],
        "expected_answer": "Information not found in the enterprise knowledge base; I cannot answer this question.",
        "is_unanswerable": True,
        "category": EvalCategory.UNANSWERABLE.value,
    },
    {
        "id": "dev-026",
        "query": "How do I configure Oracle RAC 19c Transparent Application Failover license keys?",
        "expected_doc_ids": [],
        "expected_answer": "Information not found in the enterprise knowledge base; I cannot answer this question.",
        "is_unanswerable": True,
        "category": EvalCategory.UNANSWERABLE.value,
    },
    {
        "id": "dev-027",
        "query": "What are the pricing tiers for GraphQL Federation v5 enterprise seat subscriptions?",
        "expected_doc_ids": [],
        "expected_answer": "Information not found in the enterprise knowledge base; I cannot answer this question.",
        "is_unanswerable": True,
        "category": EvalCategory.UNANSWERABLE.value,
    },
    {
        "id": "dev-028",
        "query": "How do employees pair a Bluetooth YubiKey on macOS Ventura corporate laptops for Wi-Fi?",
        "expected_doc_ids": [],
        "expected_answer": "Information not found in the enterprise knowledge base; I cannot answer this question.",
        "is_unanswerable": True,
        "category": EvalCategory.UNANSWERABLE.value,
    },
    {
        "id": "dev-029",
        "query": "What quantum-resistant lattice algorithm replaces RSA-4096 in our 2028 satellite uplink modem?",
        "expected_doc_ids": [],
        "expected_answer": "Information not found in the enterprise knowledge base; I cannot answer this question.",
        "is_unanswerable": True,
        "category": EvalCategory.UNANSWERABLE.value,
    },
    {
        "id": "dev-030",
        "query": "Which catering vendor supplies quarterly town-hall lunches at the Singapore office?",
        "expected_doc_ids": [],
        "expected_answer": "Information not found in the enterprise knowledge base; I cannot answer this question.",
        "is_unanswerable": True,
        "category": EvalCategory.UNANSWERABLE.value,
    },
]


HOLDOUT_SAMPLES: list[dict[str, Any]] = [
    # --- Terminology (4) ---
    {
        "id": "holdout-001",
        "query": "What causes ERR_GW_4950 during mTLS validation and which PKI profile fixes it?",
        "expected_doc_ids": ["doc_01_gateway_errors"],
        "expected_answer": (
            "ERR_GW_4950 occurs when a client leaf cert is missing OID 1.3.6.1.5.5.7.3.2 clientAuth EKU; "
            "re-issue the workload cert via PKI profile `svc-mtls-v2`."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.TERMINOLOGY.value,
    },
    {
        "id": "holdout-002",
        "query": "How do we resolve KMS_HSM_712 PKCS#11 session pool saturation?",
        "expected_doc_ids": ["doc_02_kms_rotation"],
        "expected_answer": (
            "Raise `hsm_max_sessions` from 64 to 128 and enable local DEK cache with TTL=300s."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.TERMINOLOGY.value,
    },
    {
        "id": "holdout-003",
        "query": "How should we recover from RAFT_TERM_302 leader churn in etcd?",
        "expected_doc_ids": ["doc_06_raft_etcd_quorum"],
        "expected_answer": (
            "Move the etcd WAL directory to a dedicated NVMe IOPS volume and tune `--election-timeout=1500`."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.TERMINOLOGY.value,
    },
    {
        "id": "holdout-004",
        "query": "What triggers OIDC_PKCE_4007 and how should the callback proxy be configured?",
        "expected_doc_ids": ["doc_04_sso_saml_oidc"],
        "expected_answer": (
            "OIDC_PKCE_4007 triggers when the code_verifier SHA-256 digest does not match code_challenge; "
            "enforce S256 and disable double-URL encoding on the callback proxy."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.TERMINOLOGY.value,
    },
    # --- Long Table / Multi-Step SOP (4) ---
    {
        "id": "holdout-005",
        "query": "In the PostgreSQL Primary Failover SOP, what command pauses connection poolers in Step 2 before switchover?",
        "expected_doc_ids": ["doc_09_db_failover_sop"],
        "expected_answer": (
            "Run `pgbouncer -c \"PAUSE prod_rw\"` on every connection pooler node and wait for active transactions to reach zero within 15 seconds."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.LONG_TABLE_SOP.value,
    },
    {
        "id": "holdout-006",
        "query": "What are the Tier-0 Ledger & Auth RPO, RTO, and DNS cutover TTL targets in the Cross-Region DR SOP?",
        "expected_doc_ids": ["doc_13_dr_backup_restore_sop"],
        "expected_answer": (
            "Tier-0 Ledger & Auth requires RPO <= 1 min, RTO <= 15 min, and DNS cutover TTL of 30 seconds."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.LONG_TABLE_SOP.value,
    },
    {
        "id": "holdout-007",
        "query": "During Elasticsearch zero-downtime reindex, what requests_per_second throttle and target index settings are used?",
        "expected_doc_ids": ["doc_14_elasticsearch_reindex_sop"],
        "expected_answer": (
            "Set `refresh_interval=-1`, `number_of_replicas=0` on the target index, and throttle reindex at `requests_per_second=1500`."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.LONG_TABLE_SOP.value,
    },
    {
        "id": "holdout-008",
        "query": "In the LLM Inference Autoscaling SOP, what gpu_cache_usage_perc and waiting-request thresholds trigger horizontal scale-up?",
        "expected_doc_ids": ["doc_16_gpu_inference_autoscale_sop"],
        "expected_answer": (
            "Scale up when `gpu_cache_usage_perc > 75%` or `vllm:num_requests_waiting > 12` for 60 consecutive seconds."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.LONG_TABLE_SOP.value,
    },
    # --- Similar Distractor Pairs (4) ---
    {
        "id": "holdout-009",
        "query": "How are daily payment settlement batch files verified for integrity and what is their retry schedule?",
        "expected_doc_ids": ["doc_20_payment_settlement_batch"],
        "expected_answer": (
            "Verified with a detached PGP signature (.csv.asc) and SHA-512 manifest, retrying 3 times spaced 45 minutes apart (45m, 90m, 135m)."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.DISTRACTOR.value,
    },
    {
        "id": "holdout-010",
        "query": "Which HMAC header authenticates real-time payment webhook callbacks and what is the per-attempt timeout?",
        "expected_doc_ids": ["doc_19_payment_webhook_retry"],
        "expected_answer": (
            "Real-time webhooks use `X-Pay-Signature-256` (HMAC-SHA256) with a 5-second connect+read timeout per attempt."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.DISTRACTOR.value,
    },
    {
        "id": "holdout-011",
        "query": "What acks and enable.idempotence settings are required for Kafka producers?",
        "expected_doc_ids": ["doc_21_kafka_producer_tuning"],
        "expected_answer": (
            "Kafka producers require `acks=all` (with `min.insync.replicas=2`) and `enable.idempotence=true`."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.DISTRACTOR.value,
    },
    {
        "id": "holdout-012",
        "query": "Should Kafka consumers enable auto-commit and what max.poll.records value is recommended?",
        "expected_doc_ids": ["doc_22_kafka_consumer_tuning"],
        "expected_answer": (
            "Set `enable.auto.commit=false` (commit manually after sink persistence) and `max.poll.records=250`."
        ),
        "is_unanswerable": False,
        "category": EvalCategory.DISTRACTOR.value,
    },
    # --- Unanswerable / Abstain (3) ---
    {
        "id": "holdout-013",
        "query": "What is the reimbursement cap for international business-class flights in the travel expense policy?",
        "expected_doc_ids": [],
        "expected_answer": "Information not found in the enterprise knowledge base; I cannot answer this question.",
        "is_unanswerable": True,
        "category": EvalCategory.UNANSWERABLE.value,
    },
    {
        "id": "holdout-014",
        "query": "How do I reset the BIOS administrator password on Dell PowerEdge R760 bare-metal servers?",
        "expected_doc_ids": [],
        "expected_answer": "Information not found in the enterprise knowledge base; I cannot answer this question.",
        "is_unanswerable": True,
        "category": EvalCategory.UNANSWERABLE.value,
    },
    {
        "id": "holdout-015",
        "query": "What SLA credits apply to Salesforce CRM Enterprise API sandbox downtime?",
        "expected_doc_ids": [],
        "expected_answer": "Information not found in the enterprise knowledge base; I cannot answer this question.",
        "is_unanswerable": True,
        "category": EvalCategory.UNANSWERABLE.value,
    },
]


def seed_all(docs_dir: Path = DOCS_DIR, eval_dir: Path = EVAL_DIR) -> tuple[int, int, int]:
    """Deterministically materialize enterprise docs and Dev/Holdout JSONL files."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale generated markdown files if any
    expected_files = {f"{d['doc_id']}.md" for d in ENTERPRISE_DOCS}
    for existing in docs_dir.glob("*.md"):
        if existing.name not in expected_files:
            existing.unlink()

    for doc in ENTERPRISE_DOCS:
        out_path = docs_dir / f"{doc['doc_id']}.md"
        out_path.write_text(doc["body"].strip() + "\n", encoding="utf-8")

    # Validate every sample against EvalSample before writing
    validated_dev = [EvalSample.model_validate(item) for item in DEV_SAMPLES]
    validated_holdout = [EvalSample.model_validate(item) for item in HOLDOUT_SAMPLES]

    dev_path = eval_dir / "dev.jsonl"
    holdout_path = eval_dir / "holdout.jsonl"

    dev_path.write_text(
        "\n".join(json.dumps(s.model_dump(mode="json"), ensure_ascii=False) for s in validated_dev)
        + "\n",
        encoding="utf-8",
    )
    holdout_path.write_text(
        "\n".join(
            json.dumps(s.model_dump(mode="json"), ensure_ascii=False) for s in validated_holdout
        )
        + "\n",
        encoding="utf-8",
    )
    return len(ENTERPRISE_DOCS), len(validated_dev), len(validated_holdout)


if __name__ == "__main__":
    n_docs, n_dev, n_holdout = seed_all()
    print(f"Seeded {n_docs} docs, {n_dev} dev samples, {n_holdout} holdout samples.")
