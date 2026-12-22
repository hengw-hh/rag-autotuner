# Cross-Region Disaster Recovery (DR) Drill & RPO/RTO SOP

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
