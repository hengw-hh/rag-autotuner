# Payment Daily Settlement Batch Reconciliation Policy

## Scope
Covers end-of-day (T+1) financial clearing and bank settlement batch files (`ACH` / `SEPA` / `SWIFT`) generated at 01:30 UTC daily. This is NOT real-time webhook delivery.

## Batch Window & Retry Schedule
- File integrity verification: Detached PGP signature (`settlement_YYYYMMDD.csv.asc`) + SHA-512 manifest
- SFTP upload timeout: 120 seconds per batch archive
- Retry schedule: 3 attempts spaced 45 minutes apart (`45m, 90m, 135m`) before paging Finance Ops
- Discrepancy threshold: Any ledger variance exceeding `$0.01` halts automated payout release and opens a `FIN-RECON` Jira blocker.
