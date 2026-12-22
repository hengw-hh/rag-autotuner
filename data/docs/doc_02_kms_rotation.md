# KMS Envelope Key Rotation & HSM Fault Codes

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
