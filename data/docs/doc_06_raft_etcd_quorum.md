# etcd Raft Consensus & Quorum Recovery Reference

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
