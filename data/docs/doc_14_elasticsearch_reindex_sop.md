# Elasticsearch Zero-Downtime Reindex & Shard Rebalancing SOP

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
