# Redis Memory Pressure & Cache Stampede Mitigation SOP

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
