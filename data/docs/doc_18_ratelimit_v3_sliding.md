# API Gateway Rate Limiting v3 (Sliding Token Bucket)

## Scope
Standard rate limiting engine for all `/api/v3/*` production traffic using Envoy Global RateLimit Service backed by Redis Lua atomic token buckets.

## Algorithm & Headers
Rate Limiting v3 smooths bursts with a continuous refill token bucket supporting burst allowance and tenant tier overrides.
- Header returned: `X-RateLimit-Remaining` and `X-RateLimit-Reset-Ms`
- Default tier limit: 1200 requests/minute with `burst_capacity: 200`
- Config key in Helm chart: `gateway.v3.tokenBucket.refillPerSec: 20`
- Penalty behavior: HTTP 429 with error code `ERR_GW_4291` and dynamic jittered `Retry-After`.
