# API Gateway Rate Limiting v2 (Fixed Window Legacy)

## Scope
Applies ONLY to legacy `/api/v2/*` partner endpoints scheduled for deprecation in Q4. New services must use Rate Limiting v3.

## Algorithm & Headers
Rate Limiting v2 uses a per-minute Redis fixed-window counter (`INCR` + `EXPIRE 60`). Because counters reset at wall-clock minute boundaries, partners can experience 2x boundary bursts.
- Header returned: `X-Legacy-RateLimit-Remaining`
- Default tier limit: 600 requests/minute per API key
- Config key in Helm chart: `gateway.v2.fixedWindowPerMin: 600`
- Penalty behavior: Immediate HTTP 429 with static `Retry-After: 60` (no exponential jitter).
