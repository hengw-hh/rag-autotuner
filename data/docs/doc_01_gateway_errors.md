# API Gateway Error Code Reference (ERR_GW Series)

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
