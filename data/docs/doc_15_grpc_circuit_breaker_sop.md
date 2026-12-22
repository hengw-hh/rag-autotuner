# gRPC Retry Budget & Circuit Breaker Configuration SOP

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
