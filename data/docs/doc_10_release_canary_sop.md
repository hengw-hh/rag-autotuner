# Progressive Canary Deployment & Auto-Rollback SOP

## Overview
All Tier-1 microservices roll out via Argo Rollouts progressive traffic shifting backed by Prometheus SLO analysis templates. Direct blue-green cutovers are prohibited for payment and identity services without VP Engineering sign-off.

## Traffic Stage & SLO Gate Table
| Canary Stage | Weight (%) | Soak Duration | Max 5xx Error Rate | Max p99 Latency Ratio | Action on Breach |
| --- | --- | --- | --- | --- | --- |
| Stage 1 (Smoke) | 5% | 10 min | 0.20% | 1.15x baseline | Immediate Abort |
| Stage 2 (Validation) | 25% | 20 min | 0.15% | 1.20x baseline | Immediate Abort |
| Stage 3 (Scale) | 50% | 30 min | 0.10% | 1.20x baseline | Pause + PagerDuty |
| Stage 4 (Full) | 100% | N/A | 0.10% | 1.25x baseline | Emergency Revert |

## Step-by-Step Rollout & Rollback Protocol
Step 1: Verify container image provenance (`cosign verify`) and confirm feature flags default to dark-launch mode in LaunchDarkly.
Step 2: Apply the rollout manifest (`kubectl argo rollouts promote checkout-svc`) to enter Stage 1 at 5% ingress weight.
Step 3: Monitor golden signals (5xx rate, p99 latency, gRPC deadline exceeded, pod restarts) across all canary pods during the 10-minute soak.
Step 4: Advance sequentially through Stage 2 (25%) and Stage 3 (50%) only after Prometheus `AnalysisRun` reports `Successful` for two consecutive 5-minute windows.
Step 5 (Rollback & Post-Abort Cleanup): If any SLO gate breaches, execute `kubectl argo rollouts abort checkout-svc` followed by `kubectl argo rollouts undo checkout-svc --to-revision=0`, purge corrupted Redis canary cache namespace `canary:v2:*`, and attach the Grafana snapshot URL to the Jira release ticket before re-attempting.
