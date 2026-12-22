# Kubernetes Horizontal Pod Autoscaler (HPA) Policy

## Scope
Controls replica count scaling (`minReplicas` / `maxReplicas`) for stateless HTTP and gRPC services. Do NOT combine CPU-based HPA with VPA `Auto` mode on the same deployment.

## Standard HPA Configuration
- Target average CPU utilization: `65%` (or custom Prometheus QPS metric `http_requests_per_second=120`)
- Scale-up policy: Add up to `100%` current replicas or `4` pods per 60 seconds, `stabilizationWindowSeconds: 0`
- Scale-down policy: Remove at most `15%` replicas per 60 seconds, `stabilizationWindowSeconds: 300` to avoid thrashing
- PodDisruptionBudget requirement: Every HPA-managed Tier-1 workload must define `minAvailable: 60%`.
