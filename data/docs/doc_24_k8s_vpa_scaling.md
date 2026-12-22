# Kubernetes Vertical Pod Autoscaler (VPA) Rightsizing Policy

## Scope
Adjusts per-pod CPU and memory `requests`/`limits` recommendations for stateful or batch workloads. Never enable VPA `updateMode: Auto` alongside CPU/Memory HPA.

## Standard VPA Configuration
- Default production mode: `updateMode: Off` (recommendation-only) reviewed weekly by FinOps; `updateMode: Initial` allowed for CronJobs
- Resource bounds: `minAllowed: {cpu: 100m, memory: 256Mi}`, `maxAllowed: {cpu: 8, memory: 32Gi}`
- Safety margin: Apply `+20%` memory headroom above VPA `upperBound` when updating Terraform/Helm manifests to prevent `OOM_CGRP_137` kills
- Eviction constraint: VPA recommender never evicts single-replica pods unless `minReplicas: 1` override is explicitly approved.
