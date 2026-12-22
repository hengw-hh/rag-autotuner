# Kubernetes Container OOMKill & cgroups v2 Diagnostics

## Overview
Production workloads run on containerd with Linux cgroups v2 memory accounting (`memory.high` throttling and `memory.max` hard limits).

## Kernel & Runtime Signals
| Signal / Code | Meaning | Root Cause | Fix |
| --- | --- | --- | --- |
| OOM_CGRP_137 | Exit code 137 (SIGKILL) | Container RSS + page cache exceeded `memory.max` limit | Inspect `memory.events` (`oom_kill`), set JVM `-XX:MaxRAMPercentage=70.0`, raise pod memory limit |
| PSI_MEM_88 | Memory pressure stall > 25% | Aggressive reclaim under tight `memory.high` causing tail-latency spikes | Increase `memory.high` to 90% of `memory.max` or disable swapiness |
| PID_MAX_412 | `pthread_create` EAGAIN | Pod exceeded `podPidsLimit=1024` due to leaked gRPC worker threads | Cap thread pool size and enable idle thread eviction (`keepAliveTime=30s`) |

## Verification
Check `dmesg -T | grep -i oom-killer` on the worker node to confirm cgroup path.
