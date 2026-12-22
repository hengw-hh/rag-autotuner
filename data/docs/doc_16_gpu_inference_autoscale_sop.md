# LLM Inference Cluster Autoscaling & KV-Cache Tuning SOP

## Overview
Internal vLLM inference clusters serve embedding and chat completions on A100/H100 node pools. Scaling decisions rely on queue depth and KV-cache utilization rather than raw GPU SM utilization.

## Inference Pool Parameter Table
| Parameter | Interactive Chat Pool | Batch Eval Pool | Safety Limit |
| --- | --- | --- | --- |
| `gpu_memory_utilization` | `0.88` | `0.93` | `<= 0.95` |
| `max_num_seqs` | `64` | `128` | `256` |
| `max_model_len` | `8192` | `16384` | `32768` |
| `kv_cache_scale_up_threshold` | `75%` | `85%` | `90%` |
| `scale_down_stabilization_sec` | `600s` | `300s` | `>= 180s` |

## Capacity & Degradation Steps
Step 1: Monitor `vllm:num_requests_waiting` and `vllm:gpu_cache_usage_perc` in Prometheus every 15 seconds via KEDA ScaledObject triggers.
Step 2: Trigger horizontal replica scale-up whenever `gpu_cache_usage_perc > 75%` or `num_requests_waiting > 12` for 60 consecutive seconds.
Step 3: Keep warm pre-pulled container images on NVMe host cache to cut cold-start model loading from 180 seconds down to 42 seconds.
Step 4: Enforce per-tenant token-per-minute (TPM) quotas at the LLM proxy to prevent batch evaluation jobs from starving interactive chat pools.
Step 5 (OOM / Preemption Recovery): If `vllm:num_preemptions_total` spikes above 5/min, reduce `max_num_seqs` by 25%, cap incoming `max_tokens` to 1024 via gateway policy `LLM_DEGRADE_MAX_TOKENS=1024`, and verify prefix caching (`--enable-prefix-caching`) is active for shared system prompts.
