# Edge Anycast BGP Session Flap & Route Dampening Guide

## Overview
Global POP ingress nodes announce `/24` Anycast prefixes via eBGP with BFD (Bidirectional Forwarding Detection) enabled for sub-second failover.

## BGP Diagnostic Codes
| Code | Component | Cause | Remediation |
| --- | --- | --- | --- |
| BGP_FLAP_208 | FRR / BFD | Micro-burst packet loss on transit link triggered 3x100ms BFD holddown | Raise BFD `min-rx` to 300ms and apply BGP graceful-restart (`restart-time 120`) |
| BGP_RPKI_603 | Route Filter | ROA (Route Origin Authorization) marked prefix `Invalid` due to mismatched maxLength | Update RPKI ROA record in RIR portal to match `/24` maxLength |
| ECMP_HASH_419 | L4 LB | Asymmetric TCP SYN-ACK path after ECMP weight rebalance | Enable consistent Maglev hashing (`lb_hash=maglev_v2`) across POP load balancers |

## Escalation
Capture `vtysh -c "show bgp summary"` before draining an edge POP.
