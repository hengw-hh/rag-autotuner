# Service Mesh TLS SNI Routing & Certificate Pinning Reference

## Overview
Internal Envoy sidecars terminate SPIFFE-based mTLS and route passthrough traffic using TLS Server Name Indication (SNI).

## TLS Fault Codes
| Code | Layer | Cause | Resolution |
| --- | --- | --- | --- |
| TLS_SNI_495 | Envoy Ingress | Client sent HTTP/1.1 Host header without matching TLS ClientHello SNI extension | Enable `sni_auto_host_rewrite: true` or upgrade client SDK to send SNI |
| SPIFFE_EXP_4012 | SDS Agent | Workload SVID expired after 1-hour TTL because spire-agent lost upstream connectivity | Restart `spire-agent` DaemonSet and check `spire-server` gRPC port 8081 |
| CIPHER_NEG_525 | TLS Handshake | Legacy partner client offered only TLS 1.1 ciphers rejected by strict TLS 1.2+ policy | Provision isolated legacy ingress listener with allow-listed partner CIDR |

## Verification
Use `openssl s_client -servername api.internal -connect 10.0.4.12:443 -showcerts` to inspect negotiated SANs.
