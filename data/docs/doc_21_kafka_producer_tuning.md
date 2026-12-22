# Kafka Producer Throughput & Durability Tuning Guide

## Scope
Guidelines for Java/Go services publishing events into production Kafka brokers (Producer side only).

## Recommended Producer Settings
- `acks=all` combined with broker `min.insync.replicas=2` for zero acknowledged message loss
- `enable.idempotence=true` and `max.in.flight.requests.per.connection=5` to prevent out-of-order duplicates on retry
- `linger.ms=15` and `batch.size=65536` (64 KB) with `compression.type=zstd` to reduce broker network I/O by ~55%
- `delivery.timeout.ms=120000` with `buffer.memory=67108864` (64 MB) to absorb brief broker leader elections.
