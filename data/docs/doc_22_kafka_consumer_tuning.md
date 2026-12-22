# Kafka Consumer Group Rebalance & Backpressure Tuning Guide

## Scope
Guidelines for downstream worker pools reading events from Kafka partitions (Consumer side only).

## Recommended Consumer Settings
- `partition.assignment.strategy=CooperativeStickyAssignor` to eliminate stop-the-world consumer group rebalances
- `max.poll.records=250` and `max.poll.interval.ms=300000` (5 minutes) so slow DB writes do not trigger false heartbeat evictions
- `session.timeout.ms=45000` with `heartbeat.interval.ms=10000`
- `enable.auto.commit=false`; commit offsets manually only after idempotent sink persistence succeeds to guarantee at-least-once processing.
