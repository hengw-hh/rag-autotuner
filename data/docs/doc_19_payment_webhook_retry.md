# Payment Real-Time Webhook Delivery & Retry Policy

## Scope
Covers asynchronous HTTP POST webhook notifications (`payment.succeeded`, `payment.failed`, `refund.created`) sent to merchant callback URLs in real time.

## Delivery Guarantees & Backoff
- Signature verification header: `X-Pay-Signature-256` (HMAC-SHA256 over `timestamp + "." + raw_body`)
- Timeout per attempt: 5 seconds connect + read
- Retry schedule: 6 attempts over 4 hours (`30s, 2m, 10m, 30m, 1h, 2h`)
- Dead-letter handling: After 6 consecutive non-2xx responses, events move to `webhook_dlq` and merchant receives an email alert; replay via `POST /v3/webhooks/{event_id}/replay`.
