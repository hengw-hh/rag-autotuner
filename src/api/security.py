"""Security boundary helpers: SSRF URL validation, webhook HMAC signing, and optional API auth."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
import time
from urllib.parse import urlparse

from fastapi import Header, HTTPException

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_ALWAYS_BLOCKED_HOSTS = frozenset({"metadata.google.internal", "metadata.goog"})
_ALWAYS_BLOCKED_NETWORKS = (
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("::/128"),
)
_LOCAL_PRIVATE_NETWORKS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("fc00::/7"),
)


def _parse_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    candidate = host.split("%", 1)[0]
    try:
        return ipaddress.ip_address(candidate)
    except ValueError:
        return None


def _resolve_allow_local(allow_local: bool | None) -> bool:
    if allow_local is not None:
        return allow_local
    raw = os.getenv("ALLOW_LOCAL_TARGET_URLS", "true").strip().lower()
    return raw in {"", "1", "true", "yes", "on"}


def validate_target_url(url: str, *, allow_local: bool | None = None) -> str:
    """Validate an external target URL against SSRF and unsupported scheme attacks."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)

    scheme = (parsed.scheme or "").lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise ValueError(
            f"Unsupported URL scheme '{parsed.scheme}': only http and https are allowed"
        )

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise ValueError("Target URL must include a non-empty hostname")

    if hostname in _ALWAYS_BLOCKED_HOSTS:
        raise ValueError(f"Blocked cloud metadata target hostname: '{hostname}'")

    local_allowed = _resolve_allow_local(allow_local)

    ip_obj = _parse_ip(hostname)
    if ip_obj is not None:
        candidates: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip_obj]
        if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
            candidates.append(ip_obj.ipv4_mapped)

        for addr in candidates:
            if any(addr in net for net in _ALWAYS_BLOCKED_NETWORKS):
                raise ValueError(
                    f"Blocked link-local, metadata, or unspecified IP target: '{hostname}'"
                )
            if not local_allowed and any(addr in net for net in _LOCAL_PRIVATE_NETWORKS):
                raise ValueError(f"Blocked local or private network IP target: '{hostname}'")
    elif not local_allowed and (hostname == "localhost" or hostname.endswith(".localhost")):
        raise ValueError(f"Blocked local target hostname: '{hostname}'")

    return cleaned


def sign_webhook_payload(
    body_bytes: bytes,
    secret: str,
    *,
    timestamp: str | None = None,
) -> dict[str, str]:
    """Compute HMAC-SHA256 webhook signature headers for raw request body bytes."""
    ts = timestamp or str(int(time.time()))
    message = f"{ts}.".encode() + body_bytes
    digest = hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()
    return {
        "X-AutoTuner-Timestamp": ts,
        "X-AutoTuner-Signature": f"sha256={digest}",
    }


def verify_webhook_signature(
    body_bytes: bytes,
    secret: str,
    signature: str,
    timestamp: str,
) -> bool:
    """Verify a webhook HMAC-SHA256 signature in constant time."""
    if not secret or not signature or not timestamp:
        return False
    expected = sign_webhook_payload(body_bytes, secret, timestamp=timestamp)[
        "X-AutoTuner-Signature"
    ]
    return hmac.compare_digest(expected, signature)


def require_api_auth(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> None:
    """Enforce optional API_AUTH_TOKEN via Authorization Bearer or X-API-Key header."""
    expected = os.getenv("API_AUTH_TOKEN", "").strip()
    if not expected:
        return

    provided = ""
    if authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            provided = parts[1].strip()
    if not provided and x_api_key:
        provided = x_api_key.strip()

    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: missing or invalid API token",
        )
