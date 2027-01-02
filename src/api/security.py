"""Security boundary helpers: SSRF DNS/IP guard, path whitelist, redaction, HMAC, and API auth."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
import socket
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import Header, HTTPException

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_ALWAYS_BLOCKED_HOSTS = frozenset({"metadata.google.internal", "metadata.goog"})
_ALWAYS_BLOCKED_NETWORKS = (
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("224.0.0.0/4"),
    ipaddress.ip_network("ff00::/8"),
    ipaddress.ip_network("240.0.0.0/4"),
)
_PRIVATE_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("fc00::/7"),
)
_LOOPBACK_NETWORKS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
)

_SENSITIVE_EXACT_KEYS = frozenset(
    {
        "api_key",
        "webhook_secret",
        "embedding_api_key",
        "auth_token",
        "access_token",
        "secret",
        "password",
        "token",
    }
)
_SENSITIVE_SUFFIXES = ("_api_key", "_secret", "_token", "_password")
_NON_SENSITIVE_KEYS = frozenset(
    {
        "api_key_header",
        "api_key_env",
        "webhook_secret_env",
        "embedding_api_key_env",
        "max_total_tokens",
        "max_context_tokens",
    }
)
REDACTED_SECRET_VALUE = "***REDACTED***"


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


def _resolve_allow_private(allow_private: bool | None) -> bool:
    if allow_private is not None:
        return allow_private
    raw = os.getenv("ALLOW_PRIVATE_TARGET_URLS", "false").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _check_ip_address(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    label: str,
    local_allowed: bool,
    private_allowed: bool,
) -> None:
    candidates: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip_obj]
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        candidates.append(ip_obj.ipv4_mapped)

    for addr in candidates:
        if any(addr in net for net in _ALWAYS_BLOCKED_NETWORKS):
            raise ValueError(
                f"Blocked link-local, metadata, reserved, or unspecified IP target: '{label}'"
            )
        if not private_allowed and any(addr in net for net in _PRIVATE_NETWORKS):
            raise ValueError(f"Blocked private network IP target: '{label}'")
        if not local_allowed and any(addr in net for net in _LOOPBACK_NETWORKS):
            raise ValueError(f"Blocked local loopback IP target: '{label}'")


def validate_target_url(
    url: str,
    *,
    allow_local: bool | None = None,
    allow_private: bool | None = None,
) -> str:
    """Validate an external target URL against literal IP and DNS-resolved SSRF attacks."""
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
    private_allowed = _resolve_allow_private(allow_private)

    ip_obj = _parse_ip(hostname)
    if ip_obj is not None:
        _check_ip_address(
            ip_obj,
            label=hostname,
            local_allowed=local_allowed,
            private_allowed=private_allowed,
        )
        return cleaned

    if not local_allowed and (hostname == "localhost" or hostname.endswith(".localhost")):
        raise ValueError(f"Blocked local target hostname: '{hostname}'")

    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        addr_infos = []

    for info in addr_infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        resolved_host = str(sockaddr[0])
        resolved_ip = _parse_ip(resolved_host)
        if resolved_ip is not None:
            _check_ip_address(
                resolved_ip,
                label=f"{hostname} -> {resolved_host}",
                local_allowed=local_allowed,
                private_allowed=private_allowed,
            )

    return cleaned


def is_js_source_patch_allowed() -> bool:
    """Return True only when server env explicitly permits API-submitted js_source_path."""
    return os.getenv("ALLOW_JS_SOURCE_PATCH", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _resolve_allowed_path_roots(extra_roots: list[Path] | None = None) -> list[Path]:
    raw_env = os.getenv("ALLOWED_TARGET_PATH_ROOTS", "").strip()
    if raw_env:
        roots: list[Path] = []
        for chunk in raw_env.split(os.pathsep):
            for part in chunk.split(","):
                item = part.strip()
                if item:
                    roots.append(Path(item).expanduser().resolve())
        return roots

    defaults: list[Path] = [Path.cwd().resolve()]
    if extra_roots:
        for root in extra_roots:
            resolved = Path(root).expanduser().resolve()
            if resolved not in defaults:
                defaults.append(resolved)
    return defaults


def validate_local_path(
    raw_path: str,
    *,
    field_name: str,
    allowed_roots: list[Path] | None = None,
) -> Path:
    """Ensure a user-supplied path has no traversal and stays within allowed roots."""
    cleaned = str(raw_path or "").strip()
    if not cleaned:
        raise ValueError(f"Path '{field_name}' must be non-empty")
    if "\x00" in cleaned:
        raise ValueError(f"Path '{field_name}' contains invalid null byte")

    raw_obj = Path(cleaned)
    if ".." in raw_obj.parts:
        raise ValueError(f"Path traversal '..' is not allowed in '{field_name}'")

    resolved = raw_obj.expanduser().resolve()
    roots = _resolve_allowed_path_roots(extra_roots=allowed_roots)
    if not any(resolved == root or resolved.is_relative_to(root) for root in roots):
        raise ValueError(
            f"Path '{field_name}' ({resolved}) is outside allowed root directories"
        )
    return resolved


def is_sensitive_setting_key(key: str) -> bool:
    """Return True if a target setting key holds a secret/credential."""
    low = str(key).strip().lower()
    if low in _NON_SENSITIVE_KEYS or low.endswith("_env"):
        return False
    return low in _SENSITIVE_EXACT_KEYS or any(low.endswith(suf) for suf in _SENSITIVE_SUFFIXES)


def redact_target_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of target settings with sensitive credentials masked."""
    out: dict[str, Any] = {}
    for key, val in settings.items():
        if is_sensitive_setting_key(key) and val is not None and str(val).strip() != "":
            out[key] = REDACTED_SECRET_VALUE
        elif isinstance(val, dict):
            out[key] = redact_target_settings(val)
        else:
            out[key] = val
    return out


def redact_target_profile(profile_dict: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a serialized TargetProfile dict with settings secrets masked."""
    copy_dict = dict(profile_dict)
    settings = copy_dict.get("settings")
    if isinstance(settings, dict):
        copy_dict["settings"] = redact_target_settings(settings)
    return copy_dict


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
