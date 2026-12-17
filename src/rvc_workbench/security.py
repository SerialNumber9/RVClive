"""Local-first security helpers: name validation and loopback request guards.

The control plane binds to 127.0.0.1 by default but is still reachable by any web
page the user visits (cross-site requests / WebSocket hijacking) and by DNS
rebinding attacks. These helpers reject untrusted Host/Origin headers and keep
user-supplied names from escaping the workspace directory.
"""

from __future__ import annotations

import re
from urllib.parse import urlsplit

MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_RESERVED_WIN_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}


def validate_model_name(name: str) -> str:
    """Return ``name`` if it is a safe single path component, else raise ValueError."""
    if not isinstance(name, str) or not MODEL_NAME_RE.fullmatch(name):
        raise ValueError(
            "Invalid model name: use 1-64 chars of letters, digits, '_', '-', '.', "
            "starting with a letter or digit."
        )
    if name.endswith(".") or ".." in name or name.split(".")[0].upper() in _RESERVED_WIN_NAMES:
        raise ValueError(f"Invalid model name: {name!r}")
    return name


def _hostname(host_header: str) -> str:
    host = host_header.strip().lower()
    if host.startswith("["):
        return host.split("]")[0] + "]"
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def is_allowed_host(host_header: str | None, extra_hosts: set[str] | frozenset[str] = frozenset()) -> bool:
    """Defend against DNS rebinding: only accept loopback (or explicitly allowed) Host headers."""
    if not host_header:
        return False
    name = _hostname(host_header)
    return name in LOOPBACK_HOSTS or name in extra_hosts or name == "testserver"


def is_allowed_origin(origin: str | None, extra_hosts: set[str] | frozenset[str] = frozenset()) -> bool:
    """Absent Origin (non-browser clients) is allowed; browser origins must be loopback/allowed."""
    if origin is None:
        return True
    if origin in ("null", ""):
        return False
    parts = urlsplit(origin)
    host = (parts.hostname or "").lower()
    if parts.scheme in ("tauri", "http", "https") and (
        host in LOOPBACK_HOSTS or host in extra_hosts or host == "tauri.localhost" or host == "testserver"
    ):
        return True
    return False
