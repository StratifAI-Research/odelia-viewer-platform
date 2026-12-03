"""Optional browser WebSocket origin policy; does not authenticate clients."""

import os

from shared.http_urls import parse_http_url
from starlette.websockets import WebSocket


def _origin(value: str) -> tuple[str, str, int] | None:
    parsed = parse_http_url(value)
    if parsed is None or not parsed.hostname or parsed.path not in {"", "/"} or parsed.query:
        return None
    return parsed.scheme, parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)


def websocket_origin_allowed(websocket: WebSocket) -> bool:
    if os.getenv("CHAT_WEBSOCKET_ORIGIN_CHECK", "0") != "1":
        return True
    origins = websocket.headers.getlist("origin")
    if len(origins) != 1:
        return False
    candidate = _origin(origins[0])
    if candidate is None:
        return False
    # Same-host HTTP/HTTPS origins also cover a same-origin TLS-terminating proxy.
    # Ignore forwarded headers: only an explicitly configured origin or Host is trusted here.
    host = websocket.headers.get("host", "")
    allowed = {_origin(f"http://{host}"), _origin(f"https://{host}")}
    allowed.update(
        _origin(value.strip()) for value in os.getenv("CHAT_ALLOWED_ORIGINS", "").split(",")
    )
    allowed.discard(None)
    return candidate in allowed
