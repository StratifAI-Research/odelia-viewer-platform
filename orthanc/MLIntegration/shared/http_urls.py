"""HTTP URL validation shared by DICOM retrieval and browser origin checks."""

from urllib.parse import SplitResult, urlsplit


def parse_http_url(value: str) -> SplitResult | None:
    """Return a parsed HTTP(S) URL with a valid host and optional port."""
    if "\\" in value or any(c.isspace() or ord(c) < 32 for c in value):
        return None
    try:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.fragment
            or parsed.port == 0
        ):
            return None
    except ValueError:
        # urlsplit and the port accessor reject malformed hosts or ports.
        return None
    return parsed
