"""The single shared URL canonicalization function (spec section 10).

Spec 10 is explicit that there is *one* canonicalization function, used both
for source comparison (spec 8.4 reconciles BlogWatcher sources by canonical
URL) and for article deduplication (spec 8.4/9.2: `articles.canonical_url`
is unique). Everything that needs a comparable URL must call
`canonicalize_url` here rather than rolling its own normalization.
"""

from __future__ import annotations

from collections.abc import Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from blogbrief import constants
from blogbrief.errors import UrlCanonicalizationError

# Scheme -> port that is implied by the scheme and therefore removed.
_DEFAULT_PORTS: dict[str, int] = {"http": 80, "https": 443}


def canonicalize_url(
    url: str,
    *,
    allowed_schemes: Sequence[str] = constants.DEFAULT_ALLOWED_SCHEMES,
) -> str:
    """Return the canonical form of `url` per spec section 10.

    Args:
        url: An absolute URL.
        allowed_schemes: The schemes accepted, normally
            `config.network.allowed_schemes` (spec 7.2).

    Raises:
        UrlCanonicalizationError: if the URL is unparseable, is not absolute,
            or uses a scheme outside `allowed_schemes`.
    """
    raw = url.strip()
    if not raw:
        raise UrlCanonicalizationError("URL is empty")

    try:
        parts = urlsplit(raw)
    except ValueError as exc:
        raise UrlCanonicalizationError(f"URL {url!r} could not be parsed: {exc}") from exc

    scheme = parts.scheme.lower()
    if not scheme:
        raise UrlCanonicalizationError(
            f"URL {url!r} is not absolute: no scheme (expected one of "
            f"{', '.join(allowed_schemes)})"
        )

    normalized_allowed = {s.lower() for s in allowed_schemes}
    if scheme not in normalized_allowed:
        raise UrlCanonicalizationError(
            f"URL {url!r} uses scheme {scheme!r}, which is not in the configured "
            f"allowed schemes ({', '.join(sorted(normalized_allowed))})"
        )

    netloc = _canonical_netloc(parts, url=url, scheme=scheme)

    # Spec 10: preserve path case, and avoid aggressive trailing-slash
    # normalization for non-root paths -- so the path is passed through
    # untouched apart from normalizing an empty path to "/".
    path = parts.path or "/"

    query = _canonical_query(parts.query)

    # Spec 10: remove URL fragments -- the fragment is dropped, not emptied.
    return urlunsplit((scheme, netloc, path, query, ""))


def try_canonicalize_url(
    url: str,
    *,
    allowed_schemes: Sequence[str] = constants.DEFAULT_ALLOWED_SCHEMES,
) -> str | None:
    """Canonicalize `url`, returning `None` instead of raising when it cannot
    be canonicalized.

    Intended for callers that collect problems rather than aborting, such as
    configuration validation (spec 7.4) and reconciliation of BlogWatcher
    rows that predate the current configuration (spec 8.4).
    """
    try:
        return canonicalize_url(url, allowed_schemes=allowed_schemes)
    except UrlCanonicalizationError:
        return None


def _canonical_netloc(parts, *, url: str, scheme: str) -> str:  # noqa: ANN001
    """Lowercase the host, drop a port that the scheme already implies."""
    try:
        port = parts.port
    except ValueError as exc:
        raise UrlCanonicalizationError(f"URL {url!r} has an invalid port: {exc}") from exc

    host = (parts.hostname or "").lower()
    if not host:
        raise UrlCanonicalizationError(f"URL {url!r} is not absolute: no host")

    # An IPv6 literal loses its brackets via `hostname`; restore them.
    if ":" in host:
        host = f"[{host}]"

    netloc = host
    if port is not None and port != _DEFAULT_PORTS.get(scheme):
        netloc = f"{netloc}:{port}"

    # Userinfo case is preserved: credentials are case-sensitive, unlike the
    # host. It is retained rather than stripped so the canonical URL still
    # addresses the same resource.
    if parts.username:
        userinfo = parts.username
        if parts.password:
            userinfo = f"{userinfo}:{parts.password}"
        netloc = f"{userinfo}@{netloc}"

    return netloc


def _canonical_query(query: str) -> str:
    """Drop known tracking parameters, keep everything else, sort the rest."""
    if not query:
        return ""

    pairs = parse_qsl(query, keep_blank_values=True)
    retained = [
        (key, value)
        for key, value in pairs
        if key.lower() not in constants.TRACKING_QUERY_PARAMETERS
    ]
    if not retained:
        return ""

    # Sorted by (key, value) so repeated keys have a deterministic order too.
    retained.sort()
    return urlencode(retained)
