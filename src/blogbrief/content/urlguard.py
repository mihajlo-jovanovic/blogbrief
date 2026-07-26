"""Outbound URL validation -- the SSRF guard (spec 11.9, 17).

Spec 17 requires BlogBrief to "validate outbound URLs before fetching" and to
"reject private and loopback network targets by default". Spec 11.9 spells the
reject list out: unsupported schemes, `file:` URLs, loopback, link-local, and
private ranges unless `network.allow_private_networks` is set.

Two design points matter more than the list itself:

1. **Names are resolved, not trusted.** A hostname that looks public can
   resolve to `127.0.0.1` or `169.254.169.254`. Validation therefore resolves
   the host and checks *every* returned address, so a multi-A-record host
   cannot smuggle one private answer past the guard.

2. **Resolution is injectable.** `Resolver` is the seam: production passes
   `system_resolver`, tests pass a dictionary lookup. That is what lets the
   whole guard be exercised without a single DNS query.

The caller is responsible for re-validating each redirect hop -- see
`content.fetcher`, which follows redirects manually for exactly that reason.
There is an unavoidable TOCTOU gap between this check and the connection
(a DNS answer could change in between); closing it properly means pinning the
connection to the validated address, which is out of MVP scope (spec 2.2).
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit

from blogbrief import constants
from blogbrief.config import Config
from blogbrief.errors import DnsResolutionError, PrivateNetworkRejectedError, UrlRejectedError

IpAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


class Resolver(Protocol):
    """Hostname -> IP addresses. The injection seam that keeps tests offline."""

    def __call__(self, host: str) -> Sequence[str]: ...


def system_resolver(host: str) -> Sequence[str]:
    """Resolve `host` through the operating system (production only).

    Never called from the test suite: every test injects its own resolver, so
    the suite performs no DNS at all.
    """
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise DnsResolutionError(f"could not resolve host {host!r}: {exc}") from exc
    # `dict.fromkeys` de-duplicates while preserving resolver order.
    return tuple(dict.fromkeys(str(info[4][0]) for info in infos))


# Reasons an address is refused. Kept as constants so log lines and tests
# cannot drift apart.
REJECT_UNSPECIFIED = "unspecified"
REJECT_LOOPBACK = "loopback"
REJECT_LINK_LOCAL = "link-local"
REJECT_MULTICAST = "multicast"
REJECT_RESERVED = "reserved"
REJECT_PRIVATE = "private"

# Rejections that `network.allow_private_networks` waives.
#
# Spec 11.9 lists loopback and link-local as their own bullets and attaches the
# `allow_private_networks` escape hatch only to "private IP ranges". Loopback is
# nonetheless waived here, because the flag's entire purpose is local and lab
# operation -- against a `python -m http.server` fixture, say -- and that is a
# loopback address. Link-local is deliberately *not* waived: 169.254.169.254 is
# the cloud instance-metadata endpoint, i.e. the actual prize in an SSRF
# attack, and no legitimate blog is ever served from link-local space.
_WAIVED_BY_ALLOW_PRIVATE: frozenset[str] = frozenset({REJECT_PRIVATE, REJECT_LOOPBACK})


@dataclass(frozen=True)
class UrlPolicy:
    """What counts as an acceptable outbound URL (spec 7.2 `network`)."""

    allowed_schemes: tuple[str, ...] = constants.DEFAULT_ALLOWED_SCHEMES
    allow_private_networks: bool = False

    @classmethod
    def from_config(cls, config: Config) -> UrlPolicy:
        schemes = tuple(scheme.lower() for scheme in config.network.allowed_schemes)
        return cls(
            allowed_schemes=schemes or constants.DEFAULT_ALLOWED_SCHEMES,
            allow_private_networks=config.network.allow_private_networks,
        )


@dataclass(frozen=True)
class ValidatedUrl:
    """A URL that passed every check, with the addresses it validated against."""

    url: str
    scheme: str
    host: str
    port: int | None
    addresses: tuple[str, ...]


def validate_url(
    url: str,
    *,
    policy: UrlPolicy,
    resolver: Resolver = system_resolver,
) -> ValidatedUrl:
    """Validate one outbound URL (spec 11.9's reject list).

    Raises:
        UrlRejectedError: unparseable, relative, or a disallowed scheme --
            which is how `file:`, `ftp:`, `data:`, and `gopher:` are refused,
            since `network.allowed_schemes` only ever contains http/https
            (config validation enforces that, spec 7.4).
        DnsResolutionError: the hostname does not resolve.
        PrivateNetworkRejectedError: some resolved address is loopback,
            link-local, private, multicast, reserved, or unspecified.
    """
    raw = url.strip()
    if not raw:
        raise UrlRejectedError("refusing to fetch an empty URL")

    try:
        parts = urlsplit(raw)
    except ValueError as exc:
        raise UrlRejectedError(f"URL {url!r} could not be parsed: {exc}") from exc

    scheme = parts.scheme.lower()
    allowed = tuple(s.lower() for s in policy.allowed_schemes)
    if not scheme:
        raise UrlRejectedError(f"URL {url!r} is not absolute: no scheme")
    if scheme not in allowed:
        raise UrlRejectedError(
            f"URL {url!r} uses scheme {scheme!r}, which is not in the configured "
            f"allowed schemes ({', '.join(sorted(allowed))})"
        )

    try:
        port = parts.port
    except ValueError as exc:
        raise UrlRejectedError(f"URL {url!r} has an invalid port: {exc}") from exc

    host = (parts.hostname or "").strip()
    if not host:
        raise UrlRejectedError(f"URL {url!r} is not absolute: no host")

    addresses = _addresses_for(host, resolver=resolver, url=url)
    for address in addresses:
        reason = address_rejection(address, allow_private_networks=policy.allow_private_networks)
        if reason is not None:
            raise PrivateNetworkRejectedError(
                f"URL {url!r} resolves to {address}, which is a {reason} address"
            )

    return ValidatedUrl(url=raw, scheme=scheme, host=host, port=port, addresses=tuple(addresses))


def address_rejection(address: str | IpAddress, *, allow_private_networks: bool) -> str | None:
    """Return why `address` is refused, or `None` when it is acceptable."""
    try:
        ip = ipaddress.ip_address(address) if isinstance(address, str) else address
    except ValueError:
        # A resolver that returns a non-address is broken; treat the answer as
        # unusable rather than as implicitly safe.
        return REJECT_RESERVED

    ip = _unwrap(ip)
    reason = _classify(ip)
    if reason is None:
        return None
    if allow_private_networks and reason in _WAIVED_BY_ALLOW_PRIVATE:
        return None
    return reason


def _classify(ip: IpAddress) -> str | None:
    """Categorize an address, most specific category first.

    Order matters for the message only: IPv4 loopback is inside Python's
    `is_private` set, so loopback has to be tested first to be named as such.
    """
    if ip.is_unspecified:
        return REJECT_UNSPECIFIED
    if ip.is_loopback:
        return REJECT_LOOPBACK
    if ip.is_link_local:
        return REJECT_LINK_LOCAL
    if ip.is_multicast:
        return REJECT_MULTICAST
    if ip.is_reserved:
        return REJECT_RESERVED
    if ip.is_private:
        return REJECT_PRIVATE
    return None


def _unwrap(ip: IpAddress) -> IpAddress:
    """Unwrap IPv6 forms that embed an IPv4 address.

    `::ffff:127.0.0.1` and `2002:7f00:1::` are both routes to 127.0.0.1 that a
    naive IPv6 check would wave through.
    """
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        return mapped
    sixtofour = getattr(ip, "sixtofour", None)
    if sixtofour is not None:
        return sixtofour
    return ip


def _addresses_for(host: str, *, resolver: Resolver, url: str) -> tuple[str, ...]:
    """Resolve `host`, or return it unchanged when it is already an IP literal."""
    literal = _as_ip_literal(host)
    if literal is not None:
        return (str(literal),)

    addresses = tuple(str(address) for address in resolver(host))
    if not addresses:
        raise DnsResolutionError(f"host {host!r} in URL {url!r} resolved to no addresses")
    return addresses


def _as_ip_literal(host: str) -> IpAddress | None:
    """Parse `host` as a bare IP address, tolerating IPv6 bracket form."""
    candidate = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    try:
        return ipaddress.ip_address(candidate)
    except ValueError:
        return None


__all__ = [
    "IpAddress",
    "Resolver",
    "UrlPolicy",
    "ValidatedUrl",
    "address_rejection",
    "system_resolver",
    "validate_url",
]
