"""The SSRF guard (spec 11.9's reject list, spec 17).

Every test injects its own resolver, so nothing here performs a DNS query.
"""

from __future__ import annotations

import pytest

from blogbrief.content.urlguard import (
    REJECT_LINK_LOCAL,
    REJECT_LOOPBACK,
    REJECT_MULTICAST,
    REJECT_PRIVATE,
    REJECT_RESERVED,
    REJECT_UNSPECIFIED,
    UrlPolicy,
    address_rejection,
    validate_url,
)
from blogbrief.errors import (
    DnsResolutionError,
    PrivateNetworkRejectedError,
    UrlRejectedError,
)
from tests.conftest import PUBLIC_TEST_ADDRESS, fake_resolver, make_config

DEFAULT = UrlPolicy()
PERMISSIVE = UrlPolicy(allow_private_networks=True)


def test_a_public_url_validates_and_reports_what_it_resolved_to() -> None:
    validated = validate_url(
        "https://blog.example.test/post",
        policy=DEFAULT,
        resolver=fake_resolver({"blog.example.test": ["93.184.216.34", "93.184.216.35"]}),
    )

    assert validated.scheme == "https"
    assert validated.host == "blog.example.test"
    assert validated.port is None
    assert validated.addresses == ("93.184.216.34", "93.184.216.35")


# ---------------------------------------------------------------------------
# Spec 11.9: unsupported schemes and file URLs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://files.example.test/x",
        "gopher://example.test/",
        "data:text/html,<h1>hi</h1>",
        "javascript:alert(1)",
    ],
)
def test_schemes_outside_the_allow_list_are_rejected(url: str) -> None:
    """`file:` and friends never reach the network (spec 11.9, 17)."""
    with pytest.raises(UrlRejectedError):
        validate_url(url, policy=DEFAULT, resolver=fake_resolver())


def test_the_allow_list_is_honored() -> None:
    """`network.allowed_schemes` is authoritative (spec 7.2)."""
    https_only = UrlPolicy(allowed_schemes=("https",))
    with pytest.raises(UrlRejectedError, match="not in the configured"):
        validate_url("http://blog.example.test/", policy=https_only, resolver=fake_resolver())

    validate_url("https://blog.example.test/", policy=https_only, resolver=fake_resolver())


@pytest.mark.parametrize(
    "url",
    ["", "   ", "/relative/path", "blog.example.test/post", "https://", "https:///path"],
)
def test_unparseable_or_relative_urls_are_rejected(url: str) -> None:
    with pytest.raises(UrlRejectedError):
        validate_url(url, policy=DEFAULT, resolver=fake_resolver())


def test_an_invalid_port_is_rejected() -> None:
    with pytest.raises(UrlRejectedError, match="invalid port"):
        validate_url(
            "https://blog.example.test:notaport/", policy=DEFAULT, resolver=fake_resolver()
        )


# ---------------------------------------------------------------------------
# Spec 11.9: loopback, link-local, private
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("address", "reason"),
    [
        ("127.0.0.1", REJECT_LOOPBACK),
        ("::1", REJECT_LOOPBACK),
        ("169.254.169.254", REJECT_LINK_LOCAL),
        ("fe80::1", REJECT_LINK_LOCAL),
        ("10.0.0.5", REJECT_PRIVATE),
        ("192.168.1.10", REJECT_PRIVATE),
        ("172.16.4.4", REJECT_PRIVATE),
        ("fd00::1", REJECT_PRIVATE),
        ("0.0.0.0", REJECT_UNSPECIFIED),
        ("::", REJECT_UNSPECIFIED),
        ("224.0.0.1", REJECT_MULTICAST),
        ("240.0.0.1", REJECT_RESERVED),
    ],
)
def test_each_rejected_address_class_is_named(address: str, reason: str) -> None:
    assert address_rejection(address, allow_private_networks=False) == reason


def test_a_public_address_is_accepted() -> None:
    assert address_rejection(PUBLIC_TEST_ADDRESS, allow_private_networks=False) is None
    assert address_rejection("2606:4700::1111", allow_private_networks=False) is None


@pytest.mark.parametrize("address", ["::ffff:127.0.0.1", "::ffff:10.0.0.1", "2002:7f00:1::"])
def test_ipv6_forms_that_embed_an_ipv4_address_are_unwrapped(address: str) -> None:
    """`::ffff:127.0.0.1` and 6to4 are routes to the same private targets."""
    assert address_rejection(address, allow_private_networks=False) is not None


def test_a_resolver_answer_that_is_not_an_address_is_refused() -> None:
    assert address_rejection("not-an-address", allow_private_networks=False) == REJECT_RESERVED


def test_a_hostname_resolving_to_a_private_address_is_rejected() -> None:
    """The name looks public; only resolution reveals the target."""
    with pytest.raises(PrivateNetworkRejectedError, match="loopback"):
        validate_url(
            "https://totally-public.example.test/",
            policy=DEFAULT,
            resolver=fake_resolver({"totally-public.example.test": ["127.0.0.1"]}),
        )


def test_one_private_answer_among_several_rejects_the_whole_name() -> None:
    """A multi-A-record host cannot smuggle a private answer past the guard."""
    with pytest.raises(PrivateNetworkRejectedError):
        validate_url(
            "https://mixed.example.test/",
            policy=DEFAULT,
            resolver=fake_resolver({"mixed.example.test": [PUBLIC_TEST_ADDRESS, "10.0.0.9"]}),
        )


def test_an_ip_literal_is_checked_without_resolution() -> None:
    def explode(host: str) -> list[str]:  # pragma: no cover - must not be called
        raise AssertionError("an IP literal must not be resolved")

    with pytest.raises(PrivateNetworkRejectedError, match="link-local"):
        validate_url("http://169.254.169.254/latest/meta-data", policy=DEFAULT, resolver=explode)


def test_a_bracketed_ipv6_literal_is_checked_too() -> None:
    with pytest.raises(PrivateNetworkRejectedError, match="loopback"):
        validate_url("http://[::1]:8080/x", policy=DEFAULT, resolver=fake_resolver())


# ---------------------------------------------------------------------------
# `network.allow_private_networks`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("address", ["10.0.0.5", "192.168.1.10", "127.0.0.1"])
def test_allow_private_networks_waives_private_and_loopback(address: str) -> None:
    assert address_rejection(address, allow_private_networks=False) is not None
    assert address_rejection(address, allow_private_networks=True) is None


def test_allow_private_networks_still_refuses_link_local_and_multicast() -> None:
    """169.254.169.254 is the cloud metadata endpoint; no flag unlocks it."""
    for address in ("169.254.169.254", "fe80::1", "224.0.0.1", "0.0.0.0"):
        assert address_rejection(address, allow_private_networks=True) is not None


def test_the_flag_reaches_the_policy_through_configuration(tmp_path) -> None:
    config = make_config(tmp_path, network={"allow_private_networks": True})
    assert UrlPolicy.from_config(config).allow_private_networks is True

    default_config = make_config(tmp_path)
    policy = UrlPolicy.from_config(default_config)
    assert policy.allow_private_networks is False
    assert policy.allowed_schemes == ("https", "http")

    validate_url(
        "http://localhost:8000/feed.xml",
        policy=UrlPolicy.from_config(config),
        resolver=fake_resolver({"localhost": ["127.0.0.1"]}),
    )


# ---------------------------------------------------------------------------
# Resolution failures
# ---------------------------------------------------------------------------


def test_a_name_that_does_not_resolve_raises() -> None:
    with pytest.raises(DnsResolutionError):
        validate_url(
            "https://gone.example.test/",
            policy=DEFAULT,
            resolver=fake_resolver(default=None),
        )


def test_a_name_that_resolves_to_nothing_raises() -> None:
    with pytest.raises(DnsResolutionError, match="no addresses"):
        validate_url(
            "https://empty.example.test/",
            policy=DEFAULT,
            resolver=fake_resolver({"empty.example.test": []}),
        )


def test_dns_failure_is_not_retryable() -> None:
    """Spec 15.3 does not list resolution failure among the transient cases."""
    assert DnsResolutionError("x").retryable is False
