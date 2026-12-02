"""Client identity for rate limiting: X-Forwarded-For is trusted exactly `trusted_hops` deep."""

import logging

import pytest

from app.ops.client_ip import client_key, forwarded_chain


def test_chain_joins_several_headers_in_order_and_ends_with_the_peer() -> None:
    assert forwarded_chain(["1.1.1.1, 2.2.2.2", " 3.3.3.3 ", ""], "10.0.0.9") == [
        "1.1.1.1",
        "2.2.2.2",
        "3.3.3.3",
        "10.0.0.9",
    ]


def test_without_trusted_proxies_the_header_is_ignored() -> None:
    assert client_key("203.0.113.7", ["198.51.100.1"], trusted_hops=0) == "203.0.113.7"


def test_one_proxy_the_entry_it_appended_is_the_client() -> None:
    # nginx (peer 172.18.0.5) appended the browser's address 203.0.113.7.
    assert client_key("172.18.0.5", ["203.0.113.7"], trusted_hops=1) == "203.0.113.7"


@pytest.mark.parametrize(
    "spoofed",
    [
        ["1.2.3.4"],  # one fake entry
        ["1.2.3.4, 5.6.7.8"],  # several fake entries
        ["1.2.3.4", "5.6.7.8"],  # in separate headers
        ["not-an-ip"],
    ],
)
def test_spoofed_left_entries_never_change_the_key(spoofed: list[str]) -> None:
    # What the client sent itself comes first; nginx appends the real address after it.
    xff = [*spoofed[:-1], f"{spoofed[-1]}, 203.0.113.7"]
    assert client_key("172.18.0.5", xff, trusted_hops=1) == "203.0.113.7"


def test_two_proxies_count_two_from_the_right() -> None:
    xff = ["9.9.9.9, 203.0.113.7, 10.1.1.1"]  # spoof, client, first proxy
    assert client_key("10.2.2.2", xff, trusted_hops=2) == "203.0.113.7"


def test_a_short_chain_takes_the_leftmost_entry_written_by_a_trusted_proxy() -> None:
    # Expecting 2 proxies, but only one header entry: both entries come from trusted proxies.
    assert client_key("10.2.2.2", ["10.1.1.1"], trusted_hops=2) == "10.1.1.1"
    assert client_key("10.2.2.2", [], trusted_hops=1) == "10.2.2.2"


def test_a_garbage_entry_from_a_proxy_falls_back_to_the_peer() -> None:
    assert client_key("10.2.2.2", ["garbage"], trusted_hops=1) == "10.2.2.2"


def test_ipv6_clients_are_grouped_by_their_64_prefix() -> None:
    a = client_key("2001:db8:1:2:aaaa::1", [], trusted_hops=0)
    b = client_key("2001:db8:1:2:bbbb::2", [], trusted_hops=0)
    other = client_key("2001:db8:1:3::1", [], trusted_hops=0)
    assert a == b == "2001:db8:1:2::/64"
    assert other != a


def test_ipv4_mapped_ipv6_is_the_ipv4_client() -> None:
    assert client_key("::ffff:203.0.113.7", [], trusted_hops=0) == "203.0.113.7"


def test_a_non_ip_peer_is_used_as_is() -> None:
    assert client_key("testclient", [], trusted_hops=0) == "testclient"


def test_debug_log_counts_forwarded_entries_without_addresses(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG, logger="leasemate"):
        client_key("10.0.0.2", ["203.0.113.7, 10.0.0.1"], trusted_hops=0)
    assert "2 X-Forwarded-For entries, trusted hops 0" in caplog.text
    assert "203.0.113.7" not in caplog.text and "10.0.0" not in caplog.text
