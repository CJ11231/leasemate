"""Who is the client? The key the rate limiter counts requests under.

Behind reverse proxies the TCP peer is the last proxy, and the real client is in X-Forwarded-For.
Each proxy *appends* the address it received the request from, so the header reads, left to right:

    <whatever the client wrote itself>, <client as seen by proxy 1>, ..., <proxy N-1>

and the TCP peer is proxy N. The client controls the left part, so we never read it. With N
trusted proxies we take the entry N places from the right of `XFF + [peer]`. Prepending fake
addresses changes nothing there, so the limit cannot be bypassed by spoofing the header.

This only holds if N matches the deployment exactly and the API is reachable only through those
proxies. Default N = 0: the header is ignored completely.
"""

import ipaddress
import logging

log = logging.getLogger("leasemate")


def forwarded_chain(xff_headers: list[str], peer: str) -> list[str]:
    """All X-Forwarded-For entries (several headers count as one list, in order), then the peer."""
    entries = [e.strip() for header in xff_headers for e in header.split(",")]
    return [e for e in entries if e] + [peer]


def client_key(peer: str, xff_headers: list[str], trusted_hops: int) -> str:
    """The rate-limit key for one request: an IPv4 address or an IPv6 /64 network."""
    # To find N for a new host: with LOG_LEVEL=DEBUG, one request without the header shows how
    # many entries the host's proxies add (N = that count). Counts only, never addresses.
    log.debug(
        "client ip: %d X-Forwarded-For entries, trusted hops %d",
        len(forwarded_chain(xff_headers, peer)) - 1,
        trusted_hops,
    )
    chain = forwarded_chain(xff_headers, peer) if trusted_hops > 0 else [peer]
    # N proxies from the right. A shorter chain means a proxy sent no header; its leftmost entry
    # was still written by a proxy we trust, so taking it cannot be spoofed.
    candidate = chain[-(trusted_hops + 1)] if len(chain) > trusted_hops else chain[0]
    key = _normalize(candidate)
    if key is None:
        # A trusted proxy wrote something that is not an IP: the hop count is probably wrong.
        log.warning("client ip: forwarded entry is not an IP address; using the TCP peer")
        key = _normalize(peer) or peer
    return key


def _normalize(value: str) -> str | None:
    """Canonical text of an IP; IPv6 grouped by /64 (one user or household usually owns one)."""
    try:
        ip = ipaddress.ip_address(value)
    except ValueError:
        return None
    if ip.version == 6:
        if ip.ipv4_mapped:  # "::ffff:1.2.3.4" is just an IPv4 client
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network(f"{ip}/64", strict=False))
    return str(ip)
