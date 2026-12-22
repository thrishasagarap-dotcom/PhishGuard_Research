import ipaddress, socket
from urllib.parse import urlparse

PRIVATE_NETS = [
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
]

def _is_private(addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return False
    return any(ip in net for net in PRIVATE_NETS) or ip.is_loopback or ip.is_link_local

def resolve_and_check(host: str) -> bool:
    """Block hosts that resolve to private addresses; unresolved URLs can still be analyzed."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return True
    for info in infos:
        addr = info[4][0]
        if _is_private(addr):
            return False
    return True

def validate_url(raw: str) -> tuple[bool, str]:
    """Return (ok, normalized_url_or_error). Never raises."""
    if not raw or len(raw) > 2048:
        return False, "URL must be 1–2048 characters."
    if "://" not in raw:
        raw_scheme = urlparse(raw).scheme.lower()
        port = raw.partition(":")[2].split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
        if raw_scheme and (raw_scheme in ("http", "https") or not port.isdigit()):
            return False, "Only http/https URLs are allowed."
    candidate = raw if "://" in raw else "https://" + raw
    try:
        parsed = urlparse(candidate)
    except ValueError:
        return False, "URL could not be parsed."
    if parsed.scheme not in ("http", "https"):
        return False, "Only http/https are allowed."
    host = parsed.hostname or ""
    if not host or " " in host:
        return False, "Invalid hostname."
    if not resolve_and_check(host):
        return False, "Host does not resolve to a public address."
    return True, candidate