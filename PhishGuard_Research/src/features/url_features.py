import ipaddress
from urllib.parse import urlparse, urlunparse

SUSPICIOUS_WORDS = [
    "login","verify","account","update","secure","banking","signin",
    "password","confirm","wallet","recover","authenticate","payment",
    "free","gift","signin","auth","webscr","ebayisapi","paypal",
]
SHORTENERS = {
    "bit.ly","tinyurl.com","t.co","is.gd","ow.ly","buff.ly","rebrand.ly",
    "cutt.ly","shorturl.at","goo.gl","bit.do","t.ly",
}
PROTECTED_BRANDS = {
    "google.com": "Google",
    "amazon.com": "Amazon",
    "paypal.com": "PayPal",
    "microsoft.com": "Microsoft",
    "apple.com": "Apple",
    "facebook.com": "Facebook",
    "instagram.com": "Instagram",
    "netflix.com": "Netflix",
    "ebay.com": "eBay",
    "yahoo.com": "Yahoo",
    "linkedin.com": "LinkedIn",
    "dropbox.com": "Dropbox",
    "whatsapp.com": "WhatsApp",
    "spotify.com": "Spotify",
}

def _one_edit_apart(first: str, second: str) -> bool:
    if first == second or abs(len(first) - len(second)) > 1:
        return False
    i = j = edits = 0
    while i < len(first) and j < len(second):
        if first[i] == second[j]:
            i += 1
            j += 1
            continue
        edits += 1
        if edits > 1:
            return False
        if len(first) > len(second):
            i += 1
        elif len(second) > len(first):
            j += 1
        else:
            i += 1
            j += 1
    edits += (len(first) - i) + (len(second) - j)
    return edits == 1

def find_brand_impersonation(host: str) -> str:
    parts = host.lower().rstrip(".").split(".")
    if len(parts) < 2:
        return ""
    candidate_domain = ".".join(parts[-2:])
    candidate_label, candidate_suffix = parts[-2:]
    for domain, brand in PROTECTED_BRANDS.items():
        brand_label, brand_suffix = domain.split(".", 1)
        if (candidate_domain != domain and candidate_suffix == brand_suffix
                and _one_edit_apart(candidate_label, brand_label)):
            return brand
    return ""

def extract_url_features(url: str) -> dict:
    raw = str(url).strip()
    candidate = raw if "://" in raw else "//" + raw
    try:
        parsed = urlparse(candidate)
    except ValueError:
        parsed = urlparse("")
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    if path == "/":
        path = ""
        if "://" in raw:
            raw = urlunparse(parsed._replace(path=""))
        else:
            path_end = min(
                (i for i in (raw.find("?"), raw.find("#")) if i >= 0),
                default=len(raw),
            )
            if raw[:path_end].endswith("/"):
                raw = raw[:path_end - 1] + raw[path_end:]
    query = parsed.query or ""
    lower = raw.lower()
    digits = sum(ch.isdigit() for ch in raw)
    host_parts = host.split(".") if host else []
    brand_impersonation = find_brand_impersonation(host)

    try:
        ipaddress.ip_address(host); is_ip = 1
    except ValueError:
        is_ip = 0

    try:
        has_port = int(parsed.port is not None)
    except ValueError:
        has_port = 0

    f = {
        "url_length": len(raw),
        "hostname_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "dot_count": raw.count("."),
        "hyphen_count": raw.count("-"),
        "underscore_count": raw.count("_"),
        "at_count": raw.count("@"),
        "question_count": raw.count("?"),
        "equal_count": raw.count("="),
        "ampersand_count": raw.count("&"),
        "percent_count": raw.count("%"),
        "slash_count": raw.count("/"),
        "colon_count": raw.count(":"),
        "semicolon_count": raw.count(";"),
        "digit_count": digits,
        "digit_ratio": digits / max(len(raw), 1),
        "subdomain_count": max(len(host_parts) - 2, 0),
        "is_https": int(parsed.scheme.lower() == "https"),
        "is_ip_address": is_ip,
        "has_port": has_port,
        "has_punycode": int("xn--" in host),
        "has_www": int(host.startswith("www.")),
        "is_shortener": int(host in SHORTENERS),
        "brand_lookalike": int(bool(brand_impersonation)),
        "host_entropy": _entropy(host),
    }
    for w in SUSPICIOUS_WORDS:
        f[f"word_{w}"] = int(w in lower)
    return f

def _entropy(s: str) -> float:
    if not s: return 0.0
    from collections import Counter
    import math
    p = Counter(s); n = len(s)
    return -sum((c/n) * math.log2(c/n) for c in p.values())