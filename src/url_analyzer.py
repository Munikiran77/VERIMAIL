"""
Static URL analyzer for BankShield AI.

Owner: Member 2 (Backend and Security Engineer)
Safety Guarantee: Never fetches, opens, resolves, or visits any extracted URL.
All checks are performed strictly using static string and syntax analysis.
"""

from __future__ import annotations

import ipaddress
import re
from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup

_URL_REGEX = re.compile(
    r"(?:https?://|www\.)[^\s<>'\"\)\]]+",
    re.IGNORECASE,
)

SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "rb.gy", "is.gd", "ow.ly",
    "cutt.ly", "shorturl.at", "buff.ly", "tiny.cc", "rebrand.ly", "lnkd.in",
    "s.id", "v.gd", "bl.ink",
}

SUSPICIOUS_TLDS = {
    ".xyz", ".top", ".click", ".zip", ".tk", ".ml", ".ga", ".cf", ".gq",
    ".work", ".support", ".info", ".online", ".site", ".rest", ".icu",
    ".buzz", ".loan", ".live", ".cam", ".mov", ".cfd", ".sbs", ".shop",
}

PHISHING_PATH_KEYWORDS = {
    "verify", "login", "signin", "sign-in", "otp", "pin", "password",
    "kyc", "unlock", "suspend", "suspended", "update", "confirm", "refund",
    "claim", "reactivate", "validate", "security-check", "dispute", "cancel",
    "stop", "block", "reset", "pan-verify", "auth",
}

KNOWN_BANK_BRANDS = {
    "chase": {"chase.com"},
    "bankofamerica": {"bankofamerica.com", "bofa.com"},
    "boa": {"bankofamerica.com", "bofa.com"},
    "citibank": {"citi.com", "citibank.com", "online.citi.com"},
    "citi": {"citi.com", "citibank.com"},
    "wellsfargo": {"wellsfargo.com"},
    "hsbc": {"hsbc.com", "hsbc.co.uk", "hsbc.co.in"},
    "hdfc": {"hdfcbank.com", "hdfcbank.net"},
    "icici": {"icicibank.com"},
    "sbi": {"onlinesbi.sbi", "sbi.co.in", "bank.sbi"},
    "axisbank": {"axisbank.com"},
    "axis": {"axisbank.com"},
    "kotak": {"kotak.com", "kotakbank.com"},
    "barclays": {"barclays.co.uk", "barclays.com"},
    "capitalone": {"capitalone.com"},
    "paypal": {"paypal.com"},
}

HOMOGLYPH_MAP = str.maketrans({
    "0": "o",
    "1": "l",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "@": "a",
})


def _strip_trailing_punctuation(url: str) -> str:
    return url.rstrip(".,;:!?)>]}'\"")


def _normalize_domain(host: str) -> str:
    host = (host or "").strip().lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    return host


def _is_official_domain(domain: str, official_set: set[str]) -> bool:
    for official in official_set:
        if domain == official or domain.endswith(f".{official}"):
            return True
    return False


def _is_ip_address(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def _get_tld(domain: str) -> str:
    if "." not in domain:
        return ""
    return "." + domain.rsplit(".", 1)[-1].lower()


def extract_urls_and_anchors(text: str, html: str = "") -> tuple[list[str], list[dict[str, str]]]:
    """Extract unique URLs from text/HTML plus anchor-text mismatches."""
    found: list[str] = []
    seen: set[str] = set()
    mismatches: list[dict[str, str]] = []

    def add_url(raw_url: str) -> None:
        cleaned = _strip_trailing_punctuation(raw_url.strip())
        if not cleaned:
            return
        if cleaned.lower().startswith(("javascript:", "mailto:", "data:", "tel:")):
            return
        if cleaned not in seen:
            seen.add(cleaned)
            found.append(cleaned)

    for match in _URL_REGEX.findall(text or ""):
        add_url(match)

    if html and "<" in html:
        soup = BeautifulSoup(html, "html.parser")
        for anchor in soup.find_all("a", href=True):
            href = str(anchor.get("href", "")).strip()
            add_url(href)
            visible_text = anchor.get_text(" ", strip=True)
            if visible_text and _URL_REGEX.search(visible_text):
                shown_url = _strip_trailing_punctuation(_URL_REGEX.search(visible_text).group(0))
                href_norm = href if href.startswith(("http://", "https://")) else f"http://{href}"
                shown_norm = shown_url if shown_url.startswith(("http://", "https://")) else f"http://{shown_url}"
                href_domain = _normalize_domain(urlparse(href_norm).hostname or "")
                shown_domain = _normalize_domain(urlparse(shown_norm).hostname or "")
                if href_domain and shown_domain and href_domain != shown_domain:
                    mismatches.append({
                        "display_text": visible_text[:120],
                        "shown_domain": shown_domain,
                        "actual_domain": href_domain,
                        "href": href[:200],
                    })

    return found, mismatches


def analyze_url(url: str) -> dict[str, Any]:
    """Perform static security analysis on a single URL (no network access)."""
    normalized = url if url.lower().startswith(("http://", "https://")) else f"http://{url}"
    parsed = urlparse(normalized)
    host = (parsed.hostname or "").lower()
    domain = _normalize_domain(host)
    scheme = parsed.scheme.lower()
    path_query = f"{parsed.path} {parsed.query}".lower()
    tld = _get_tld(domain)

    flags: list[dict[str, str]] = []
    score = 0

    def add_flag(code: str, severity: str, points: int, detail: str) -> None:
        nonlocal score
        score += points
        flags.append({"code": code, "severity": severity, "detail": detail})

    if not host:
        add_flag("INVALID_URL", "medium", 20, "Malformed or unparseable URL host.")
        return {
            "url": url,
            "domain": "",
            "scheme": scheme,
            "risk_score": min(100, score),
            "severity": "medium",
            "flags": flags,
        }

    if _is_ip_address(host):
        add_flag("RAW_IP_HOST", "high", 45, f"URL uses raw IP address ({host}) instead of a registered bank domain.")

    if domain in SHORTENER_DOMAINS or any(domain.endswith(f".{s}") for s in SHORTENER_DOMAINS):
        add_flag("URL_SHORTENER", "high", 35, f"Shortened URL ({domain}) hides the true destination.")

    if scheme == "http":
        add_flag("INSECURE_HTTP", "medium", 15, "URL uses unencrypted HTTP instead of HTTPS.")

    if tld in SUSPICIOUS_TLDS and not _is_ip_address(host):
        add_flag("SUSPICIOUS_TLD", "high", 28, f"Domain uses a high-risk/commonly abused TLD ({tld}).")

    if "@" in url.split("?")[0]:
        add_flag("AT_SYMBOL_TRICK", "high", 40, "URL contains '@' symbol, which can disguise the actual destination host.")

    if "xn--" in domain:
        add_flag("PUNYCODE_HOST", "high", 35, "Domain uses punycode ('xn--'), possible homograph spoofing.")

    if parsed.port and parsed.port not in (80, 443):
        add_flag("NON_STANDARD_PORT", "medium", 20, f"URL specifies a non-standard port ({parsed.port}).")

    subdomain_depth = domain.count(".")
    if not _is_ip_address(host) and subdomain_depth >= 3:
        add_flag("EXCESSIVE_SUBDOMAINS", "medium", 20, f"Domain has excessive subdomains ({domain}).")

    if len(url) > 85:
        add_flag("LONG_URL", "low", 10, f"URL is unusually long ({len(url)} characters).")

    if domain.count("-") >= 2:
        add_flag("HYPHEN_HEAVY_DOMAIN", "medium", 18, f"Domain contains multiple hyphens ({domain}), common in spoofed sites.")

    # Check brand impersonation / lookalike tokens in domain.
    de_leeted = domain.translate(HOMOGLYPH_MAP)
    for brand, official_set in KNOWN_BANK_BRANDS.items():
        if _is_official_domain(domain, official_set):
            continue
        if len(brand) >= 4 and (brand in domain or brand in de_leeted):
            add_flag(
                "BRAND_LOOKALIKE_URL",
                "high",
                40,
                f"Domain '{domain}' references '{brand}' but is not an official {brand} domain.",
            )
            break

    matched_keywords = sorted({kw for kw in PHISHING_PATH_KEYWORDS if kw in path_query})
    if matched_keywords:
        is_official_any = any(
            _is_official_domain(domain, official_set)
            for official_set in KNOWN_BANK_BRANDS.values()
        )
        if not is_official_any:
            add_flag(
                "SUSPICIOUS_PATH_KEYWORDS",
                "medium",
                min(30, 10 * len(matched_keywords)),
                f"URL path/query contains sensitive keywords: {', '.join(matched_keywords[:5])}.",
            )

    bounded = min(100, score)
    if bounded >= 60:
        severity = "high"
    elif bounded >= 25:
        severity = "medium"
    elif bounded > 0:
        severity = "low"
    else:
        severity = "clean"

    return {
        "url": url,
        "domain": domain,
        "scheme": scheme,
        "risk_score": bounded,
        "severity": severity,
        "flags": flags,
    }


def analyze_urls(text: str, html: str = "") -> dict[str, Any]:
    """Extract and statically evaluate all URLs inside an email."""
    urls, anchor_mismatches = extract_urls_and_anchors(text, html)
    analyzed = [analyze_url(u) for u in urls]

    max_score = max((u["risk_score"] for u in analyzed), default=0)
    if anchor_mismatches:
        max_score = min(100, max(max_score, 75))

    suspicious_count = sum(1 for u in analyzed if u["severity"] in {"medium", "high"})
    high_risk_count = sum(1 for u in analyzed if u["severity"] == "high")

    evidence: list[dict[str, str]] = []
    for item in analyzed:
        for flag in item["flags"]:
            evidence.append({
                "source": "URL Analysis",
                "severity": flag["severity"],
                "title": flag["code"].replace("_", " ").title(),
                "detail": flag["detail"],
                "evidence": item["url"],
            })

    for mismatch in anchor_mismatches:
        evidence.append({
            "source": "URL Analysis",
            "severity": "high",
            "title": "Deceptive Link Text Mismatch",
            "detail": (
                f"Link displays '{mismatch['shown_domain']}' but actually points "
                f"to '{mismatch['actual_domain']}'."
            ),
            "evidence": mismatch["href"],
        })

    return {
        "urls": analyzed,
        "url_count": len(analyzed),
        "suspicious_count": suspicious_count,
        "high_risk_count": high_risk_count,
        "anchor_mismatches": anchor_mismatches,
        "score": int(max_score),
        "evidence": evidence,
    }
