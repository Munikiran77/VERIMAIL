"""
Email parsing and security indicator analysis for BankShield AI.

Owner: Member 2 (Backend and Security Engineer)
Safety Guarantee: Parses .eml files strictly as untrusted data. Never executes
attachments, renders raw HTML unsafely, or opens external links.
"""

from __future__ import annotations

import email
import re
from difflib import SequenceMatcher
from email import policy
from email.utils import parseaddr
from typing import Any

from bs4 import BeautifulSoup

from src.url_analyzer import (
    HOMOGLYPH_MAP,
    KNOWN_BANK_BRANDS,
    SUSPICIOUS_TLDS,
    analyze_urls,
)

FREE_EMAIL_PROVIDERS = {
    "gmail.com", "yahoo.com", "yahoo.co.in", "hotmail.com", "outlook.com",
    "live.com", "aol.com", "proton.me", "protonmail.com", "mail.com",
    "yandex.com", "icloud.com", "gmx.com", "rediffmail.com",
}

_EMAIL_FORMAT_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")

BANK_BRAND_KEYWORDS = {
    "chase": "chase",
    "bank of america": "bankofamerica",
    "bofa": "bankofamerica",
    "citibank": "citibank",
    "citi": "citi",
    "wells fargo": "wellsfargo",
    "hsbc": "hsbc",
    "hdfc": "hdfc",
    "icici": "icici",
    "sbi": "sbi",
    "state bank": "sbi",
    "axis bank": "axisbank",
    "kotak": "kotak",
    "barclays": "barclays",
    "capital one": "capitalone",
    "paypal": "paypal",
    "bank": "",
}

_NEGATION_OTP_RE = re.compile(
    r"(?:never|do not|don't|will not|won't|not|no one).{0,45}"
    r"(?:share|disclose|give|send|forward|reply with|provide|enter).{0,35}"
    r"(?:otp|one[- ]time password|one[- ]time passcode|pin|cvv|password|passcode)",
    re.IGNORECASE,
)

_URGENCY_PATTERNS = [
    re.compile(r"\b(urgent|immediately|right now|act now|asap)\b", re.IGNORECASE),
    re.compile(r"\b(final notice|final warning|last chance|immediate action required)\b", re.IGNORECASE),
    re.compile(r"\b(within \d+\s*(?:minutes?|hours?)|expires? (?:today|tonight|soon)|before midnight)\b", re.IGNORECASE),
    re.compile(r"\b(account (?:will be |has been )?(?:suspended|blocked|frozen|locked|closed|deactivated|forfeited))\b", re.IGNORECASE),
    re.compile(r"\b(permanently (?:blocked|suspended|closed|locked))\b", re.IGNORECASE),
]

_OTP_REQUEST_PATTERNS = [
    re.compile(r"\b(?:share|send|forward|reply with|enter|submit|provide|confirm|verify|type)\b.{0,45}\b(?:otp|one[- ]time (?:password|passcode|code)|6[- ]digit (?:otp|code)|verification code)\b", re.IGNORECASE),
    re.compile(r"\b(?:otp|one[- ]time (?:password|passcode|code))\b.{0,35}\b(?:to cancel|to block|to stop|to reject|to release|to verify|to claim|immediately)\b", re.IGNORECASE),
]

_PASSWORD_REQUEST_PATTERNS = [
    re.compile(r"\b(?:enter|submit|confirm|verify|provide|send|reply with|re-enter|update)\b.{0,40}\b(?:password|passcode|netbanking password|login credentials|old password)\b", re.IGNORECASE),
    re.compile(r"\b(?:password|login credentials)\b.{0,30}\b(?:to unlock|to restore|to verify|expired|expires)\b", re.IGNORECASE),
]

_PIN_CVV_REQUEST_PATTERNS = [
    re.compile(r"\b(?:enter|submit|confirm|verify|provide|send|reply with|share|re-enter)\b.{0,45}\b(?:atm pin|upi pin|card pin|debit card pin|transaction pin|4[- ]digit pin|cvv|security code|pin)\b", re.IGNORECASE),
    re.compile(r"\b(?:atm pin|upi pin|cvv)\b.{0,30}\b(?:required|to cancel|to unlock|to reactivate|to verify|to claim)\b", re.IGNORECASE),
]

_ACCOUNT_VERIFICATION_PATTERNS = [
    re.compile(r"\b(?:verify|re-verify|revalidate|re-validate|confirm|update)\b.{0,35}\b(?:account|identity|kyc|pan|profile|card details|routing number|social security)\b", re.IGNORECASE),
    re.compile(r"\b(?:click (?:here|the link|below)|login (?:now|here|immediately))\b.{0,45}\b(?:verify|confirm|unlock|reactivate|restore|cancel|claim)\b", re.IGNORECASE),
    re.compile(r"\b(?:kyc (?:expired|suspended|pending|non-compliant)|mandatory kyc)\b", re.IGNORECASE),
]

_IMPERSONATION_PATTERNS = [
    re.compile(r"\bdear (?:valued )?(?:customer|user|account holder|member|sir/madam)\b", re.IGNORECASE),
    re.compile(r"\b(?:unauthorized (?:transaction|debit|charge|transfer|payment)|suspicious (?:activity|login|spending|attempt))\b", re.IGNORECASE),
    re.compile(r"\b(?:rbi|compliance fee|money laundering|penalty charges|legal action|fraud desk|fraud team)\b", re.IGNORECASE),
    re.compile(r"\b(?:pending refund|won .* cashback|pre-approved|settlement|direct benefit subsidy|claim .* reward)\b", re.IGNORECASE),
]


def _extract_matches(text: str, patterns: list[re.Pattern[str]], skip_negated: bool = False) -> list[str]:
    """Return unique concise matched snippets for a list of regex patterns."""
    matches: list[str] = []
    seen: set[str] = set()
    for pat in patterns:
        for m in pat.finditer(text or ""):
            snippet = m.group(0).strip()
            start = max(0, m.start() - 30)
            end = min(len(text), m.end() + 15)
            context = text[start:end]
            if skip_negated and _NEGATION_OTP_RE.search(context):
                continue
            key = snippet.lower()
            if snippet and key not in seen:
                seen.add(key)
                matches.append(snippet[:100])
    return matches[:6]


def parse_eml_bytes(raw_bytes: bytes) -> dict[str, Any]:
    """Safely parse uploaded .eml bytes and reject invalid/non-email inputs."""
    if not raw_bytes or len(raw_bytes.strip()) == 0:
        raise ValueError("The uploaded file is empty.")

    # Reject obvious binary files (e.g., PNG, PDF, ZIP, EXE).
    binary_signatures = (b"\x89PNG", b"%PDF", b"PK\x03\x04", b"MZ", b"\xff\xd8\xff", b"GIF8")
    if raw_bytes.startswith(binary_signatures) or b"\x00" in raw_bytes[:512]:
        raise ValueError("Invalid email file: uploaded file appears to be binary rather than an RFC822 .eml message.")

    try:
        msg = email.message_from_bytes(raw_bytes, policy=policy.default)
    except Exception as exc:
        raise ValueError(f"Could not parse .eml file: {exc}") from exc

    # Verify the file contains at least basic email structure.
    header_keys = {k.lower() for k in msg.keys()}
    meaningful_headers = {"from", "subject", "to", "date", "reply-to", "return-path", "received"}
    if not (header_keys & meaningful_headers):
        raise ValueError(
            "Invalid email file: missing standard email headers (From, Subject, To, Date). "
            "Please upload a valid .eml file."
        )

    subject = str(msg.get("Subject", "") or "").strip()
    sender = str(msg.get("From", "") or "").strip()
    reply_to = str(msg.get("Reply-To", "") or "").strip()
    return_path = str(msg.get("Return-Path", "") or "").strip()
    date_hdr = str(msg.get("Date", "") or "").strip()
    auth_results = str(msg.get("Authentication-Results", "") or "").strip()

    body_text_parts: list[str] = []
    body_html_parts: list[str] = []
    attachments: list[str] = []

    if msg.is_multipart():
        for part in msg.walk():
            disposition = str(part.get_content_disposition() or "").lower()
            filename = part.get_filename()
            if disposition == "attachment" or filename:
                safe_name = str(filename or "unnamed_attachment")
                attachments.append(f"{safe_name} ({part.get_content_type()})")
                continue
            ctype = part.get_content_type()
            try:
                content = part.get_content()
            except Exception:
                payload = part.get_payload(decode=True)
                content = payload.decode("utf-8", errors="replace") if isinstance(payload, bytes) else str(payload or "")
            if not isinstance(content, str):
                continue
            if ctype == "text/plain":
                body_text_parts.append(content)
            elif ctype == "text/html":
                body_html_parts.append(content)
    else:
        ctype = msg.get_content_type()
        try:
            content = msg.get_content()
        except Exception:
            payload = msg.get_payload(decode=True)
            content = payload.decode("utf-8", errors="replace") if isinstance(payload, bytes) else str(payload or "")
        if isinstance(content, str):
            if ctype == "text/html":
                body_html_parts.append(content)
            else:
                body_text_parts.append(content)

    body_html = "\n".join(body_html_parts).strip()
    body_text = "\n".join(body_text_parts).strip()

    if not body_text and body_html:
        soup = BeautifulSoup(body_html, "html.parser")
        for tag in soup(["script", "style", "noscript", "head"]):
            tag.decompose()
        body_text = soup.get_text(separator="\n", strip=True)

    return {
        "subject": subject,
        "sender": sender,
        "reply_to": reply_to,
        "return_path": return_path,
        "date": date_hdr,
        "auth_results": auth_results,
        "body_text": body_text,
        "body_html": body_html,
        "attachments": attachments,
    }


def parse_sender(sender: str) -> dict[str, str]:
    """Parse display name, email address, and domain from a From header."""
    raw = (sender or "").strip()
    if not raw:
        return {"raw": "", "display_name": "", "address": "", "domain": "", "valid_format": "false"}

    display_name, address = parseaddr(raw)
    address = address.strip().lower()
    if not address and "@" in raw and " " not in raw:
        address = raw.lower()

    valid = bool(_EMAIL_FORMAT_RE.match(address)) and raw.count("@") == 1
    domain = address.split("@", 1)[1].lower().strip(".") if "@" in address else ""
    if domain.startswith("www."):
        domain = domain[4:]

    return {
        "raw": raw,
        "display_name": display_name.strip(),
        "address": address,
        "domain": domain,
        "valid_format": "true" if valid else "false",
    }


def _domain_matches_official(domain: str, official_set: set[str]) -> bool:
    for official in official_set:
        if domain == official or domain.endswith(f".{official}"):
            return True
    return False


def _get_tld(domain: str) -> str:
    return "." + domain.rsplit(".", 1)[-1].lower() if "." in domain else ""


def _find_lookalike_brand(domain: str) -> tuple[str | None, str | None]:
    """Check if domain impersonates a known bank brand via keyword, homoglyph, or edit similarity."""
    if not domain:
        return None, None

    base = domain.split(".")[0]
    normalized_domain = domain.translate(HOMOGLYPH_MAP)

    for brand, official_set in KNOWN_BANK_BRANDS.items():
        if _domain_matches_official(domain, official_set):
            return None, None

    for brand, official_set in KNOWN_BANK_BRANDS.items():
        if len(brand) >= 4 and (brand in domain or brand in normalized_domain):
            official_example = sorted(official_set)[0]
            return brand, f"Domain contains '{brand}' (or lookalike characters) but does not match official domain ({official_example})."

        for official in official_set:
            official_base = official.split(".")[0]
            if len(official_base) >= 5:
                ratio = SequenceMatcher(None, base.translate(HOMOGLYPH_MAP), official_base).ratio()
                if 0.78 <= ratio < 1.0:
                    return brand, f"Domain '{domain}' closely resembles official domain '{official}' (typosquatting risk)."

    return None, None


def analyze_sender(
    sender: str,
    reply_to: str = "",
    return_path: str = "",
    body_text: str = "",
    subject: str = "",
    auth_results: str = "",
) -> dict[str, Any]:
    """Analyze sender email address, domain legitimacy signals, and header mismatches."""
    parsed = parse_sender(sender)
    domain = parsed["domain"]
    display_name = parsed["display_name"].lower()
    combined_lower = f"{subject} {body_text}".lower()

    findings: list[dict[str, str]] = []
    score = 0

    def add_finding(severity: str, points: int, title: str, detail: str, evidence: str = "") -> None:
        nonlocal score
        score += points
        findings.append({
            "source": "Sender & Domain Analysis",
            "severity": severity,
            "title": title,
            "detail": detail,
            "evidence": evidence or parsed["raw"] or "Missing",
        })

    if not parsed["raw"]:
        add_finding(
            "medium",
            28,
            "Missing Sender Information",
            "No sender email address was provided. Without sender metadata, authenticity cannot be verified.",
            "Empty sender field",
        )
        return {
            "parsed": parsed,
            "is_free_provider": False,
            "has_sender": False,
            "auth_header_note": "No sender header available.",
            "score": min(100, score),
            "findings": findings,
        }

    if parsed["valid_format"] != "true":
        add_finding(
            "high",
            35,
            "Malformed Sender Address",
            "The sender address does not follow a valid email format (e.g., extra '@' or invalid syntax), which can indicate spoofing.",
            parsed["raw"],
        )

    is_free_provider = domain in FREE_EMAIL_PROVIDERS
    mentions_bank_context = any(kw in display_name or kw in combined_lower for kw in BANK_BRAND_KEYWORDS)

    if is_free_provider and mentions_bank_context:
        add_finding(
            "high",
            45,
            "Free Email Provider Used for Banking Message",
            f"Sender uses free webmail domain '{domain}' while appearing to send a bank-related notice.",
            parsed["address"],
        )
    elif is_free_provider:
        add_finding(
            "low",
            10,
            "Personal/Free Email Provider",
            f"Sender uses a consumer webmail provider ({domain}), not typically used by banks.",
            parsed["address"],
        )

    tld = _get_tld(domain)
    if tld in SUSPICIOUS_TLDS:
        add_finding(
            "high",
            32,
            "Suspicious Sender Domain TLD",
            f"Sender domain uses '{tld}', a TLD frequently abused in phishing campaigns.",
            domain,
        )

    if "xn--" in domain:
        add_finding(
            "high",
            35,
            "Punycode / Homograph Sender Domain",
            "Sender domain uses punycode ('xn--'), which may visually imitate a trusted bank domain.",
            domain,
        )

    if domain.count("-") >= 2:
        add_finding(
            "medium",
            18,
            "Multi-Hyphen Sender Domain",
            f"Sender domain '{domain}' uses multiple hyphens, a common spoofing pattern.",
            domain,
        )

    lookalike_brand, lookalike_msg = _find_lookalike_brand(domain)
    if lookalike_brand and lookalike_msg:
        add_finding(
            "high",
            45,
            f"Possible Bank Impersonation Domain ({lookalike_brand.title()})",
            lookalike_msg,
            domain,
        )

    # Display name or content brand claim vs actual sender domain.
    for brand_label, brand_key in BANK_BRAND_KEYWORDS.items():
        if not brand_key:
            continue
        if brand_label in display_name and brand_key in KNOWN_BANK_BRANDS:
            official_set = KNOWN_BANK_BRANDS[brand_key]
            if not _domain_matches_official(domain, official_set):
                add_finding(
                    "high",
                    40,
                    "Display Name / Domain Mismatch",
                    f"Display name mentions '{brand_label.title()}' but email originates from '{domain}'.",
                    parsed["raw"],
                )
                break

    if reply_to:
        rt_parsed = parse_sender(reply_to)
        if rt_parsed["domain"] and domain and rt_parsed["domain"] != domain:
            add_finding(
                "high",
                30,
                "Reply-To Domain Mismatch",
                f"Replies are redirected to '{rt_parsed['domain']}' instead of sender domain '{domain}'.",
                reply_to,
            )

    if return_path:
        rp_parsed = parse_sender(return_path)
        if rp_parsed["domain"] and domain and rp_parsed["domain"] != domain:
            if not (rp_parsed["domain"].endswith(f".{domain}") or domain.endswith(f".{rp_parsed['domain']}")):
                add_finding(
                    "medium",
                    18,
                    "Return-Path Domain Mismatch",
                    f"Bounce address domain '{rp_parsed['domain']}' differs from sender domain '{domain}'.",
                    return_path,
                )

    auth_note = "No SPF/DKIM/DMARC header found (common for pasted emails). Sender identity cannot be cryptographically verified from text alone."
    if auth_results:
        lower_auth = auth_results.lower()
        auth_note = f"Header Authentication-Results present (informational only; verify source server): {auth_results[:180]}"
        if any(tok in lower_auth for tok in ("spf=fail", "dkim=fail", "dmarc=fail", "spf=softfail")):
            add_finding(
                "high",
                35,
                "Authentication Header Failure (SPF/DKIM/DMARC)",
                "The email's Authentication-Results header reports a failed sender check.",
                auth_results[:160],
            )

    return {
        "parsed": parsed,
        "is_free_provider": is_free_provider,
        "has_sender": True,
        "auth_header_note": auth_note,
        "score": min(100, score),
        "findings": findings,
    }


def analyze_content_indicators(subject: str, body_text: str, body_html: str = "") -> dict[str, Any]:
    """Scan email content for phishing indicators using transparent evidence rules."""
    extra_html_text = ""
    if body_html and "<" in body_html:
        soup = BeautifulSoup(body_html, "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        extra_html_text = soup.get_text(separator=" ", strip=True)

    full_text = f"{subject or ''}\n{body_text or ''}".strip()
    if extra_html_text and extra_html_text not in full_text:
        full_text = f"{full_text}\n{extra_html_text}"

    urgency_hits = _extract_matches(full_text, _URGENCY_PATTERNS)
    otp_hits = _extract_matches(full_text, _OTP_REQUEST_PATTERNS, skip_negated=True)
    password_hits = _extract_matches(full_text, _PASSWORD_REQUEST_PATTERNS, skip_negated=True)
    pin_cvv_hits = _extract_matches(full_text, _PIN_CVV_REQUEST_PATTERNS, skip_negated=True)
    verification_hits = _extract_matches(full_text, _ACCOUNT_VERIFICATION_PATTERNS, skip_negated=True)
    impersonation_hits = _extract_matches(full_text, _IMPERSONATION_PATTERNS)
    has_security_disclaimer = bool(_NEGATION_OTP_RE.search(full_text))

    checks = [
        ("urgent_language", "Urgent Language", urgency_hits, "medium", 18,
         "Creates time pressure or threatens account suspension to rush decisions."),
        ("otp_request", "OTP Request", otp_hits, "high", 42,
         "Requests sharing, replying with, or entering a one-time password (OTP). Legitimate banks never ask for your OTP."),
        ("password_request", "Password Request", password_hits, "high", 38,
         "Prompts the recipient to enter, confirm, or reply with an online banking password."),
        ("pin_cvv_request", "ATM PIN / CVV Request", pin_cvv_hits, "high", 45,
         "Requests an ATM PIN, UPI PIN, or card CVV — a critical indicator of bank fraud."),
        ("account_verification", "Suspicious Account Verification", verification_hits, "high", 26,
         "Directs the recipient to verify KYC/account details or click a link to restore access."),
        ("bank_impersonation", "Bank Impersonation Indicators", impersonation_hits, "medium", 16,
         "Uses generic greetings, fear-inducing debit alerts, regulatory threats, or refund lures typical of spoofing."),
    ]

    indicators: dict[str, dict[str, Any]] = {}
    findings: list[dict[str, str]] = []
    score = 0

    for key, label, hits, severity, pts, description in checks:
        detected = len(hits) > 0
        indicators[key] = {
            "label": label,
            "detected": detected,
            "severity": severity if detected else "clean",
            "matches": hits,
            "description": description,
        }
        if detected:
            score += pts
            findings.append({
                "source": "Content Security Analysis",
                "severity": severity,
                "title": label,
                "detail": description,
                "evidence": " | ".join(hits[:3]),
            })

    # Compounding risk bonus when urgent threats pair with credential/OTP asks.
    credential_hits = sum(1 for k in ("otp_request", "password_request", "pin_cvv_request") if indicators[k]["detected"])
    if credential_hits >= 2:
        score += 18
    if urgency_hits and (credential_hits > 0 or verification_hits):
        score += 10

    return {
        "indicators": indicators,
        "has_security_disclaimer": has_security_disclaimer,
        "credential_request_count": credential_hits,
        "score": min(100, score),
        "findings": findings,
    }


def analyze_email(
    subject: str,
    sender: str,
    body: str,
    body_html: str = "",
    reply_to: str = "",
    return_path: str = "",
    auth_results: str = "",
    attachments: list[str] | None = None,
) -> dict[str, Any]:
    """Run full static email security analysis (sender, URLs, and content indicators)."""
    sender_report = analyze_sender(
        sender=sender,
        reply_to=reply_to,
        return_path=return_path,
        body_text=body,
        subject=subject,
        auth_results=auth_results,
    )
    url_report = analyze_urls(f"{subject}\n{body}", html=body_html)
    content_report = analyze_content_indicators(subject=subject, body_text=body, body_html=body_html)

    attachment_findings: list[dict[str, str]] = []
    risky_exts = (".exe", ".scr", ".js", ".vbs", ".bat", ".cmd", ".zip", ".rar", ".iso", ".html", ".htm")
    attachment_list = attachments or []
    for att in attachment_list:
        lower_att = att.lower()
        if any(ext in lower_att for ext in risky_exts):
            attachment_findings.append({
                "source": "Attachment Analysis",
                "severity": "high",
                "title": "Potentially Risky Attachment",
                "detail": "Attachment uses an executable, archive, script, or HTML format often used in phishing.",
                "evidence": att,
            })

    all_findings = (
        sender_report["findings"]
        + url_report["evidence"]
        + content_report["findings"]
        + attachment_findings
    )

    # Sort findings by severity (high -> medium -> low).
    severity_rank = {"high": 0, "medium": 1, "low": 2, "clean": 3}
    all_findings.sort(key=lambda f: severity_rank.get(f["severity"], 4))

    return {
        "sender": sender_report,
        "urls": url_report,
        "content": content_report,
        "attachments": attachment_list,
        "attachment_findings": attachment_findings,
        "all_findings": all_findings,
        "counts": {
            "high": sum(1 for f in all_findings if f["severity"] == "high"),
            "medium": sum(1 for f in all_findings if f["severity"] == "medium"),
            "low": sum(1 for f in all_findings if f["severity"] == "low"),
            "total": len(all_findings),
        },
    }
