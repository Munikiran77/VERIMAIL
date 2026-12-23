"""
Text preprocessing utilities for BankShield AI.

Owner: Member 1 (Machine Learning Engineer)
Purpose: Clean and normalize raw email text and HTML before TF-IDF vectorization.
"""

from __future__ import annotations

import re
import warnings
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

# Suppress warnings when plain text happens to look like a filename or URL.
warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CURRENCY_AMOUNT_PATTERN = re.compile(r"(?:rs\.?|inr|usd|eur|gbp|\$|€|£|₹)\s*[\d,]+(?:\.\d{1,2})?", re.IGNORECASE)
_NUMBER_PATTERN = re.compile(r"\b\d+(?:,\d+)*(?:\.\d+)?\b")
_NON_ALPHA_PATTERN = re.compile(r"[^a-z0-9_\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def strip_html(raw_text: str) -> str:
    """Remove HTML tags and script/style elements safely using BeautifulSoup."""
    if not raw_text:
        return ""
    if "<" not in raw_text or ">" not in raw_text:
        return raw_text

    soup = BeautifulSoup(raw_text, "html.parser")
    for tag in soup(["script", "style", "noscript", "head"]):
        tag.decompose()
    return soup.get_text(separator=" ")


def clean_text(text: str) -> str:
    """Normalize email text for TF-IDF vectorization while keeping key security terms."""
    if not isinstance(text, str) or not text.strip():
        return ""

    cleaned = strip_html(text).lower()
    cleaned = _URL_PATTERN.sub(" url_link ", cleaned)
    cleaned = _EMAIL_PATTERN.sub(" email_addr ", cleaned)
    cleaned = _CURRENCY_AMOUNT_PATTERN.sub(" money_amount ", cleaned)
    cleaned = _NUMBER_PATTERN.sub(" num_token ", cleaned)
    cleaned = _NON_ALPHA_PATTERN.sub(" ", cleaned)
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def combine_email_fields(subject: str, body: str, sender: str = "") -> str:
    """Combine email subject and body for ML text classification.

    Note: Sender address analysis is intentionally handled separately by the
    security analyzer so ML predictions reflect email content rather than
    hardcoded sender strings.
    """
    _ = sender  # Reserved for future interface compatibility.
    parts = []
    if subject and subject.strip():
        parts.append(subject.strip())
    if body and body.strip():
        parts.append(body.strip())
    return " ".join(parts)
