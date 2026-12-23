"""
Explainable AI (XAI) module for BankShield AI.

Owner: Member 4 (XAI and Integration Engineer)
Integrates SHAP LinearExplainer for the TF-IDF + Logistic Regression model.
If SHAP is unavailable or fails at runtime, falls back cleanly to exact linear
feature contributions (coef × tfidf_value) and explicitly labels the method.
Rule-based security findings are always reported separately from SHAP output.
"""

from __future__ import annotations

import html
import re
from typing import Any

import numpy as np

from src.preprocessing import clean_text, combine_email_fields

try:
    import shap  # type: ignore
    _SHAP_AVAILABLE = True
except Exception:
    shap = None
    _SHAP_AVAILABLE = False


def _get_shap_explainer(model_bundle: dict[str, Any]) -> Any:
    """Lazily build and cache a SHAP LinearExplainer on the model bundle."""
    if not _SHAP_AVAILABLE:
        raise RuntimeError("SHAP library is not installed or failed to import.")

    cached = model_bundle.get("_shap_explainer")
    if cached is not None:
        return cached

    vectorizer = model_bundle["vectorizer"]
    classifier = model_bundle["classifier"]
    bg_texts = model_bundle.get("background_texts") or ["bank account statement alert"]
    X_bg = vectorizer.transform(bg_texts)

    # LinearExplainer supports sparse matrices directly for linear models.
    try:
        explainer = shap.LinearExplainer(classifier, X_bg)
    except Exception:
        explainer = shap.LinearExplainer(classifier, X_bg.toarray())

    model_bundle["_shap_explainer"] = explainer
    return explainer


def explain_ml_prediction(
    subject: str,
    body: str,
    model_bundle: dict[str, Any],
    top_k: int = 10,
) -> dict[str, Any]:
    """Explain the TF-IDF + Logistic Regression prediction using SHAP (or fallback).

    Positive contributions push the prediction toward Phishing (class 1).
    Negative contributions push the prediction toward Legitimate (class 0).
    """
    combined = combine_email_fields(subject, body)
    cleaned = clean_text(combined)
    vectorizer = model_bundle["vectorizer"]
    classifier = model_bundle["classifier"]
    feature_names = vectorizer.get_feature_names_out()

    if not cleaned:
        return {
            "method": "None (insufficient text)",
            "is_shap": False,
            "fallback_reason": "No analyzable text supplied.",
            "base_value": 0.0,
            "phishing_drivers": [],
            "legitimate_drivers": [],
            "top_contributions": [],
            "summary": "Not enough email text was provided for machine learning feature explanation.",
        }

    X_vec = vectorizer.transform([cleaned])
    nonzero_indices = X_vec.nonzero()[1]

    if len(nonzero_indices) == 0:
        return {
            "method": "SHAP (LinearExplainer)" if _SHAP_AVAILABLE else "Feature Contribution Fallback (coef × tfidf)",
            "is_shap": _SHAP_AVAILABLE,
            "fallback_reason": "",
            "base_value": float(classifier.intercept_[0]),
            "phishing_drivers": [],
            "legitimate_drivers": [],
            "top_contributions": [],
            "summary": "None of the words in this email matched the model's learned vocabulary.",
        }

    contributions: np.ndarray | None = None
    base_value = float(classifier.intercept_[0])
    is_shap = False
    method = "Feature Contribution Fallback (coef × tfidf)"
    fallback_reason = ""

    if _SHAP_AVAILABLE:
        try:
            explainer = _get_shap_explainer(model_bundle)
            try:
                shap_vals = explainer.shap_values(X_vec)
            except Exception:
                shap_vals = explainer.shap_values(X_vec.toarray())

            # Handle different SHAP return shapes across versions.
            if isinstance(shap_vals, list):
                arr = np.asarray(shap_vals[-1])
            elif hasattr(shap_vals, "values"):
                arr = np.asarray(shap_vals.values)
            else:
                arr = np.asarray(shap_vals)

            if arr.ndim == 3:
                # (samples, features, classes) -> phishing class index 1
                arr = arr[0, :, -1]
            elif arr.ndim == 2:
                arr = arr[0]
            else:
                arr = arr.reshape(-1)

            exp_val = getattr(explainer, "expected_value", base_value)
            if isinstance(exp_val, (list, np.ndarray)):
                base_value = float(np.asarray(exp_val).reshape(-1)[-1])
            else:
                base_value = float(exp_val)

            contributions = arr
            is_shap = True
            method = "SHAP (LinearExplainer)"
        except Exception as exc:
            fallback_reason = f"SHAP runtime fallback triggered: {exc}"
    else:
        fallback_reason = "SHAP package is not installed in this environment."

    if contributions is None:
        # Transparent linear fallback: exact log-odds contribution per present feature.
        tfidf_row = X_vec.toarray()[0]
        coefs = classifier.coef_[0]
        contributions = tfidf_row * coefs
        base_value = float(classifier.intercept_[0])

    items: list[dict[str, Any]] = []
    for idx in nonzero_indices:
        val = float(contributions[idx])
        if abs(val) < 1e-6:
            continue
        items.append({
            "feature": str(feature_names[idx]),
            "contribution": val,
            "direction": "Phishing" if val > 0 else "Legitimate",
            "tfidf": float(X_vec[0, idx]),
        })

    phishing_drivers = sorted(
        [it for it in items if it["contribution"] > 0],
        key=lambda d: d["contribution"],
        reverse=True,
    )[:top_k]

    legitimate_drivers = sorted(
        [it for it in items if it["contribution"] < 0],
        key=lambda d: d["contribution"],
    )[:top_k]

    top_contributions = sorted(
        items,
        key=lambda d: abs(d["contribution"]),
        reverse=True,
    )[:top_k]

    if phishing_drivers:
        phish_terms = ", ".join(f"'{d['feature']}'" for d in phishing_drivers[:4])
        p_part = f"Terms pushing toward Phishing include {phish_terms}."
    else:
        p_part = "No active terms pushed strongly toward Phishing."

    if legitimate_drivers:
        legit_terms = ", ".join(f"'{d['feature']}'" for d in legitimate_drivers[:4])
        l_part = f"Terms leaning toward Legitimate include {legit_terms}."
    else:
        l_part = "No active terms leaned strongly toward Legitimate."

    source_note = (
        "Computed with SHAP LinearExplainer on the TF-IDF + Logistic Regression model."
        if is_shap
        else "Computed using exact linear feature contributions (coef × tfidf) as a fallback."
    )

    return {
        "method": method,
        "is_shap": is_shap,
        "fallback_reason": fallback_reason,
        "base_value": base_value,
        "phishing_drivers": phishing_drivers,
        "legitimate_drivers": legitimate_drivers,
        "top_contributions": top_contributions,
        "summary": f"{source_note} {p_part} {l_part}",
    }


def build_security_explanations(security_analysis: dict[str, Any]) -> list[dict[str, str]]:
    """Format evidence-based security findings separately from SHAP explanations."""
    cards: list[dict[str, str]] = []
    for finding in security_analysis.get("all_findings", []):
        cards.append({
            "category": finding["source"],
            "severity": finding["severity"],
            "title": finding["title"],
            "explanation": finding["detail"],
            "evidence": finding.get("evidence", ""),
            "label_type": "Evidence-Based Security Rule (Non-SHAP)",
        })
    return cards


def collect_suspicious_phrases(
    security_analysis: dict[str, Any],
    ml_explanation: dict[str, Any],
) -> list[dict[str, str]]:
    """Collect phrases to highlight in the email preview with attribution source."""
    phrases: list[dict[str, str]] = []
    seen: set[str] = set()

    for key, info in security_analysis.get("content", {}).get("indicators", {}).items():
        if not info.get("detected"):
            continue
        for match in info.get("matches", []):
            low = match.lower()
            if len(match) >= 3 and low not in seen:
                seen.add(low)
                phrases.append({
                    "phrase": match,
                    "source": "Security Rule",
                    "reason": info["label"],
                    "severity": info["severity"],
                })

    for drv in ml_explanation.get("phishing_drivers", [])[:8]:
        term = drv["feature"]
        if term in {"url_link", "num_token", "money_amount", "email_addr"}:
            continue
        low = term.lower()
        if len(term) >= 3 and low not in seen:
            seen.add(low)
            phrases.append({
                "phrase": term,
                "source": "ML Feature",
                "reason": f"ML weight {drv['contribution']:+.3f} toward Phishing",
                "severity": "medium",
            })

    # Sort longest phrases first so nested highlights don't break cleanly.
    phrases.sort(key=lambda p: len(p["phrase"]), reverse=True)
    return phrases


def render_highlighted_html(text: str, phrases: list[dict[str, str]]) -> str:
    """Safely HTML-escape email text and highlight flagged phrases."""
    if not text:
        return "<em>No email body text provided.</em>"

    escaped = html.escape(text)
    if not phrases:
        return escaped.replace("\n", "<br>")

    # Apply non-overlapping highlights via regex alternation on escaped phrases.
    phrase_map: dict[str, dict[str, str]] = {}
    escaped_terms: list[str] = []
    for p in phrases[:25]:
        raw = p["phrase"].strip()
        if len(raw) < 3:
            continue
        esc = html.escape(raw)
        key = esc.lower()
        if key not in phrase_map:
            phrase_map[key] = p
            escaped_terms.append(re.escape(esc))

    if not escaped_terms:
        return escaped.replace("\n", "<br>")

    pattern = re.compile(r"(" + "|".join(escaped_terms) + r")", re.IGNORECASE)

    def _repl(match: re.Match[str]) -> str:
        matched_text = match.group(0)
        info = phrase_map.get(matched_text.lower(), {})
        sev = info.get("severity", "medium")
        src = info.get("source", "Flag")
        reason = html.escape(f"{src}: {info.get('reason', 'Suspicious phrase')}")
        css_cls = "hl-high" if sev == "high" else "hl-med"
        return f'<mark class="{css_cls}" title="{reason}">{matched_text}</mark>'

    return pattern.sub(_repl, escaped).replace("\n", "<br>")


def generate_human_readable_summary(
    risk_result: dict[str, Any],
    ml_explanation: dict[str, Any],
    security_analysis: dict[str, Any],
) -> str:
    """Produce a clear, non-jargon summary explaining the final classification."""
    cls = risk_result["classification"]
    score = risk_result["risk_score"]
    ml_pred = risk_result["ml_prediction"]
    ml_conf = risk_result["ml_confidence"]
    counts = security_analysis["counts"]

    if cls == "HIGH RISK":
        lead = f"This email is classified as HIGH RISK (score {score}/100) and shows strong warning signs of a fake or fraudulent banking message."
    elif cls == "SUSPICIOUS":
        lead = f"This email is classified as SUSPICIOUS (score {score}/100) and contains anomalies that warrant independent verification."
    else:
        lead = f"This email is classified as LIKELY GENUINE (score {score}/100) because few phishing signals were detected — however, no automated tool can guarantee authenticity from text or sender address alone."

    sec_line = (
        f"Static security checks found {counts['high']} high-severity, "
        f"{counts['medium']} medium-severity, and {counts['low']} low-severity evidence-based indicator(s)."
    )
    ml_line = (
        f"Separately, the ML text model predicted '{ml_pred}' with {ml_conf:.1%} confidence "
        f"(explained via {ml_explanation['method']})."
    )
    return f"{lead} {sec_line} {ml_line}"
