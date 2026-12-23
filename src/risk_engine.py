"""
Risk assessment engine and report builders for BankShield AI.

Owner: Member 2 (Backend and Security Engineer)
Design Principle: Keeps ML model probability/confidence strictly separate from
the overall heuristic security risk score (0–100). Never claims an email is
guaranteed genuine based solely on text or sender headers.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass
class RiskConfig:
    """Configurable thresholds and component weights for risk scoring."""

    suspicious_threshold: int = 35
    high_risk_threshold: int = 65
    ml_weight: float = 0.35
    sender_weight: float = 0.25
    url_weight: float = 0.20
    content_weight: float = 0.20

    def validated(self) -> "RiskConfig":
        susp = max(10, min(85, int(self.suspicious_threshold)))
        high = max(susp + 5, min(95, int(self.high_risk_threshold)))
        total_w = self.ml_weight + self.sender_weight + self.url_weight + self.content_weight
        if total_w <= 0:
            return RiskConfig(suspicious_threshold=susp, high_risk_threshold=high)
        return RiskConfig(
            suspicious_threshold=susp,
            high_risk_threshold=high,
            ml_weight=self.ml_weight / total_w,
            sender_weight=self.sender_weight / total_w,
            url_weight=self.url_weight / total_w,
            content_weight=self.content_weight / total_w,
        )


CLASS_GENUINE = "LIKELY GENUINE"
CLASS_SUSPICIOUS = "SUSPICIOUS"
CLASS_HIGH_RISK = "HIGH RISK"


def _build_recommendations(classification: str, security_analysis: dict[str, Any]) -> list[str]:
    recs: list[str] = []
    indicators = security_analysis["content"]["indicators"]
    url_report = security_analysis["urls"]
    sender_report = security_analysis["sender"]

    if classification == CLASS_HIGH_RISK:
        recs.append("Do NOT click any links, download attachments, or reply to this email.")
        recs.append("Do NOT share any OTP, password, ATM/UPI PIN, CVV, or card details.")
        recs.append("If you already clicked a link or shared details, contact your bank immediately using the official number on your card and freeze your account/card.")
        recs.append("Report this email as phishing to your email provider and your bank's official fraud team.")
    elif classification == CLASS_SUSPICIOUS:
        recs.append("Treat this email with caution and avoid clicking embedded links.")
        recs.append("Independently verify the claim by opening your bank's official mobile app or typing its official website directly into your browser.")
        recs.append("Check the full sender address and compare it carefully with previous legitimate bank messages.")
    else:
        recs.append("No strong phishing indicators were detected, but this is NOT a guarantee that the email is genuine.")
        recs.append("Always verify unexpected financial alerts inside your official banking app or by calling the number printed on your bank card.")

    if indicators["otp_request"]["detected"] or indicators["pin_cvv_request"]["detected"]:
        recs.append("Remember: Legitimate banks never ask for your OTP, ATM PIN, UPI PIN, or CVV over email or links.")
    if url_report["suspicious_count"] > 0 or url_report["anchor_mismatches"]:
        recs.append("Never trust URLs inside alert emails; BankShield AI analyzed links statically and did not visit them.")
    if not sender_report["has_sender"]:
        recs.append("Provide or inspect the original email headers (.eml) to review sender domain details before taking action.")

    # Deduplicate preserving order.
    deduped: list[str] = []
    for r in recs:
        if r not in deduped:
            deduped.append(r)
    return deduped


def assess_risk(
    ml_result: dict[str, Any],
    security_analysis: dict[str, Any],
    config: RiskConfig | None = None,
) -> dict[str, Any]:
    """Compute overall heuristic risk score (0–100) and classification.

    Keeps ML confidence completely separate from the composite risk score.
    """
    cfg = (config or RiskConfig()).validated()

    ml_phish_prob = float(ml_result.get("phishing_probability", 0.0))
    ml_component = ml_phish_prob * 100.0
    sender_component = float(security_analysis["sender"]["score"])
    url_component = float(security_analysis["urls"]["score"])
    content_component = float(security_analysis["content"]["score"])

    weighted_score = (
        ml_component * cfg.ml_weight
        + sender_component * cfg.sender_weight
        + url_component * cfg.url_weight
        + content_component * cfg.content_weight
    )

    # Evidence-based escalation floors for critical banking fraud signals.
    indicators = security_analysis["content"]["indicators"]
    floor_score = 0
    escalation_notes: list[str] = []

    if indicators["pin_cvv_request"]["detected"]:
        floor_score = max(floor_score, 72)
        escalation_notes.append("Critical indicator: requests ATM/UPI PIN or CVV.")
    if indicators["otp_request"]["detected"]:
        floor_score = max(floor_score, 70)
        escalation_notes.append("Critical indicator: requests sharing or entering an OTP.")
    if indicators["password_request"]["detected"] and (url_component >= 25 or sender_component >= 25):
        floor_score = max(floor_score, 70)
        escalation_notes.append("Critical combination: password request with suspicious sender or URL.")
    if security_analysis["urls"]["anchor_mismatches"]:
        floor_score = max(floor_score, 68)
        escalation_notes.append("Deceptive link text does not match actual URL destination.")
    if sender_component >= 45 and url_component >= 40:
        floor_score = max(floor_score, 70)
        escalation_notes.append("Spoofed/suspicious sender combined with high-risk URL.")
    if security_analysis["counts"]["high"] >= 2:
        floor_score = max(floor_score, 66)
    elif security_analysis["counts"]["high"] == 1:
        floor_score = max(floor_score, cfg.suspicious_threshold + 5)

    # Handle missing sender softly without falsely marking clean emails high risk.
    if not security_analysis["sender"]["has_sender"] and floor_score == 0 and weighted_score < cfg.suspicious_threshold:
        escalation_notes.append("Sender address missing: authenticity cannot be evaluated from headers.")

    final_score = int(round(max(0.0, min(100.0, max(weighted_score, float(floor_score))))))

    if final_score >= cfg.high_risk_threshold:
        classification = CLASS_HIGH_RISK
    elif final_score >= cfg.suspicious_threshold:
        classification = CLASS_SUSPICIOUS
    else:
        classification = CLASS_GENUINE

    key_reasons: list[str] = []
    if ml_phish_prob >= 0.7:
        key_reasons.append(f"ML text classifier strongly leans Phishing ({ml_phish_prob:.0%} phishing probability).")
    elif ml_phish_prob >= 0.45:
        key_reasons.append(f"ML text classifier shows moderate phishing signals ({ml_phish_prob:.0%} phishing probability).")
    else:
        key_reasons.append(f"ML text classifier leans Legitimate ({(1.0 - ml_phish_prob):.0%} legitimate probability).")

    for note in escalation_notes:
        if note not in key_reasons:
            key_reasons.append(note)

    for finding in security_analysis["all_findings"][:5]:
        reason = f"[{finding['severity'].upper()}] {finding['title']}: {finding['detail']}"
        if reason not in key_reasons:
            key_reasons.append(reason)

    recommendations = _build_recommendations(classification, security_analysis)

    return {
        "risk_score": final_score,
        "classification": classification,
        "ml_prediction": ml_result.get("label_name", "Unknown"),
        "ml_phishing_probability": ml_phish_prob,
        "ml_legitimate_probability": float(ml_result.get("legitimate_probability", 0.0)),
        "ml_confidence": float(ml_result.get("confidence", 0.0)),
        "score_breakdown": {
            "ml_text_score": round(ml_component, 1),
            "sender_domain_score": round(sender_component, 1),
            "url_security_score": round(url_component, 1),
            "content_indicator_score": round(content_component, 1),
            "weighted_base_score": round(weighted_score, 1),
            "escalation_floor": floor_score,
        },
        "thresholds": {
            "suspicious": cfg.suspicious_threshold,
            "high_risk": cfg.high_risk_threshold,
        },
        "weights": asdict(cfg),
        "key_reasons": key_reasons,
        "recommendations": recommendations,
        "disclaimer": (
            "BankShield AI provides probabilistic and heuristic risk analysis only. "
            "It cannot guarantee fraud detection or confirm that an email is genuine "
            "based solely on its text or sender address."
        ),
    }


def build_report_text(
    subject: str,
    sender: str,
    risk_result: dict[str, Any],
    ml_explanation: dict[str, Any],
    security_analysis: dict[str, Any],
) -> str:
    """Create a plain-text downloadable analysis report (no raw full body stored)."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "=" * 72,
        "BANKSHIELD AI — EMAIL SECURITY ANALYSIS REPORT",
        "=" * 72,
        f"Generated      : {timestamp}",
        f"Subject        : {subject or '(No subject)'}",
        f"Sender         : {sender or '(No sender provided)'}",
        f"Classification : {risk_result['classification']}",
        f"Risk Score     : {risk_result['risk_score']} / 100 (Heuristic Composite)",
        f"ML Prediction  : {risk_result['ml_prediction']}",
        f"ML Confidence  : {risk_result['ml_confidence']:.1%} "
        f"(Phishing prob: {risk_result['ml_phishing_probability']:.1%})",
        f"XAI Method     : {ml_explanation.get('method', 'N/A')}",
        f"Thresholds     : Suspicious >= {risk_result['thresholds']['suspicious']} | "
        f"High Risk >= {risk_result['thresholds']['high_risk']}",
        "-" * 72,
        "SCORE BREAKDOWN",
        "-" * 72,
        f"ML Text Signal      : {risk_result['score_breakdown']['ml_text_score']} / 100",
        f"Sender & Domain     : {risk_result['score_breakdown']['sender_domain_score']} / 100",
        f"URL Static Analysis : {risk_result['score_breakdown']['url_security_score']} / 100",
        f"Content Indicators  : {risk_result['score_breakdown']['content_indicator_score']} / 100",
        "-" * 72,
        "DETECTION REASONS",
        "-" * 72,
    ]
    for i, reason in enumerate(risk_result["key_reasons"], start=1):
        lines.append(f"{i}. {reason}")

    lines.extend(["-" * 72, f"ML FEATURE CONTRIBUTIONS ({ml_explanation.get('method', 'N/A')})", "-" * 72])
    phish_drivers = ml_explanation.get("phishing_drivers", [])[:6]
    legit_drivers = ml_explanation.get("legitimate_drivers", [])[:6]
    lines.append("Toward Phishing : " + (", ".join(f"{d['feature']} ({d['contribution']:+.3f})" for d in phish_drivers) or "None"))
    lines.append("Toward Legitimate: " + (", ".join(f"{d['feature']} ({d['contribution']:+.3f})" for d in legit_drivers) or "None"))

    lines.extend(["-" * 72, "EVIDENCE-BASED SECURITY FINDINGS", "-" * 72])
    if security_analysis["all_findings"]:
        for f in security_analysis["all_findings"]:
            lines.append(f"- [{f['severity'].upper()}] {f['source']} | {f['title']}: {f['detail']}")
            if f.get("evidence"):
                lines.append(f"  Evidence: {f['evidence']}")
    else:
        lines.append("- No rule-based security anomalies detected.")

    lines.extend(["-" * 72, "SECURITY RECOMMENDATIONS", "-" * 72])
    for i, rec in enumerate(risk_result["recommendations"], start=1):
        lines.append(f"{i}. {rec}")

    lines.extend([
        "-" * 72,
        "DISCLAIMER",
        "-" * 72,
        risk_result["disclaimer"],
        "=" * 72,
    ])
    return "\n".join(lines)


def build_report_json(
    subject: str,
    sender: str,
    risk_result: dict[str, Any],
    ml_explanation: dict[str, Any],
    security_analysis: dict[str, Any],
) -> str:
    """Create a structured JSON downloadable analysis report."""
    payload = {
        "application": "BankShield AI",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "email_metadata": {
            "subject": subject or "(No subject)",
            "sender": sender or "(No sender provided)",
        },
        "risk_assessment": risk_result,
        "ml_explanation": {
            "method": ml_explanation.get("method"),
            "is_shap": ml_explanation.get("is_shap"),
            "summary": ml_explanation.get("summary"),
            "phishing_drivers": ml_explanation.get("phishing_drivers", [])[:10],
            "legitimate_drivers": ml_explanation.get("legitimate_drivers", [])[:10],
        },
        "security_findings": security_analysis["all_findings"],
        "url_count": security_analysis["urls"]["url_count"],
        "disclaimer": risk_result["disclaimer"],
    }
    return json.dumps(payload, indent=2)
