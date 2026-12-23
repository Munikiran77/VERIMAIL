"""
BankShield AI — Explainable Detection of Fake Bank Transaction Emails.

Owner: Member 3 (Frontend Engineer) & Member 4 (Integration)
Run: streamlit run app.py
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import Arc, Wedge

from src.database import (
    clear_history,
    get_dashboard_stats,
    get_recent_scans,
    init_db,
    save_scan,
)
from src.email_analyzer import analyze_email, parse_eml_bytes
from src.explainability import (
    build_security_explanations,
    collect_suspicious_phrases,
    explain_ml_prediction,
    generate_human_readable_summary,
    render_highlighted_html,
)
from src.risk_engine import (
    CLASS_GENUINE,
    CLASS_HIGH_RISK,
    CLASS_SUSPICIOUS,
    RiskConfig,
    assess_risk,
    build_report_json,
    build_report_text,
)
from src.train_model import (
    DEFAULT_MODEL_PATH,
    load_model_bundle,
    predict_email,
    train_and_evaluate,
)

# ---------------------------------------------------------------------------
# Page Config & Palette
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="BankShield AI — Email Threat Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = {
    "bg": "#080D1B",
    "bg_sec": "#101A2E",
    "card": "#152238",
    "blue": "#2997FF",
    "green": "#22C55E",
    "amber": "#F59E0B",
    "red": "#EF4444",
    "text": "#FFFFFF",
    "muted": "#94A3B8",
}

PROJECT_ROOT = Path(__file__).resolve().parent
CSS_PATH = PROJECT_ROOT / "assets" / "style.css"

DEMO_SAMPLES: dict[str, dict[str, str]] = {
    "Legitimate Alert": {
        "subject": "Transaction Alert: Debit of $42.50",
        "sender": "Bank Alerts <alerts@chase.com>",
        "body": (
            "Hello,\n\n"
            "A debit card purchase of $42.50 was made at Whole Foods Market on December 18 "
            "using your card ending in 7734.\n\n"
            "If you recognize this purchase, no further action is needed. If not, please open "
            "the official Chase mobile app or call the phone number printed on the back of your card.\n\n"
            "Security reminder: We will never email or call asking you to share your OTP, password, or ATM PIN."
        ),
    },
    "Fake Debit + Bad URL": {
        "subject": "URGENT: Unauthorized Debit of $1,890 - Action Required",
        "sender": "Bank Security <alerts@bankofamer1ca-secure.top>",
        "body": (
            "Dear Customer,\n\n"
            "ALERT! An unauthorized transaction of $1,890.00 was detected on your account. "
            "Your account will be suspended within 24 hours unless you verify immediately.\n\n"
            "Click here right now to cancel and confirm your password and ATM PIN:\n"
            "http://bit.ly/cancel-boa-tx\n\n"
            "Failure to respond immediately will result in account freeze."
        ),
    },
    "OTP Theft Attempt": {
        "subject": "Share OTP to Cancel Fraudulent Transfer",
        "sender": "Fraud Desk <fraud-desk@sbi-alert-support.com>",
        "body": (
            "Dear Valued Customer,\n\n"
            "URGENT: A transfer of INR 49,999 is pending from your SBI account. "
            "Reply to this email immediately with the 6-digit OTP sent to your phone "
            "to cancel this transaction before funds leave your account.\n\n"
            "You may also confirm your KYC at http://sbi-kyc-suspended.tk/verify"
        ),
    },
    "Missing Sender": {
        "subject": "Verify Your Account Immediately",
        "sender": "",
        "body": (
            "Dear Customer,\n\n"
            "We detected unusual activity on your banking profile. Please verify your identity "
            "within 12 hours by confirming your online password at http://185.220.101.4/unlock"
        ),
    },
}


# ---------------------------------------------------------------------------
# Helpers & Resource Loaders
# ---------------------------------------------------------------------------
def load_css() -> None:
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading ML model...")
def get_model_bundle() -> dict[str, Any]:
    if not DEFAULT_MODEL_PATH.exists():
        return train_and_evaluate()
    return load_model_bundle(DEFAULT_MODEL_PATH)


def badge_html(classification: str) -> str:
    if classification == CLASS_HIGH_RISK:
        return '<span class="bs-badge bs-badge-high">🚨 HIGH RISK</span>'
    if classification == CLASS_SUSPICIOUS:
        return '<span class="bs-badge bs-badge-susp">⚠️ SUSPICIOUS</span>'
    return '<span class="bs-badge bs-badge-clean">✅ LIKELY GENUINE</span>'


def score_color(score: int, susp_th: int = 35, high_th: int = 65) -> str:
    if score >= high_th:
        return COLORS["red"]
    if score >= susp_th:
        return COLORS["amber"]
    return COLORS["green"]


def run_full_analysis(
    subject: str,
    sender: str,
    body: str,
    risk_config: RiskConfig,
    model_bundle: dict[str, Any],
    body_html: str = "",
    reply_to: str = "",
    return_path: str = "",
    auth_results: str = "",
    attachments: list[str] | None = None,
    save_to_db: bool = True,
) -> dict[str, Any]:
    ml_result = predict_email(subject, body, model_bundle=model_bundle)
    security_analysis = analyze_email(
        subject=subject,
        sender=sender,
        body=body,
        body_html=body_html,
        reply_to=reply_to,
        return_path=return_path,
        auth_results=auth_results,
        attachments=attachments,
    )
    risk_result = assess_risk(ml_result, security_analysis, config=risk_config)
    ml_explanation = explain_ml_prediction(subject, body, model_bundle=model_bundle, top_k=10)
    security_cards = build_security_explanations(security_analysis)
    phrases = collect_suspicious_phrases(security_analysis, ml_explanation)
    summary = generate_human_readable_summary(risk_result, ml_explanation, security_analysis)

    if save_to_db:
        save_scan(
            subject=subject,
            sender=sender,
            classification=risk_result["classification"],
            risk_score=risk_result["risk_score"],
            ml_prediction=risk_result["ml_prediction"],
            ml_confidence=risk_result["ml_confidence"],
        )

    return {
        "subject": subject,
        "sender": sender,
        "body": body,
        "attachments": attachments or [],
        "ml_result": ml_result,
        "security_analysis": security_analysis,
        "risk_result": risk_result,
        "ml_explanation": ml_explanation,
        "security_cards": security_cards,
        "phrases": phrases,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Matplotlib Dark-Themed Charts
# ---------------------------------------------------------------------------
def plot_risk_gauge(score: int, susp_th: int, high_th: int) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.4, 2.55), dpi=130)
    fig.patch.set_facecolor(COLORS["card"])
    ax.set_facecolor(COLORS["card"])
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-0.22, 1.2)
    ax.axis("off")

    # Background track arcs representing configured risk zones.
    def angle_for(val: float) -> float:
        return 180.0 - (val / 100.0) * 180.0

    # Faint track segments
    zones = [
        (0, susp_th, COLORS["green"]),
        (susp_th, high_th, COLORS["amber"]),
        (high_th, 100, COLORS["red"]),
    ]
    for start, end, col in zones:
        wedge = Wedge(
            (0, 0), 1.0, angle_for(end), angle_for(start),
            width=0.22, facecolor=col, alpha=0.24, edgecolor=COLORS["card"], linewidth=1.2
        )
        ax.add_patch(wedge)

    # Active score arc
    active_col = score_color(score, susp_th, high_th)
    if score > 0:
        active = Wedge(
            (0, 0), 1.0, angle_for(score), 180.0,
            width=0.22, facecolor=active_col, edgecolor="none"
        )
        ax.add_patch(active)

    # Outer accent ring
    ring = Arc((0, 0), 2.12, 2.12, angle=0, theta1=0, theta2=180, color=COLORS["blue"], alpha=0.22, lw=1.2)
    ax.add_patch(ring)

    # Score needle indicator dot
    rad = np.deg2rad(angle_for(score))
    nx, ny = 0.89 * np.cos(rad), 0.89 * np.sin(rad)
    ax.scatter([nx], [ny], s=75, color="#FFFFFF", edgecolor=active_col, linewidth=2.2, zorder=5)

    ax.text(0, 0.34, f"{score}", ha="center", va="center", fontsize=34, fontweight="bold", color="#FFFFFF")
    ax.text(0, 0.08, "HEURISTIC RISK SCORE / 100", ha="center", va="center", fontsize=7.6, color=COLORS["muted"], fontweight="bold")
    ax.text(-1.02, -0.1, "0", ha="center", fontsize=8, color=COLORS["muted"])
    ax.text(0, 1.11, "50", ha="center", fontsize=8, color=COLORS["muted"])
    ax.text(1.02, -0.1, "100", ha="center", fontsize=8, color=COLORS["muted"])

    plt.tight_layout(pad=0.1)
    return fig


def plot_risk_distribution(stats: dict[str, Any]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.2, 2.65), dpi=130)
    fig.patch.set_facecolor(COLORS["card"])
    ax.set_facecolor(COLORS["card"])

    labels = ["Likely Genuine", "Suspicious", "High Risk"]
    values = [stats["likely_genuine"], stats["suspicious"], stats["high_risk"]]
    bar_colors = [COLORS["green"], COLORS["amber"], COLORS["red"]]

    if sum(values) == 0:
        ax.text(0.5, 0.5, "No scans recorded yet.\nAnalyze an email to populate metrics.",
                ha="center", va="center", color=COLORS["muted"], fontsize=9.5, transform=ax.transAxes)
        ax.axis("off")
        return fig

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, color=bar_colors, height=0.52, edgecolor="none")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, color="#E2E8F0", fontsize=9, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Emails Analysed", color=COLORS["muted"], fontsize=8.5)
    ax.tick_params(axis="x", colors=COLORS["muted"], labelsize=8)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlim(0, max(values) * 1.25 + 0.5)

    for bar, v in zip(bars, values):
        ax.text(v + max(values) * 0.03 + 0.05, bar.get_y() + bar.get_height() / 2,
                str(v), va="center", color="#FFFFFF", fontweight="bold", fontsize=9)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#2B3D5E")
    ax.spines["bottom"].set_color("#2B3D5E")
    ax.grid(axis="x", color="#223250", linestyle="--", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)

    plt.tight_layout(pad=0.6)
    return fig


def plot_score_breakdown(breakdown: dict[str, Any]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 2.35), dpi=130)
    fig.patch.set_facecolor(COLORS["card"])
    ax.set_facecolor(COLORS["card"])

    labels = ["ML Text Score", "Sender & Domain", "URL Static Check", "Content Rules"]
    vals = [
        breakdown["ml_text_score"],
        breakdown["sender_domain_score"],
        breakdown["url_security_score"],
        breakdown["content_indicator_score"],
    ]
    cols = [
        COLORS["red"] if v >= 65 else (COLORS["amber"] if v >= 35 else COLORS["blue"])
        for v in vals
    ]

    y = np.arange(len(labels))
    ax.barh(y, [100] * 4, color="#0D1628", height=0.5)
    bars = ax.barh(y, vals, color=cols, height=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color="#E2E8F0", fontsize=8.8, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.tick_params(axis="x", colors=COLORS["muted"], labelsize=7.5)

    for bar, v in zip(bars, vals):
        ax.text(min(v + 2.2, 102), bar.get_y() + bar.get_height() / 2,
                f"{v:.0f}", va="center", color="#FFFFFF", fontsize=8.4, fontweight="bold")

    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#2B3D5E")
    plt.tight_layout(pad=0.5)
    return fig


def plot_shap_contributions(top_contributions: list[dict[str, Any]]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.8, max(2.8, 0.36 * len(top_contributions) + 0.9)), dpi=130)
    fig.patch.set_facecolor(COLORS["card"])
    ax.set_facecolor(COLORS["card"])

    ordered = sorted(top_contributions, key=lambda d: d["contribution"])
    feats = [d["feature"] for d in ordered]
    vals = [d["contribution"] for d in ordered]
    cols = [COLORS["red"] if v > 0 else COLORS["green"] for v in vals]

    y = np.arange(len(feats))
    ax.barh(y, vals, color=cols, height=0.58)
    ax.axvline(0, color="#64748B", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(feats, color="#E2E8F0", fontsize=8.8, fontfamily="monospace")
    ax.set_xlabel("← Toward Legitimate     Contribution     Toward Phishing →", color=COLORS["muted"], fontsize=8.2)
    ax.tick_params(axis="x", colors=COLORS["muted"], labelsize=8)

    span = max(abs(v) for v in vals) if vals else 0.1
    ax.set_xlim(-span * 1.28, span * 1.28)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#2B3D5E")
    ax.spines["bottom"].set_color("#2B3D5E")
    ax.grid(axis="x", color="#223250", linestyle="--", linewidth=0.55, alpha=0.7)
    ax.set_axisbelow(True)

    plt.tight_layout(pad=0.6)
    return fig


def plot_confusion_matrix(cm_list: list[list[int]]) -> plt.Figure:
    cm = np.asarray(cm_list)
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=130)
    fig.patch.set_facecolor(COLORS["card"])
    ax.set_facecolor(COLORS["card"])

    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Legit", "Pred: Phish"], color="#E2E8F0", fontsize=8.8)
    ax.set_yticklabels(["Actual: Legit", "Actual: Phish"], color="#E2E8F0", fontsize=8.8)

    thresh = cm.max() / 2.0 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=15, fontweight="bold",
                    color="#080D1B" if cm[i, j] > thresh else "#FFFFFF")

    for spine in ax.spines.values():
        spine.set_color("#2B3D5E")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(colors=COLORS["muted"], labelsize=7.5)
    plt.tight_layout(pad=0.5)
    return fig


def plot_top_model_features(top_features: dict[str, list[dict[str, Any]]]) -> plt.Figure:
    phish = top_features["phishing"][:8]
    legit = top_features["legitimate"][:8]
    combined = sorted(legit + phish, key=lambda d: d["weight"])

    fig, ax = plt.subplots(figsize=(7.0, 4.4), dpi=130)
    fig.patch.set_facecolor(COLORS["card"])
    ax.set_facecolor(COLORS["card"])

    names = [d["feature"] for d in combined]
    weights = [d["weight"] for d in combined]
    cols = [COLORS["red"] if w > 0 else COLORS["green"] for w in weights]

    y = np.arange(len(names))
    ax.barh(y, weights, color=cols, height=0.62)
    ax.axvline(0, color="#64748B", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(names, color="#E2E8F0", fontsize=8.5, fontfamily="monospace")
    ax.set_xlabel("Logistic Regression Coefficient (TF-IDF Weight)", color=COLORS["muted"], fontsize=8.5)
    ax.tick_params(axis="x", colors=COLORS["muted"], labelsize=8)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#2B3D5E")
    ax.spines["bottom"].set_color("#2B3D5E")
    ax.grid(axis="x", color="#223250", linestyle="--", linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    plt.tight_layout(pad=0.6)
    return fig


# ---------------------------------------------------------------------------
# UI Render Sections
# ---------------------------------------------------------------------------
def render_kpi_cards(stats: dict[str, Any]) -> None:
    st.markdown(
        f"""
        <div class="bs-kpi-grid">
            <div class="bs-kpi-card">
                <div class="bs-kpi-bar" style="background: linear-gradient(90deg,#2997FF,#60A5FA);"></div>
                <div class="bs-kpi-label">Total Emails Analysed</div>
                <div class="bs-kpi-value">{stats['total']}</div>
                <div class="bs-kpi-sub">Avg risk score: {stats['avg_risk_score']}/100</div>
            </div>
            <div class="bs-kpi-card">
                <div class="bs-kpi-bar" style="background: linear-gradient(90deg,#EF4444,#F87171);"></div>
                <div class="bs-kpi-label">High Risk</div>
                <div class="bs-kpi-value" style="color:#FCA5A5;">{stats['high_risk']}</div>
                <div class="bs-kpi-sub">Immediate action advised</div>
            </div>
            <div class="bs-kpi-card">
                <div class="bs-kpi-bar" style="background: linear-gradient(90deg,#F59E0B,#FBBF24);"></div>
                <div class="bs-kpi-label">Suspicious</div>
                <div class="bs-kpi-value" style="color:#FCD34D;">{stats['suspicious']}</div>
                <div class="bs-kpi-sub">Manual verification advised</div>
            </div>
            <div class="bs-kpi-card">
                <div class="bs-kpi-bar" style="background: linear-gradient(90deg,#22C55E,#4ADE80);"></div>
                <div class="bs-kpi-label">Likely Genuine</div>
                <div class="bs-kpi-value" style="color:#86EFAC;">{stats['likely_genuine']}</div>
                <div class="bs-kpi-sub">No guarantee — still verify</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_analysis_results(res: dict[str, Any]) -> None:
    risk = res["risk_result"]
    ml_exp = res["ml_explanation"]
    sec = res["security_analysis"]
    susp_th = risk["thresholds"]["suspicious"]
    high_th = risk["thresholds"]["high_risk"]

    st.markdown('<div class="bs-section-title">📊 Risk Assessment & Verdict</div>', unsafe_allow_html=True)

    c_gauge, c_verdict = st.columns([1.05, 1.55], gap="medium")
    with c_gauge:
        st.markdown('<div class="bs-card">', unsafe_allow_html=True)
        fig_g = plot_risk_gauge(risk["risk_score"], susp_th, high_th)
        st.pyplot(fig_g, width="stretch")
        plt.close(fig_g)
        st.markdown(
            f'<div style="text-align:center;margin-top:4px;">{badge_html(risk["classification"])}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div style="text-align:center;font-size:0.74rem;color:#94A3B8;margin-top:8px;">'
            f'Thresholds: Suspicious ≥ {susp_th} &nbsp;|&nbsp; High Risk ≥ {high_th}</div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with c_verdict:
        ml_col = COLORS["red"] if risk["ml_prediction"] == "Phishing" else COLORS["green"]
        st.markdown(
            f"""
            <div class="bs-card">
                <div class="bs-card-title">🧠 Executive Verdict Summary</div>
                <p style="font-size:0.9rem;color:#E2E8F0;line-height:1.55;margin-bottom:0.85rem;">
                    {html.escape(res['summary'])}
                </p>
                <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.75rem;">
                    <div style="background:#101A2E;border:1px solid rgba(255,255,255,0.08);border-radius:10px;padding:0.75rem 0.9rem;">
                        <div style="font-size:0.72rem;color:#94A3B8;text-transform:uppercase;letter-spacing:0.05em;">ML Model Prediction (Separate)</div>
                        <div style="font-size:1.15rem;font-weight:800;color:{ml_col};margin-top:0.2rem;">{html.escape(risk['ml_prediction'])}</div>
                        <div style="font-size:0.78rem;color:#CBD5E1;margin-top:0.15rem;">
                            ML Confidence: <strong>{risk['ml_confidence']:.1%}</strong>
                            &nbsp;|&nbsp; Phish prob: {risk['ml_phishing_probability']:.1%}
                        </div>
                    </div>
                    <div style="background:#101A2E;border:1px solid rgba(255,255,255,0.08);border-radius:10px;padding:0.75rem 0.9rem;">
                        <div style="font-size:0.72rem;color:#94A3B8;text-transform:uppercase;letter-spacing:0.05em;">Security Findings (Static Rules)</div>
                        <div style="font-size:1.15rem;font-weight:800;color:#FFFFFF;margin-top:0.2rem;">{sec['counts']['total']} Indicator(s)</div>
                        <div style="font-size:0.78rem;color:#CBD5E1;margin-top:0.15rem;">
                            <span style="color:#FCA5A5;">{sec['counts']['high']} High</span> &nbsp;·&nbsp;
                            <span style="color:#FCD34D;">{sec['counts']['medium']} Med</span> &nbsp;·&nbsp;
                            <span style="color:#93C5FD;">{sec['counts']['low']} Low</span>
                        </div>
                    </div>
                </div>
                <div class="bs-disclaimer">
                    ℹ️ <strong>Important:</strong> {html.escape(risk['disclaimer'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Score Breakdown + Key Reasons
    c_brk, c_rsn = st.columns([1.05, 1.35], gap="medium")
    with c_brk:
        st.markdown('<div class="bs-card"><div class="bs-card-title">📈 Risk Component Breakdown</div>', unsafe_allow_html=True)
        fig_b = plot_score_breakdown(risk["score_breakdown"])
        st.pyplot(fig_b, width="stretch")
        plt.close(fig_b)
        st.markdown("</div>", unsafe_allow_html=True)

    with c_rsn:
        reasons_html = "".join(
            f'<li style="margin-bottom:0.42rem;font-size:0.86rem;color:#E2E8F0;line-height:1.45;">{html.escape(r)}</li>'
            for r in risk["key_reasons"][:7]
        )
        st.markdown(
            f"""
            <div class="bs-card">
                <div class="bs-card-title">🎯 Primary Reasons for Classification</div>
                <ul style="padding-left:1.15rem;margin:0;">{reasons_html}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Explainable AI — Clearly separated tabs (ML/SHAP vs Security Rules vs Preview)
    st.markdown('<div class="bs-section-title">🔬 Explainable AI & Security Evidence</div>', unsafe_allow_html=True)
    xai_tab1, xai_tab2, xai_tab3 = st.tabs([
        "🧠 ML Explanation (SHAP)",
        "🛡️ Evidence-Based Security Analysis",
        "📝 Highlighted Email Preview",
    ])

    with xai_tab1:
        method_badge_col = COLORS["green"] if ml_exp["is_shap"] else COLORS["amber"]
        st.markdown(
            f"""
            <div class="bs-card">
                <div class="bs-card-title">
                    Machine Learning Feature Contributions
                    <span class="bs-pill" style="background:rgba(41,151,255,0.14);color:{method_badge_col};border:1px solid {method_badge_col}55;">
                        {html.escape(ml_exp['method'])}
                    </span>
                </div>
                <p style="font-size:0.84rem;color:#CBD5E1;margin-bottom:0.5rem;">
                    {html.escape(ml_exp['summary'])}
                </p>
                <p style="font-size:0.76rem;color:#94A3B8;margin:0;">
                    Note: This section explains <strong>only</strong> the TF-IDF + Logistic Regression model.
                    Rule-based security checks (URLs, sender domain, OTP/PIN rules) are displayed separately in the next tab.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if ml_exp.get("fallback_reason"):
            st.info(f"Fallback notice: {ml_exp['fallback_reason']}")

        if ml_exp["top_contributions"]:
            fig_s = plot_shap_contributions(ml_exp["top_contributions"])
            st.pyplot(fig_s, width="stretch")
            plt.close(fig_s)

            col_p, col_l = st.columns(2)
            with col_p:
                pills = "".join(
                    f'<span class="bs-pill bs-pill-phish">{html.escape(d["feature"])} ({d["contribution"]:+.3f})</span>'
                    for d in ml_exp["phishing_drivers"][:8]
                ) or '<span style="color:#94A3B8;font-size:0.84rem;">No strong phishing-leaning tokens.</span>'
                st.markdown(f'<div class="bs-card"><div class="bs-card-title" style="color:#FCA5A5;">🔺 Pushing Toward Phishing</div>{pills}</div>', unsafe_allow_html=True)
            with col_l:
                pills = "".join(
                    f'<span class="bs-pill bs-pill-legit">{html.escape(d["feature"])} ({d["contribution"]:+.3f})</span>'
                    for d in ml_exp["legitimate_drivers"][:8]
                ) or '<span style="color:#94A3B8;font-size:0.84rem;">No strong legitimate-leaning tokens.</span>'
                st.markdown(f'<div class="bs-card"><div class="bs-card-title" style="color:#86EFAC;">🔹 Leaning Toward Legitimate</div>{pills}</div>', unsafe_allow_html=True)
        else:
            st.warning("No matching vocabulary terms found for feature-level ML explanation.")

    with xai_tab2:
        st.markdown(
            '<div style="font-size:0.82rem;color:#94A3B8;margin-bottom:0.75rem;">'
            'Source: <strong>Evidence-Based Security Rules (Non-SHAP)</strong> — '
            'Static analysis only. External URLs are <strong>never visited</strong>.</div>',
            unsafe_allow_html=True,
        )

        # 6-indicator status grid
        ind_cards = []
        for ind in sec["content"]["indicators"].values():
            if ind["detected"]:
                cls = "flagged" if ind["severity"] == "high" else "warn"
                stat_txt = "⚠ DETECTED"
                stat_col = "#FCA5A5" if ind["severity"] == "high" else "#FCD34D"
            else:
                cls = "clear"
                stat_txt = "✓ NOT DETECTED"
                stat_col = "#86EFAC"
            ind_cards.append(
                f'<div class="bs-ind-box {cls}">'
                f'<div class="bs-ind-name">{html.escape(ind["label"])}</div>'
                f'<div class="bs-ind-status" style="color:{stat_col};">{stat_txt}</div>'
                f'</div>'
            )
        st.markdown(f'<div class="bs-ind-grid">{"".join(ind_cards)}</div>', unsafe_allow_html=True)

        if sec["content"]["has_security_disclaimer"]:
            st.markdown(
                '<div class="bs-disclaimer" style="border-color:rgba(34,197,94,0.45);background:rgba(34,197,94,0.08);">'
                '✅ Positive signal: Email includes a warning <em>not</em> to share OTP/PIN/password. '
                '(Still verify independently — attackers can copy disclaimers.)</div>',
                unsafe_allow_html=True,
            )

        # Sender Metadata Summary
        sp = sec["sender"]["parsed"]
        st.markdown(
            f"""
            <div class="bs-card" style="margin-top:0.8rem;">
                <div class="bs-card-title">✉️ Sender & Header Snapshot</div>
                <div style="font-size:0.84rem;color:#CBD5E1;line-height:1.65;">
                    <strong>Raw Sender:</strong> <code>{html.escape(sp['raw'] or '(Not provided)')}</code><br>
                    <strong>Parsed Domain:</strong> <code>{html.escape(sp['domain'] or 'N/A')}</code> &nbsp;|&nbsp;
                    <strong>Format Valid:</strong> {'Yes' if sp['valid_format'] == 'true' else 'No'} &nbsp;|&nbsp;
                    <strong>Free Webmail:</strong> {'Yes' if sec['sender']['is_free_provider'] else 'No'}<br>
                    <span style="color:#94A3B8;font-size:0.78rem;">{html.escape(sec['sender']['auth_header_note'])}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # URL Static Analysis Table
        if sec["urls"]["url_count"] > 0:
            st.markdown("#### 🔗 Statically Inspected URLs (Defanged — Not Visited)")
            url_rows = [
                {
                    "Defanged URL": u["url"].replace("http://", "hxxp://").replace("https://", "hxxps://").replace(".", "[.]"),
                    "Domain": u["domain"],
                    "Severity": u["severity"].upper(),
                    "URL Risk": u["risk_score"],
                    "Flags": "; ".join(f["code"].replace("_", " ").title() for f in u["flags"]) or "None",
                }
                for u in sec["urls"]["urls"]
            ]
            st.dataframe(pd.DataFrame(url_rows), width="stretch", hide_index=True)

        # Attachment metadata if from .eml
        if res.get("attachments"):
            st.markdown(f"**Attachments detected (metadata only, never opened):** {', '.join(res['attachments'])}")

        # Detailed evidence cards
        if res["security_cards"]:
            st.markdown("#### Detailed Evidence Findings")
            for card in res["security_cards"]:
                sev = card["severity"]
                ev_html = (
                    f'<div class="bs-finding-evidence">{html.escape(card["evidence"])}</div>'
                    if card.get("evidence") else ""
                )
                st.markdown(
                    f"""
                    <div class="bs-finding bs-finding-{sev}">
                        <div class="bs-finding-head">
                            <span class="bs-finding-title">{html.escape(card['title'])}</span>
                            <span class="bs-finding-source">{html.escape(sev.upper())} · {html.escape(card['category'])}</span>
                        </div>
                        <div class="bs-finding-detail">{html.escape(card['explanation'])}</div>
                        {ev_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.success("No rule-based security anomalies were triggered for this message.")

    with xai_tab3:
        st.markdown(
            '<div style="font-size:0.82rem;color:#94A3B8;margin-bottom:0.6rem;">'
            'Hover highlighted text to see whether it came from a <strong>Security Rule</strong> or an <strong>ML Feature</strong>. '
            'Content is strictly HTML-escaped for safety.</div>',
            unsafe_allow_html=True,
        )
        preview_html = render_highlighted_html(res["body"], res["phrases"])
        st.markdown(f'<div class="bs-email-preview">{preview_html}</div>', unsafe_allow_html=True)

    # Recommendations + Report Download
    st.markdown('<div class="bs-section-title">🧭 Security Recommendations & Export</div>', unsafe_allow_html=True)
    rec_col, dl_col = st.columns([1.65, 0.95], gap="medium")
    with rec_col:
        rec_items = "".join(
            f'<li style="margin-bottom:0.45rem;font-size:0.87rem;color:#E2E8F0;line-height:1.45;">{html.escape(r)}</li>'
            for r in risk["recommendations"]
        )
        st.markdown(f'<div class="bs-card"><ul style="padding-left:1.2rem;margin:0;">{rec_items}</ul></div>', unsafe_allow_html=True)

    with dl_col:
        txt_report = build_report_text(res["subject"], res["sender"], risk, ml_exp, sec)
        json_report = build_report_json(res["subject"], res["sender"], risk, ml_exp, sec)
        st.markdown('<div class="bs-card"><div class="bs-card-title">📥 Download Analysis Report</div>', unsafe_allow_html=True)
        st.download_button(
            "Download Text Report (.txt)",
            data=txt_report.encode("utf-8"),
            file_name="bankshield_analysis_report.txt",
            mime="text/plain",
            width="stretch",
        )
        st.download_button(
            "Download JSON Report (.json)",
            data=json_report.encode("utf-8"),
            file_name="bankshield_analysis_report.json",
            mime="application/json",
            width="stretch",
        )
        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_dashboard_and_scanner(model_bundle: dict[str, Any], risk_config: RiskConfig) -> None:
    st.markdown(
        """
        <div class="bs-hero">
            <div class="bs-hero-eyebrow">🛡️ Explainable Email Threat Intelligence</div>
            <div class="bs-hero-title">BankShield AI Command Center</div>
            <p class="bs-hero-desc">
                Detect potentially fraudulent bank transaction emails using <strong>TF-IDF + Logistic Regression</strong>,
                <strong>SHAP feature explanations</strong>, and <strong>static security analysis</strong> — without visiting suspicious links or storing email bodies.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stats = get_dashboard_stats()
    render_kpi_cards(stats)

    # Top overview charts + recent history preview
    ov_left, ov_right = st.columns([1.05, 1.35], gap="medium")
    with ov_left:
        st.markdown('<div class="bs-card"><div class="bs-card-title">📊 Risk Distribution</div>', unsafe_allow_html=True)
        fig_dist = plot_risk_distribution(stats)
        st.pyplot(fig_dist, width="stretch")
        plt.close(fig_dist)
        st.markdown("</div>", unsafe_allow_html=True)

    with ov_right:
        st.markdown('<div class="bs-card"><div class="bs-card-title">🕒 Recent Analysis History</div>', unsafe_allow_html=True)
        recent = get_recent_scans(limit=5)
        if recent:
            df_rec = pd.DataFrame(recent)[["subject", "sender", "classification", "risk_score", "timestamp"]]
            df_rec.columns = ["Subject", "Sender", "Classification", "Risk", "Timestamp"]
            st.dataframe(df_rec, width="stretch", hide_index=True, height=205)
        else:
            st.info("No emails scanned yet. Use the scanner below or click a quick demo preset to run your first scan.")
        st.markdown("</div>", unsafe_allow_html=True)

    # Scanner Section
    st.markdown('<div class="bs-section-title">🔍 Email Security Scanner</div>', unsafe_allow_html=True)

    # Initialize editable fields cleanly in session_state
    st.session_state.setdefault("scan_subject", "")
    st.session_state.setdefault("scan_sender", "")
    st.session_state.setdefault("scan_body", "")

    tab_paste, tab_eml = st.tabs(["📋 Paste Email Content", "📁 Upload .eml File"])

    with tab_paste:
        st.caption("Quick demo presets (synthetic examples for testing):")
        pcols = st.columns(len(DEMO_SAMPLES) + 1)
        for idx, (label, sample) in enumerate(DEMO_SAMPLES.items()):
            if pcols[idx].button(label, key=f"preset_{idx}", width="stretch"):
                st.session_state["scan_subject"] = sample["subject"]
                st.session_state["scan_sender"] = sample["sender"]
                st.session_state["scan_body"] = sample["body"]
        if pcols[-1].button("Clear", key="preset_clear", width="stretch"):
            st.session_state["scan_subject"] = ""
            st.session_state["scan_sender"] = ""
            st.session_state["scan_body"] = ""
            st.session_state.pop("last_result", None)

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            subject_in = st.text_input("Email Subject", key="scan_subject", placeholder="e.g., Transaction Alert: Debit of $42.50")
        with col_s2:
            sender_in = st.text_input("Sender Email Address", key="scan_sender", placeholder="e.g., alerts@yourbank.com (optional)")

        body_in = st.text_area(
            "Email Body Content",
            key="scan_body",
            height=195,
            placeholder="Paste the complete text of the bank transaction email here...",
        )

        if st.button("🛡️ Analyse Email", type="primary", width="stretch", key="btn_analyze_paste"):
            if not subject_in.strip() and not body_in.strip():
                st.warning("Please enter an email subject or body content before running analysis.")
            else:
                with st.spinner("Running ML classification, SHAP explainability, and static security analysis..."):
                    st.session_state["last_result"] = run_full_analysis(
                        subject=subject_in,
                        sender=sender_in,
                        body=body_in,
                        risk_config=risk_config,
                        model_bundle=model_bundle,
                        save_to_db=True,
                    )
                st.rerun()

    with tab_eml:
        st.caption("Upload a raw `.eml` file. Parsed safely as untrusted data — attachments are never executed and links are never opened.")
        uploaded = st.file_uploader("Choose an .eml email file", type=["eml"], key="eml_uploader")
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            try:
                parsed = parse_eml_bytes(raw_bytes)
                st.success(f"Parsed `.eml` file successfully: **{uploaded.name}**")
                with st.expander("Preview Parsed Headers", expanded=False):
                    st.write(f"**Subject:** {parsed['subject'] or '(None)'}")
                    st.write(f"**From:** {parsed['sender'] or '(None)'}")
                    st.write(f"**Reply-To:** {parsed['reply_to'] or '(None)'}")
                    st.write(f"**Date:** {parsed['date'] or '(None)'}")
                    if parsed["attachments"]:
                        st.write(f"**Attachments (metadata only):** {', '.join(parsed['attachments'])}")

                if st.button("🛡️ Analyse Uploaded .eml", type="primary", width="stretch", key="btn_analyze_eml"):
                    with st.spinner("Analyzing uploaded .eml message..."):
                        st.session_state["last_result"] = run_full_analysis(
                            subject=parsed["subject"],
                            sender=parsed["sender"],
                            body=parsed["body_text"],
                            body_html=parsed["body_html"],
                            reply_to=parsed["reply_to"],
                            return_path=parsed["return_path"],
                            auth_results=parsed["auth_results"],
                            attachments=parsed["attachments"],
                            risk_config=risk_config,
                            model_bundle=model_bundle,
                            save_to_db=True,
                        )
                    st.rerun()
            except ValueError as exc:
                st.error(f"⚠️ Invalid Email File: {exc}")

    if "last_result" in st.session_state:
        render_analysis_results(st.session_state["last_result"])


def page_scan_history() -> None:
    st.markdown(
        """
        <div class="bs-hero">
            <div class="bs-hero-eyebrow">🗄️ SQLite Audit Log</div>
            <div class="bs-hero-title">Scan History</div>
            <p class="bs-hero-desc">
                Privacy-first scan log storing only metadata and risk verdicts. <strong>Full email bodies are never stored</strong> in SQLite by default.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stats = get_dashboard_stats()
    render_kpi_cards(stats)

    f1, f2, f3 = st.columns([1.2, 1.4, 0.8])
    with f1:
        cls_filter = st.selectbox("Filter Classification", ["ALL", CLASS_HIGH_RISK, CLASS_SUSPICIOUS, CLASS_GENUINE])
    with f2:
        search_q = st.text_input("Search Subject or Sender", placeholder="Type keyword...")
    with f3:
        st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        confirm_clear = st.checkbox("Confirm clear", key="chk_confirm_clear")

    rows = get_recent_scans(limit=200, classification_filter=cls_filter)
    if search_q.strip():
        q = search_q.strip().lower()
        rows = [r for r in rows if q in r["subject"].lower() or q in r["sender"].lower()]

    if rows:
        df = pd.DataFrame(rows)
        df["ml_confidence"] = df["ml_confidence"].apply(lambda x: f"{float(x):.1%}")
        df.columns = ["ID", "Subject", "Sender", "Classification", "Risk Score", "ML Prediction", "ML Confidence", "Timestamp"]
        st.dataframe(df, width="stretch", hide_index=True)
    else:
        st.info("No matching scan records found.")

    if st.button("🗑️ Clear Scan History", disabled=not confirm_clear):
        deleted = clear_history()
        st.success(f"Cleared {deleted} scan history record(s).")
        st.rerun()


def page_model_metrics(model_bundle: dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="bs-hero">
            <div class="bs-hero-eyebrow">📈 Transparency & Evaluation</div>
            <div class="bs-hero-title">ML Model & Evaluation Metrics</div>
            <p class="bs-hero-desc">
                Real metrics computed on a held-out stratified split of the labelled dataset using <strong>TF-IDF + Logistic Regression</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ds = model_bundle["dataset_info"]
    if ds.get("is_synthetic"):
        st.markdown(
            f'<div class="bs-synthetic-banner">⚠️ <strong>Dataset Disclosure:</strong> {html.escape(ds["note"])}</div>',
            unsafe_allow_html=True,
        )

    m = model_bundle["metrics"]
    st.markdown(
        f"""
        <div class="bs-kpi-grid">
            <div class="bs-kpi-card">
                <div class="bs-kpi-bar" style="background:#2997FF;"></div>
                <div class="bs-kpi-label">Accuracy</div>
                <div class="bs-kpi-value">{m['accuracy']:.1%}</div>
                <div class="bs-kpi-sub">Held-out test set (n={m['test_size']})</div>
            </div>
            <div class="bs-kpi-card">
                <div class="bs-kpi-bar" style="background:#22C55E;"></div>
                <div class="bs-kpi-label">Precision</div>
                <div class="bs-kpi-value">{m['precision']:.1%}</div>
                <div class="bs-kpi-sub">Phishing class</div>
            </div>
            <div class="bs-kpi-card">
                <div class="bs-kpi-bar" style="background:#F59E0B;"></div>
                <div class="bs-kpi-label">Recall</div>
                <div class="bs-kpi-value">{m['recall']:.1%}</div>
                <div class="bs-kpi-sub">Phishing class</div>
            </div>
            <div class="bs-kpi-card">
                <div class="bs-kpi-bar" style="background:#EF4444;"></div>
                <div class="bs-kpi-label">F1-Score</div>
                <div class="bs-kpi-value">{m['f1']:.1%}</div>
                <div class="bs-kpi-sub">Balanced harmonic mean</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_cm, col_info = st.columns([1.0, 1.3], gap="medium")
    with col_cm:
        st.markdown('<div class="bs-card"><div class="bs-card-title">Confusion Matrix (Test Split)</div>', unsafe_allow_html=True)
        fig_cm = plot_confusion_matrix(m["confusion_matrix"])
        st.pyplot(fig_cm, width="stretch")
        plt.close(fig_cm)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_info:
        dist = m["class_distribution"]
        st.markdown(
            f"""
            <div class="bs-card">
                <div class="bs-card-title">Model & Training Details</div>
                <ul style="font-size:0.87rem;color:#CBD5E1;line-height:1.7;padding-left:1.2rem;margin:0;">
                    <li><strong>Algorithm:</strong> {html.escape(model_bundle['model_type'])}</li>
                    <li><strong>Dataset File:</strong> <code>data/{html.escape(ds['path'])}</code></li>
                    <li><strong>Total Labelled Samples:</strong> {m['total_samples']} ({dist['Legitimate']} Legitimate / {dist['Phishing']} Phishing)</li>
                    <li><strong>Train / Test Split:</strong> {m['train_size']} / {m['test_size']} (stratified)</li>
                    <li><strong>Saved Artifact:</strong> <code>models/email_detector.pkl</code> (Joblib)</li>
                    <li><strong>Last Trained:</strong> {html.escape(model_bundle['trained_at'])}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🔄 Retrain Model From data/emails.csv"):
            with st.spinner("Retraining model..."):
                train_and_evaluate()
                get_model_bundle.clear()
            st.success("Model retrained and saved successfully.")
            st.rerun()

    st.markdown('<div class="bs-card"><div class="bs-card-title">Top Learned TF-IDF Features (Global Model Weights)</div>', unsafe_allow_html=True)
    fig_tf = plot_top_model_features(model_bundle["top_features"])
    st.pyplot(fig_tf, width="stretch")
    plt.close(fig_tf)
    st.markdown("</div>", unsafe_allow_html=True)


def page_security_guide() -> None:
    st.markdown(
        """
        <div class="bs-hero">
            <div class="bs-hero-eyebrow">🎓 Defense Playbook</div>
            <div class="bs-hero-title">How BankShield AI Works & Safety Guide</div>
            <p class="bs-hero-desc">
                Understand the architecture, explainability boundaries, and practical habits to stay safe from bank phishing emails.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown(
            """
            <div class="bs-card">
                <div class="bs-card-title">🚨 Common Bank Phishing Red Flags</div>
                <ul style="font-size:0.87rem;color:#CBD5E1;line-height:1.65;padding-left:1.2rem;margin:0;">
                    <li>Urgent threats claiming your account will be frozen within hours.</li>
                    <li>Requests to reply with or enter your <strong>OTP, ATM PIN, UPI PIN, CVV, or password</strong>.</li>
                    <li>Lookalike domains (e.g. <code>bankofamer1ca-secure.top</code>) or free email providers.</li>
                    <li>Shortened links (<code>bit.ly</code>, <code>tinyurl.com</code>) or raw IP URLs.</li>
                    <li>Generic greetings (<em>"Dear Customer"</em>) paired with large unexpected debit alarms.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="bs-card">
                <div class="bs-card-title">🛡️ System Architecture & Honesty Guarantees</div>
                <ul style="font-size:0.87rem;color:#CBD5E1;line-height:1.65;padding-left:1.2rem;margin:0;">
                    <li><strong>ML Prediction vs Risk Score:</strong> Always shown separately so users understand model confidence vs rule-based severity.</li>
                    <li><strong>SHAP vs Security Rules:</strong> SHAP explains only the Logistic Regression model; regex/domain/URL rules are clearly tagged as non-SHAP evidence.</li>
                    <li><strong>No Auto-Visiting Links:</strong> URLs are parsed strictly as strings.</li>
                    <li><strong>Privacy by Default:</strong> SQLite never stores complete email bodies.</li>
                    <li><strong>No False Guarantees:</strong> Even <code>LIKELY GENUINE</code> emails should be verified through official banking channels.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    load_css()
    init_db()
    model_bundle = get_model_bundle()

    with st.sidebar:
        st.markdown(
            """
            <div class="bs-brand">
                <div class="bs-brand-icon">🛡️</div>
                <div>
                    <div class="bs-brand-title">BANKSHIELD AI</div>
                    <div class="bs-brand-sub">Threat Intelligence</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            [
                "Dashboard & Scanner",
                "Scan History",
                "Model & Metrics",
                "Security Guide",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("**⚙️ Risk Thresholds**")
        susp_th = st.slider("Suspicious ≥", min_value=20, max_value=60, value=35, step=5)
        high_th = st.slider("High Risk ≥", min_value=max(susp_th + 10, 45), max_value=90, value=max(65, susp_th + 15), step=5)
        risk_config = RiskConfig(suspicious_threshold=susp_th, high_risk_threshold=high_th)

        st.markdown("---")
        st.markdown(
            """
            <div style="font-size:0.75rem;color:#94A3B8;line-height:1.55;">
                <strong style="color:#E2E8F0;">Safety Status</strong><br>
                ● URL fetching: <span style="color:#86EFAC;">DISABLED</span><br>
                ● Body storage: <span style="color:#86EFAC;">OFF (privacy-first)</span><br>
                ● Model: <span style="color:#93C5FD;">TF-IDF + LogReg</span><br>
                ● Dataset: <span style="color:#FCD34D;">Synthetic Demo</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if page == "Dashboard & Scanner":
        page_dashboard_and_scanner(model_bundle, risk_config)
    elif page == "Scan History":
        page_scan_history()
    elif page == "Model & Metrics":
        page_model_metrics(model_bundle)
    else:
        page_security_guide()


if __name__ == "__main__":
    main()
