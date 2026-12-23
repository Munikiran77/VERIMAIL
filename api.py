"""
VERIMAIL (BankShield AI) — FastAPI Backend Service.

Connects Siva's HTML/CSS/JS frontend and Rishi's n8n automation workflows
to the existing ML, SHAP explainability, static security analysis, risk engine,
and SQLite database modules without duplicating core logic.

Run:
    uvicorn api:app --reload --host 0.0.0.0 --port 8000

Swagger Docs:
    http://localhost:8000/docs
"""

from __future__ import annotations

import os
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Path as ApiPath, Query, Security, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.database import (
    DEFAULT_DB_PATH,
    get_dashboard_stats,
    get_recent_scans,
    get_scan_by_id,
    init_db,
    save_scan,
)
from src.email_analyzer import analyze_email
from src.explainability import (
    _SHAP_AVAILABLE,
    build_security_explanations,
    collect_suspicious_phrases,
    explain_ml_prediction,
    generate_human_readable_summary,
)
from src.risk_engine import (
    CLASS_GENUINE,
    CLASS_HIGH_RISK,
    CLASS_SUSPICIOUS,
    RiskConfig,
    assess_risk,
    build_report_text,
)
from src.train_model import DEFAULT_MODEL_PATH, load_model_bundle, predict_email

# ---------------------------------------------------------------------------
# App State & Configuration
# ---------------------------------------------------------------------------
DB_PATH: Path = Path(os.getenv("VERIMAIL_DB_PATH", str(DEFAULT_DB_PATH)))
MODEL_PATH: Path = Path(os.getenv("VERIMAIL_MODEL_PATH", str(DEFAULT_MODEL_PATH)))

# Allow overriding CORS origins via comma-separated env var in deployment.
_ENV_ORIGINS = [
    o.strip()
    for o in os.getenv("VERIMAIL_CORS_ORIGINS", "").split(",")
    if o.strip()
]
DEFAULT_DEV_ORIGINS = _ENV_ORIGINS or [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://localhost:5500",
    "http://localhost:8000",
    "http://localhost:8080",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:5500",
    "http://127.0.0.1:8000",
    "http://127.0.0.1:8080",
]

_model_bundle: dict[str, Any] | None = None
_model_load_error: str | None = None


def _load_resources() -> None:
    global _model_bundle, _model_load_error
    init_db(DB_PATH)
    try:
        _model_bundle = load_model_bundle(MODEL_PATH)
        _model_load_error = None
    except Exception as exc:
        _model_bundle = None
        _model_load_error = str(exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_resources()
    yield


app = FastAPI(
    title="VERIMAIL API (BankShield AI Backend)",
    description=(
        "REST API for explainable detection of fake bank transaction emails. "
        "Reuses the project's trained TF-IDF + Logistic Regression model, "
        "SHAP LinearExplainer, static sender/URL/content security analyzers, "
        "heuristic risk engine, and privacy-first SQLite store.\n\n"
        "**Authentication:** All `/api/*` endpoints except `GET /api/health` require "
        "an API key sent via the `X-API-Key` HTTP header matching the server's "
        "`VERIMAIL_API_KEY` environment variable. Click **Authorize** in Swagger UI "
        "to enter your key when testing endpoints."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=DEFAULT_DEV_ORIGINS,
    # Also allow any localhost / 127.0.0.1 dev server port Siva uses locally.
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "Authorization", "X-API-Key"],
)

# ---------------------------------------------------------------------------
# API-Key Authentication
# ---------------------------------------------------------------------------
api_key_header = APIKeyHeader(
    name="X-API-Key",
    scheme_name="APIKeyHeader",
    description="Secret API key matching the server's `VERIMAIL_API_KEY` environment variable.",
    auto_error=False,
)


def require_api_key(provided_key: str | None = Security(api_key_header)) -> None:
    """Validate X-API-Key header against VERIMAIL_API_KEY using constant-time comparison."""
    expected_key = os.getenv("VERIMAIL_API_KEY", "").strip()
    if not expected_key:
        # Fail closed if the server operator has not configured VERIMAIL_API_KEY.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication is not configured on the server. Set VERIMAIL_API_KEY.",
        )

    if not provided_key or not provided_key.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Provide a valid X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    # Encode to UTF-8 bytes so secrets.compare_digest handles any input safely.
    is_valid = secrets.compare_digest(
        provided_key.strip().encode("utf-8"),
        expected_key.encode("utf-8"),
    )
    if not is_valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sender: str = Field(
        default="",
        max_length=500,
        description="Sender email address or full From header (optional).",
        examples=["Bank Security <alerts@bankofamer1ca-secure.top>"],
    )
    subject: str = Field(
        default="",
        max_length=500,
        description="Email subject line.",
        examples=["URGENT: Unauthorized Debit of $1,890 - Action Required"],
    )
    body: str = Field(
        default="",
        max_length=100_000,
        description="Plain-text email body to inspect (never permanently stored).",
        examples=[
            "Dear Customer, your account will be suspended in 24 hours. "
            "Verify your password and OTP at http://bit.ly/cancel-boa-tx"
        ],
    )
    body_html: str = Field(
        default="",
        max_length=150_000,
        description="Optional raw HTML body (used strictly for static link/anchor inspection).",
    )
    reply_to: str = Field(
        default="",
        max_length=500,
        description="Optional Reply-To header for mismatch detection.",
    )
    return_path: str = Field(
        default="",
        max_length=500,
        description="Optional Return-Path header for mismatch detection.",
    )
    suspicious_threshold: int | None = Field(
        default=None,
        ge=10,
        le=85,
        description="Optional override for SUSPICIOUS risk threshold (default 35).",
    )
    high_risk_threshold: int | None = Field(
        default=None,
        ge=20,
        le=95,
        description="Optional override for HIGH RISK threshold (default 65).",
    )

    @field_validator("sender", "subject", "body", "body_html", "reply_to", "return_path", mode="before")
    @classmethod
    def _coerce_str(cls, value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError("Field must be a string.")
        return value.strip()

    @model_validator(mode="after")
    def _require_content(self) -> "AnalyzeRequest":
        if not self.subject and not self.body and not self.body_html:
            raise ValueError("At least one of 'subject', 'body', or 'body_html' must be non-empty.")
        if (
            self.suspicious_threshold is not None
            and self.high_risk_threshold is not None
            and self.high_risk_threshold <= self.suspicious_threshold
        ):
            raise ValueError("'high_risk_threshold' must be greater than 'suspicious_threshold'.")
        return self


class DriverItem(BaseModel):
    feature: str
    contribution: float
    direction: Literal["Phishing", "Legitimate"]
    tfidf: float


class ShapExplanationResponse(BaseModel):
    method: str
    is_shap: bool
    fallback_reason: str = ""
    base_value: float
    summary: str
    phishing_drivers: list[DriverItem]
    legitimate_drivers: list[DriverItem]
    top_contributions: list[DriverItem]
    note: str = (
        "Explains only the TF-IDF + Logistic Regression ML prediction. "
        "Rule-based security findings are reported separately in 'security_findings'."
    )


class SecurityFindingItem(BaseModel):
    category: str
    severity: str
    title: str
    explanation: str
    evidence: str
    label_type: str


class SuspiciousUrlItem(BaseModel):
    defanged_url: str
    domain: str
    scheme: str
    risk_score: int
    severity: str
    flags: list[dict[str, str]]


class AnalyzeResponse(BaseModel):
    scan_id: int
    timestamp: str
    subject: str
    sender: str
    classification: Literal["LIKELY GENUINE", "SUSPICIOUS", "HIGH RISK"]
    risk_score: int = Field(ge=0, le=100, description="Heuristic composite risk score (0–100).")
    ml_prediction: str
    ml_confidence: float = Field(ge=0.0, le=1.0, description="ML model confidence (separate from risk_score).")
    ml_phishing_probability: float
    ml_legitimate_probability: float
    summary: str
    score_breakdown: dict[str, Any]
    thresholds: dict[str, int]
    security_findings: list[SecurityFindingItem]
    content_indicators: dict[str, Any]
    suspicious_urls: list[SuspiciousUrlItem]
    anchor_mismatches: list[dict[str, str]]
    suspicious_phrases: list[dict[str, str]]
    shap_explanations: ShapExplanationResponse
    recommendations: list[str]
    disclaimer: str
    body_stored: bool = False


class DashboardResponse(BaseModel):
    total_scans: int
    high_risk_count: int
    suspicious_count: int
    likely_genuine_count: int
    average_risk_score: float


class HistoryItem(BaseModel):
    id: int
    subject: str
    sender: str
    classification: str
    risk_score: int
    ml_prediction: str
    ml_confidence: float
    timestamp: str


class HistoryResponse(BaseModel):
    count: int
    scans: list[HistoryItem]


class ScanDetailResponse(BaseModel):
    scan_id: int
    subject: str
    sender: str
    classification: str
    risk_score: int
    ml_prediction: str
    ml_confidence: float
    timestamp: str
    body_stored: bool = False
    details: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    model_loaded: bool
    model_type: str | None = None
    model_error: str | None = None
    shap_available: bool
    database_ready: bool
    auth_configured: bool
    timestamp: str


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------
def _defang_url(url: str) -> str:
    return (
        url.replace("https://", "hxxps://")
        .replace("http://", "hxxp://")
        .replace(".", "[.]")
    )


def _get_active_model() -> dict[str, Any]:
    if _model_bundle is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "ML model is not loaded. Ensure models/email_detector.pkl exists "
                f"(run `python -m src.train_model`). Error: {_model_load_error or 'unknown'}"
            ),
        )
    return _model_bundle


# ---------------------------------------------------------------------------
# Global Exception Fallback (Never leak secrets or tracebacks)
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def _unhandled_exception_handler(_request, _exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred while processing your request."},
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return backend service availability, model readiness, and SHAP/DB status."""
    db_ok = True
    try:
        init_db(DB_PATH)
    except Exception:
        db_ok = False

    model_ok = _model_bundle is not None
    overall: Literal["ok", "degraded"] = "ok" if (model_ok and db_ok) else "degraded"

    return HealthResponse(
        status=overall,
        service="VERIMAIL API (BankShield AI Backend)",
        version=app.version,
        model_loaded=model_ok,
        model_type=_model_bundle.get("model_type") if model_ok else None,
        model_error=_model_load_error if not model_ok else None,
        shap_available=bool(_SHAP_AVAILABLE),
        database_ready=db_ok,
        auth_configured=bool(os.getenv("VERIMAIL_API_KEY", "").strip()),
        timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    )


@app.post(
    "/api/analyze",
    response_model=AnalyzeResponse,
    tags=["Analysis"],
    dependencies=[Depends(require_api_key)],
    responses={401: {"description": "Missing or invalid X-API-Key header."}},
)
def analyze_email_endpoint(payload: AnalyzeRequest) -> AnalyzeResponse:
    """Analyze a bank transaction email and return explainable risk assessment.

    Suitable for both Siva's frontend `fetch()` calls and Rishi's n8n HTTP Request node.
    """
    bundle = _get_active_model()

    risk_cfg = RiskConfig(
        suspicious_threshold=payload.suspicious_threshold if payload.suspicious_threshold is not None else 35,
        high_risk_threshold=payload.high_risk_threshold if payload.high_risk_threshold is not None else 65,
    )

    # 1. ML classification (includes preprocessing via src.preprocessing.clean_text)
    ml_result = predict_email(payload.subject, payload.body, model_bundle=bundle)

    # 2. Static security analysis (sender, domain, URLs — never visited, content indicators)
    security_analysis = analyze_email(
        subject=payload.subject,
        sender=payload.sender,
        body=payload.body,
        body_html=payload.body_html,
        reply_to=payload.reply_to,
        return_path=payload.return_path,
    )

    # 3. Heuristic risk assessment (keeps ML confidence strictly separate from risk_score)
    risk_result = assess_risk(ml_result, security_analysis, config=risk_cfg)

    # 4. SHAP ML explanation (with transparent fallback labeling if unavailable)
    ml_explanation = explain_ml_prediction(payload.subject, payload.body, model_bundle=bundle, top_k=10)

    # 5. Evidence-based security explanations (non-SHAP) & suspicious phrases
    security_cards = build_security_explanations(security_analysis)
    suspicious_phrases = collect_suspicious_phrases(security_analysis, ml_explanation)
    summary = generate_human_readable_summary(risk_result, ml_explanation, security_analysis)

    # Defang URLs so frontends/automation never accidentally render live phishing links.
    suspicious_urls = [
        {
            "defanged_url": _defang_url(u["url"]),
            "domain": u["domain"],
            "scheme": u["scheme"],
            "risk_score": u["risk_score"],
            "severity": u["severity"],
            "flags": u["flags"],
        }
        for u in security_analysis["urls"]["urls"]
    ]

    shap_payload = {
        "method": ml_explanation["method"],
        "is_shap": bool(ml_explanation["is_shap"]),
        "fallback_reason": ml_explanation.get("fallback_reason", ""),
        "base_value": float(ml_explanation["base_value"]),
        "summary": ml_explanation["summary"],
        "phishing_drivers": ml_explanation["phishing_drivers"],
        "legitimate_drivers": ml_explanation["legitimate_drivers"],
        "top_contributions": ml_explanation["top_contributions"],
        "note": (
            "Explains only the TF-IDF + Logistic Regression ML prediction. "
            "Rule-based security findings are reported separately in 'security_findings'."
        ),
    }

    report_text = build_report_text(
        subject=payload.subject,
        sender=payload.sender,
        risk_result=risk_result,
        ml_explanation=ml_explanation,
        security_analysis=security_analysis,
    )

    # Persist structured investigation details WITHOUT the raw full email body.
    structured_details = {
        "summary": summary,
        "ml_phishing_probability": risk_result["ml_phishing_probability"],
        "ml_legitimate_probability": risk_result["ml_legitimate_probability"],
        "score_breakdown": risk_result["score_breakdown"],
        "thresholds": risk_result["thresholds"],
        "key_reasons": risk_result["key_reasons"],
        "security_findings": security_cards,
        "content_indicators": security_analysis["content"]["indicators"],
        "sender_snapshot": {
            "parsed": security_analysis["sender"]["parsed"],
            "is_free_provider": security_analysis["sender"]["is_free_provider"],
            "has_sender": security_analysis["sender"]["has_sender"],
            "auth_header_note": security_analysis["sender"]["auth_header_note"],
        },
        "suspicious_urls": suspicious_urls,
        "anchor_mismatches": security_analysis["urls"]["anchor_mismatches"],
        "suspicious_phrases": suspicious_phrases,
        "shap_explanations": shap_payload,
        "recommendations": risk_result["recommendations"],
        "disclaimer": risk_result["disclaimer"],
        "report_text": report_text,
    }

    scan_id = save_scan(
        subject=payload.subject,
        sender=payload.sender,
        classification=risk_result["classification"],
        risk_score=risk_result["risk_score"],
        ml_prediction=risk_result["ml_prediction"],
        ml_confidence=risk_result["ml_confidence"],
        details=structured_details,
        db_path=DB_PATH,
    )

    saved_row = get_scan_by_id(scan_id, db_path=DB_PATH)
    timestamp = saved_row["timestamp"] if saved_row else datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    return AnalyzeResponse(
        scan_id=scan_id,
        timestamp=timestamp,
        subject=payload.subject or "(No subject)",
        sender=payload.sender or "(No sender)",
        classification=risk_result["classification"],
        risk_score=risk_result["risk_score"],
        ml_prediction=risk_result["ml_prediction"],
        ml_confidence=risk_result["ml_confidence"],
        ml_phishing_probability=risk_result["ml_phishing_probability"],
        ml_legitimate_probability=risk_result["ml_legitimate_probability"],
        summary=summary,
        score_breakdown=risk_result["score_breakdown"],
        thresholds=risk_result["thresholds"],
        security_findings=[SecurityFindingItem(**c) for c in security_cards],
        content_indicators=security_analysis["content"]["indicators"],
        suspicious_urls=[SuspiciousUrlItem(**u) for u in suspicious_urls],
        anchor_mismatches=security_analysis["urls"]["anchor_mismatches"],
        suspicious_phrases=suspicious_phrases,
        shap_explanations=ShapExplanationResponse(**shap_payload),
        recommendations=risk_result["recommendations"],
        disclaimer=risk_result["disclaimer"],
        body_stored=False,
    )


@app.get(
    "/api/dashboard",
    response_model=DashboardResponse,
    tags=["Dashboard"],
    dependencies=[Depends(require_api_key)],
    responses={401: {"description": "Missing or invalid X-API-Key header."}},
)
def get_dashboard() -> DashboardResponse:
    """Return real aggregate scan statistics computed directly from SQLite."""
    stats = get_dashboard_stats(db_path=DB_PATH)
    return DashboardResponse(
        total_scans=stats["total"],
        high_risk_count=stats["high_risk"],
        suspicious_count=stats["suspicious"],
        likely_genuine_count=stats["likely_genuine"],
        average_risk_score=stats["avg_risk_score"],
    )


@app.get(
    "/api/history",
    response_model=HistoryResponse,
    tags=["History"],
    dependencies=[Depends(require_api_key)],
    responses={401: {"description": "Missing or invalid X-API-Key header."}},
)
def get_history(
    limit: int = Query(default=50, ge=1, le=200, description="Maximum number of scan records to return."),
    classification: str | None = Query(
        default=None,
        description="Optional filter: LIKELY GENUINE, SUSPICIOUS, or HIGH RISK.",
    ),
) -> HistoryResponse:
    """Return previously analysed email metadata ordered newest first."""
    cls_filter: str | None = None
    if classification is not None and classification.strip().upper() != "ALL":
        normalized = classification.strip().upper()
        allowed = {CLASS_GENUINE, CLASS_SUSPICIOUS, CLASS_HIGH_RISK}
        if normalized not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid classification filter '{classification}'. Allowed: {sorted(allowed)}",
            )
        cls_filter = normalized

    rows = get_recent_scans(limit=limit, classification_filter=cls_filter, db_path=DB_PATH)
    return HistoryResponse(
        count=len(rows),
        scans=[HistoryItem(**r) for r in rows],
    )


@app.get(
    "/api/scan/{scan_id}",
    response_model=ScanDetailResponse,
    tags=["Investigation"],
    dependencies=[Depends(require_api_key)],
    responses={401: {"description": "Missing or invalid X-API-Key header."}},
)
def get_scan_details(
    scan_id: int = ApiPath(..., ge=1, description="Unique scan ID returned by POST /api/analyze."),
) -> ScanDetailResponse:
    """Return complete structured investigation details for a specific scan (no raw email body)."""
    record = get_scan_by_id(scan_id, db_path=DB_PATH)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Scan with id={scan_id} not found.")

    return ScanDetailResponse(
        scan_id=record["id"],
        subject=record["subject"],
        sender=record["sender"],
        classification=record["classification"],
        risk_score=record["risk_score"],
        ml_prediction=record["ml_prediction"],
        ml_confidence=record["ml_confidence"],
        timestamp=record["timestamp"],
        body_stored=False,
        details=record.get("details"),
    )


@app.get(
    "/api/scan/{scan_id}/report",
    response_class=PlainTextResponse,
    tags=["Investigation"],
    dependencies=[Depends(require_api_key)],
    responses={401: {"description": "Missing or invalid X-API-Key header."}},
)
def get_scan_report_text(
    scan_id: int = ApiPath(..., ge=1, description="Unique scan ID returned by POST /api/analyze."),
) -> PlainTextResponse:
    """Download the generated plain-text security report for a stored scan."""
    record = get_scan_by_id(scan_id, db_path=DB_PATH)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Scan with id={scan_id} not found.")

    details = record.get("details") or {}
    report_text = details.get("report_text")
    if not report_text:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No detailed report stored for scan id={scan_id} "
                "(likely created by Streamlit metadata-only scan)."
            ),
        )

    return PlainTextResponse(
        content=report_text,
        headers={"Content-Disposition": f'attachment; filename="verimail_scan_{scan_id}_report.txt"'},
    )
