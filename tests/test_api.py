"""
FastAPI endpoint tests for VERIMAIL (BankShield AI Backend).

Tests:
- Health check (public, no API key required, never leaks secret)
- API-key authentication (missing key -> 401, invalid key -> 401, unconfigured -> 503)
- Analyze legitimate & phishing emails (including SHAP + defanged URLs + separation)
- n8n-style payload (extra fields, optional HTML)
- Invalid inputs (422 validation & 400 filter errors & 404 missing scan)
- Dashboard real SQLite stats
- History metadata + filtering
- Investigation detail endpoint (no raw email body stored) + report download
- CORS preflight headers allowing X-API-Key for Siva's frontend origin
- Swagger / OpenAPI security scheme documentation
"""

from __future__ import annotations

import os
import secrets
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import api as verimail_api


class TestVerimailAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "api_test.db"
        self._orig_db = verimail_api.DB_PATH
        self._orig_api_key = os.environ.get("VERIMAIL_API_KEY")

        # Ephemeral per-test secret (never hardcoded in source).
        self.test_api_key = secrets.token_urlsafe(24)
        self.auth_headers = {"X-API-Key": self.test_api_key}
        os.environ["VERIMAIL_API_KEY"] = self.test_api_key

        verimail_api.DB_PATH = self.db_path
        self.client_ctx = TestClient(verimail_api.app)
        self.client = self.client_ctx.__enter__()

    def tearDown(self) -> None:
        self.client_ctx.__exit__(None, None, None)
        verimail_api.DB_PATH = self._orig_db
        if self._orig_api_key is None:
            os.environ.pop("VERIMAIL_API_KEY", None)
        else:
            os.environ["VERIMAIL_API_KEY"] = self._orig_api_key
        self._tmp.cleanup()

    def test_01_health_endpoint_is_public(self) -> None:
        # Must succeed WITHOUT X-API-Key header
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["model_loaded"])
        self.assertTrue(data["database_ready"])
        self.assertTrue(data["shap_available"])
        self.assertTrue(data["auth_configured"])
        # Ensure the secret key is never exposed in health response
        self.assertNotIn(self.test_api_key, res.text)

    def test_02_api_key_authentication_enforced(self) -> None:
        sample_payload = {
            "sender": "alerts@chase.com",
            "subject": "Test",
            "body": "Routine transaction alert.",
        }
        protected_calls = [
            ("POST", "/api/analyze", {"json": sample_payload}),
            ("GET", "/api/dashboard", {}),
            ("GET", "/api/history", {}),
            ("GET", "/api/scan/1", {}),
            ("GET", "/api/scan/1/report", {}),
        ]

        # Missing API key -> 401 on every protected route
        for method, path, kwargs in protected_calls:
            res = self.client.request(method, path, **kwargs)
            self.assertEqual(res.status_code, 401, f"Expected 401 without key for {method} {path}")
            self.assertEqual(res.headers.get("www-authenticate"), "ApiKey")

        # Empty/whitespace API key -> 401
        res_empty = self.client.get("/api/dashboard", headers={"X-API-Key": "   "})
        self.assertEqual(res_empty.status_code, 401)

        # Invalid API key -> 401 on every protected route
        bad_headers = {"X-API-Key": "wrong-key-value"}
        for method, path, kwargs in protected_calls:
            res = self.client.request(method, path, headers=bad_headers, **kwargs)
            self.assertEqual(res.status_code, 401, f"Expected 401 with invalid key for {method} {path}")

        # Non-ASCII key must fail safely with 401 when validated directly (no TypeError from compare_digest)
        with self.assertRaises(verimail_api.HTTPException) as ctx:
            verimail_api.require_api_key("cl\u00e9-invalide")
        self.assertEqual(ctx.exception.status_code, 401)

        # Fail closed when VERIMAIL_API_KEY is unset on server -> 503
        os.environ.pop("VERIMAIL_API_KEY", None)
        res_unconf = self.client.get("/api/dashboard", headers=self.auth_headers)
        self.assertEqual(res_unconf.status_code, 503)
        # /api/health remains public and reports auth_configured=False
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertFalse(health.json()["auth_configured"])

    def test_03_analyze_phishing_email_with_shap_and_defanged_urls(self) -> None:
        raw_body = (
            "Dear Customer, Your account will be suspended within 24 hours. "
            "Reply with your 6-digit OTP and ATM PIN or click http://bit.ly/cancel-boa-tx immediately."
        )
        res = self.client.post(
            "/api/analyze",
            headers=self.auth_headers,
            json={
                "sender": "Bank Security <alerts@bankofamer1ca-secure.top>",
                "subject": "URGENT: Unauthorized Debit of $1,890",
                "body": raw_body,
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()

        for key in (
            "scan_id", "classification", "risk_score", "ml_prediction",
            "ml_confidence", "security_findings", "suspicious_urls",
            "shap_explanations", "recommendations",
        ):
            self.assertIn(key, data)

        self.assertEqual(data["classification"], "HIGH RISK")
        self.assertGreaterEqual(data["risk_score"], 65)
        self.assertFalse(data["body_stored"])

        # URLs are defanged and never raw clickable http:// links
        self.assertGreaterEqual(len(data["suspicious_urls"]), 1)
        self.assertIn("hxxp://", data["suspicious_urls"][0]["defanged_url"])

        # SHAP explanation populated and clearly marked
        shap_exp = data["shap_explanations"]
        self.assertTrue(shap_exp["is_shap"])
        self.assertEqual(shap_exp["method"], "SHAP (LinearExplainer)")
        self.assertGreater(len(shap_exp["top_contributions"]), 0)

        # ML confidence kept separate from heuristic risk_score
        self.assertLessEqual(data["ml_confidence"], 1.0)
        self.assertNotEqual(data["ml_confidence"], data["risk_score"])

        # Investigation endpoint returns full structured details WITHOUT raw body
        detail_res = self.client.get(f"/api/scan/{data['scan_id']}", headers=self.auth_headers)
        self.assertEqual(detail_res.status_code, 200)
        detail = detail_res.json()
        self.assertFalse(detail["body_stored"])
        self.assertIsNotNone(detail["details"])
        self.assertNotIn(raw_body, str(detail))

        # Plain-text report download works
        rep_res = self.client.get(f"/api/scan/{data['scan_id']}/report", headers=self.auth_headers)
        self.assertEqual(rep_res.status_code, 200)
        self.assertIn("BANKSHIELD AI", rep_res.text)

    def test_04_analyze_legitimate_email_and_dashboard_history(self) -> None:
        legit = self.client.post(
            "/api/analyze",
            headers=self.auth_headers,
            json={
                "sender": "Bank Alerts <alerts@chase.com>",
                "subject": "Transaction Alert: Debit of $42.50",
                "body": (
                    "Hello, A debit card purchase of $42.50 was made at Whole Foods Market "
                    "using your card ending in 7734. If you recognize this purchase, no action is needed. "
                    "Never share your OTP, password, or ATM PIN."
                ),
            },
        )
        self.assertEqual(legit.status_code, 200)
        self.assertEqual(legit.json()["classification"], "LIKELY GENUINE")

        # Add a phishing scan so dashboard counts reflect both
        phish = self.client.post(
            "/api/analyze",
            headers=self.auth_headers,
            json={
                "sender": "fraud@sbi-alert-support.com",
                "subject": "Share OTP Now",
                "body": "URGENT: Reply with your 6-digit OTP immediately to stop transfer.",
            },
        )
        self.assertEqual(phish.status_code, 200)

        dash = self.client.get("/api/dashboard", headers=self.auth_headers)
        self.assertEqual(dash.status_code, 200)
        stats = dash.json()
        self.assertEqual(stats["total_scans"], 2)
        self.assertEqual(stats["high_risk_count"], 1)
        self.assertEqual(stats["likely_genuine_count"], 1)
        self.assertEqual(stats["suspicious_count"], 0)
        self.assertGreater(stats["average_risk_score"], 0)

        hist = self.client.get("/api/history?limit=10", headers=self.auth_headers)
        self.assertEqual(hist.status_code, 200)
        self.assertEqual(hist.json()["count"], 2)
        self.assertNotIn("body", hist.json()["scans"][0])

        hist_filtered = self.client.get("/api/history?classification=HIGH RISK", headers=self.auth_headers)
        self.assertEqual(hist_filtered.status_code, 200)
        self.assertEqual(hist_filtered.json()["count"], 1)

    def test_05_n8n_extra_fields_accepted(self) -> None:
        res = self.client.post(
            "/api/analyze",
            headers=self.auth_headers,
            json={
                "sender": "alerts@hdfc-verify-now.xyz",
                "subject": "KYC Expired",
                "body": "Update KYC now at http://hdfc-verify-now.xyz/kyc",
                "workflow_id": "n8n-abc-123",  # extra metadata safely ignored
                "message_id": "<123@example.com>",
            },
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn(res.json()["classification"], {"SUSPICIOUS", "HIGH RISK"})

    def test_06_invalid_inputs_and_errors(self) -> None:
        # Empty subject and body -> 422
        empty_res = self.client.post(
            "/api/analyze",
            headers=self.auth_headers,
            json={"sender": "a@b.com", "subject": "", "body": ""},
        )
        self.assertEqual(empty_res.status_code, 422)

        # Wrong type -> 422
        bad_type = self.client.post(
            "/api/analyze",
            headers=self.auth_headers,
            json={"sender": "a@b.com", "subject": 123, "body": "hi"},
        )
        self.assertEqual(bad_type.status_code, 422)

        # Invalid thresholds (high <= suspicious) -> 422
        bad_th = self.client.post(
            "/api/analyze",
            headers=self.auth_headers,
            json={"subject": "Test", "body": "Test email", "suspicious_threshold": 60, "high_risk_threshold": 50},
        )
        self.assertEqual(bad_th.status_code, 422)

        # Invalid classification filter -> 400
        bad_filter = self.client.get("/api/history?classification=UNKNOWN", headers=self.auth_headers)
        self.assertEqual(bad_filter.status_code, 400)

        # Missing scan -> 404
        missing_scan = self.client.get("/api/scan/999999", headers=self.auth_headers)
        self.assertEqual(missing_scan.status_code, 404)

    def test_07_cors_preflight_and_swagger_security_docs(self) -> None:
        # Preflight check MUST succeed WITHOUT X-API-Key and allow X-API-Key header
        pre = self.client.options(
            "/api/analyze",
            headers={
                "Origin": "http://localhost:5500",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type, X-API-Key",
            },
        )
        self.assertEqual(pre.status_code, 200)
        self.assertEqual(pre.headers.get("access-control-allow-origin"), "http://localhost:5500")
        allowed_headers = (pre.headers.get("access-control-allow-headers") or "").lower()
        self.assertIn("x-api-key", allowed_headers)

        # Swagger UI & OpenAPI security scheme documentation
        self.assertEqual(self.client.get("/docs").status_code, 200)
        schema_res = self.client.get("/openapi.json")
        self.assertEqual(schema_res.status_code, 200)
        schema = schema_res.json()

        schemes = schema.get("components", {}).get("securitySchemes", {})
        self.assertIn("APIKeyHeader", schemes)
        self.assertEqual(schemes["APIKeyHeader"]["type"], "apiKey")
        self.assertEqual(schemes["APIKeyHeader"]["in"], "header")
        self.assertEqual(schemes["APIKeyHeader"]["name"], "X-API-Key")

        # Protected routes list security requirement; /api/health does NOT
        self.assertIn("security", schema["paths"]["/api/analyze"]["post"])
        self.assertIn("security", schema["paths"]["/api/dashboard"]["get"])
        self.assertIn("security", schema["paths"]["/api/history"]["get"])
        self.assertIn("security", schema["paths"]["/api/scan/{scan_id}"]["get"])
        self.assertIn("security", schema["paths"]["/api/scan/{scan_id}/report"]["get"])
        self.assertNotIn("security", schema["paths"]["/api/health"]["get"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
