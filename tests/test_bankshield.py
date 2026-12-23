"""
Comprehensive test suite for BankShield AI.

Tests all 7 required scenarios independently and end-to-end:
1. Legitimate-looking bank transaction email
2. Fake bank transaction email
3. Email requesting OTP (plus legitimate OTP notice with negation)
4. Email containing suspicious URL
5. Email from an impersonating domain
6. Email without sender information
7. Invalid email file (.eml)
Also validates ML metrics, SHAP/fallback explainability, SQLite privacy, and reports.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.database import clear_history, get_dashboard_stats, get_recent_scans, init_db, save_scan
from src.email_analyzer import analyze_email, parse_eml_bytes
from src.explainability import (
    build_security_explanations,
    explain_ml_prediction,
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
from src.train_model import load_model_bundle, predict_email
from src.url_analyzer import analyze_urls


class TestBankShieldAI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_model_bundle()

    def _run_pipeline(self, subject: str, sender: str, body: str, body_html: str = "") -> dict:
        ml_res = predict_email(subject, body, model_bundle=self.bundle)
        sec_res = analyze_email(subject=subject, sender=sender, body=body, body_html=body_html)
        risk_res = assess_risk(ml_res, sec_res, config=RiskConfig())
        ml_exp = explain_ml_prediction(subject, body, model_bundle=self.bundle)
        return {"ml": ml_res, "sec": sec_res, "risk": risk_res, "exp": ml_exp}

    def test_01_legitimate_bank_transaction_email(self) -> None:
        out = self._run_pipeline(
            subject="Transaction Alert: Debit of $42.50",
            sender="Bank Alerts <alerts@chase.com>",
            body=(
                "Hello, A debit card purchase of $42.50 was made at Whole Foods Market "
                "using your card ending in 7734. If you recognize this purchase, no action "
                "is required. Otherwise call the number printed on the back of your card."
            ),
        )
        self.assertEqual(out["risk"]["classification"], CLASS_GENUINE)
        self.assertLess(out["risk"]["risk_score"], 35)
        self.assertIn("NOT a guarantee", " ".join(out["risk"]["recommendations"]))

    def test_02_fake_bank_transaction_email(self) -> None:
        out = self._run_pipeline(
            subject="URGENT: Unauthorized Debit of $1,890 - Action Required",
            sender="Bank Security <alerts@bankofamer1ca-secure.top>",
            body=(
                "Dear Customer, Your account will be suspended within 24 hours due to an "
                "unauthorized debit of $1,890. Click here immediately and enter your password "
                "and ATM PIN to cancel: http://bit.ly/cancel-boa-tx"
            ),
        )
        self.assertEqual(out["risk"]["classification"], CLASS_HIGH_RISK)
        self.assertGreaterEqual(out["risk"]["risk_score"], 65)
        self.assertTrue(out["sec"]["content"]["indicators"]["urgent_language"]["detected"])
        self.assertTrue(out["sec"]["content"]["indicators"]["pin_cvv_request"]["detected"])

    def test_03_otp_request_and_legitimate_otp_notice(self) -> None:
        phish = self._run_pipeline(
            subject="Share OTP to Cancel Fraudulent Transfer",
            sender="fraud-desk@sbi-alert-support.com",
            body="URGENT: Reply to this email immediately with the 6-digit OTP sent to your phone to cancel the transfer.",
        )
        self.assertTrue(phish["sec"]["content"]["indicators"]["otp_request"]["detected"])
        self.assertEqual(phish["risk"]["classification"], CLASS_HIGH_RISK)

        legit = self._run_pipeline(
            subject="One-Time Password for Online Banking Login",
            sender="noreply@citibank.com",
            body=(
                "Your OTP for signing in to Citibank Online is 492817. "
                "Security reminder: Citibank will never ask you to share your OTP, password, or ATM PIN."
            ),
        )
        self.assertFalse(legit["sec"]["content"]["indicators"]["otp_request"]["detected"])
        self.assertTrue(legit["sec"]["content"]["has_security_disclaimer"])
        self.assertEqual(legit["risk"]["classification"], CLASS_GENUINE)

    def test_04_suspicious_url_detection(self) -> None:
        url_res = analyze_urls(
            "Verify now at http://185.220.101.4/citi-unlock or http://tinyurl.com/reset-pin",
            html='<a href="http://evil-site.xyz/login">https://www.chase.com/verify</a>',
        )
        self.assertEqual(url_res["url_count"], 3)
        self.assertGreaterEqual(url_res["high_risk_count"], 2)
        self.assertEqual(len(url_res["anchor_mismatches"]), 1)

    def test_05_impersonating_sender_domain(self) -> None:
        out = self._run_pipeline(
            subject="Important Account Security Notice",
            sender="HDFC Bank Security <alerts@hdfc-verify-now.xyz>",
            body="Dear Customer, please review your recent account status inside our portal.",
        )
        titles = [f["title"] for f in out["sec"]["sender"]["findings"]]
        self.assertTrue(any("Impersonation" in t or "Mismatch" in t or "Suspicious Sender Domain" in t for t in titles))
        self.assertIn(out["risk"]["classification"], {CLASS_SUSPICIOUS, CLASS_HIGH_RISK})

    def test_06_missing_sender_information(self) -> None:
        out = self._run_pipeline(
            subject="Monthly Account Statement Ready",
            sender="",
            body="Your monthly account statement is available inside your official online banking app.",
        )
        self.assertFalse(out["sec"]["sender"]["has_sender"])
        titles = [f["title"] for f in out["sec"]["sender"]["findings"]]
        self.assertIn("Missing Sender Information", titles)

    def test_07_invalid_eml_file_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_eml_bytes(b"")
        with self.assertRaises(ValueError):
            parse_eml_bytes(b"\x89PNG\r\n\x1a\nfakeimage")
        with self.assertRaises(ValueError):
            parse_eml_bytes(b"Just random plain text without any email headers at all.")

    def test_08_valid_eml_parsing(self) -> None:
        raw = (
            b"From: Bank Alerts <alerts@chase.com>\r\n"
            b"To: user@example.com\r\n"
            b"Subject: Debit Alert\r\n"
            b"Content-Type: text/plain; charset=utf-8\r\n\r\n"
            b"A debit of $20.00 occurred on your card ending in 1234."
        )
        parsed = parse_eml_bytes(raw)
        self.assertEqual(parsed["subject"], "Debit Alert")
        self.assertIn("chase.com", parsed["sender"])
        self.assertIn("$20.00", parsed["body_text"])

    def test_09_model_metrics_and_explainability(self) -> None:
        m = self.bundle["metrics"]
        for key in ("accuracy", "precision", "recall", "f1"):
            self.assertGreaterEqual(m[key], 0.0)
            self.assertLessEqual(m[key], 1.0)
        self.assertTrue(self.bundle["dataset_info"]["is_synthetic"])

        exp = explain_ml_prediction(
            "URGENT: Verify OTP",
            "Click immediately to verify your password and OTP before account suspended.",
            model_bundle=self.bundle,
        )
        self.assertTrue(len(exp["top_contributions"]) > 0)
        self.assertIn("method", exp)
        print(f"[INFO] Active XAI Method: {exp['method']} (is_shap={exp['is_shap']})")

        # Verify HTML escaping prevents XSS
        safe_html = render_highlighted_html("<script>alert(1)</script> urgent otp", [{"phrase": "urgent", "source": "Rule", "reason": "Urgent", "severity": "high"}])
        self.assertNotIn("<script>", safe_html)
        self.assertIn("&lt;script&gt;", safe_html)

    def test_10_sqlite_privacy_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            init_db(db_path)
            save_scan("Test Subj", "a@b.com", CLASS_HIGH_RISK, 85, "Phishing", 0.94, db_path=db_path)
            save_scan("Normal Subj", "alerts@chase.com", CLASS_GENUINE, 10, "Legitimate", 0.91, db_path=db_path)

            scans = get_recent_scans(db_path=db_path)
            self.assertEqual(len(scans), 2)
            # Ensure no full email body column exists
            self.assertNotIn("body", scans[0])

            stats = get_dashboard_stats(db_path=db_path)
            self.assertEqual(stats["total"], 2)
            self.assertEqual(stats["high_risk"], 1)
            self.assertEqual(stats["likely_genuine"], 1)

            deleted = clear_history(db_path=db_path)
            self.assertEqual(deleted, 2)
            self.assertEqual(get_dashboard_stats(db_path=db_path)["total"], 0)

        out = self._run_pipeline("Urgent OTP", "x@bad.xyz", "Send your OTP immediately http://bad.xyz/otp")
        txt = build_report_text("Urgent OTP", "x@bad.xyz", out["risk"], out["exp"], out["sec"])
        js = build_report_json("Urgent OTP", "x@bad.xyz", out["risk"], out["exp"], out["sec"])
        self.assertIn("BANKSHIELD AI", txt)
        self.assertIn("SECURITY RECOMMENDATIONS", txt)
        parsed_json = json.loads(js)
        self.assertEqual(parsed_json["application"], "BankShield AI")
        # Confirm separate rule explanations tagged Non-SHAP
        cards = build_security_explanations(out["sec"])
        self.assertTrue(all("Non-SHAP" in c["label_type"] for c in cards))


if __name__ == "__main__":
    unittest.main(verbosity=2)
