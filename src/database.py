"""
SQLite scan history storage for BankShield AI.

Owner: Member 4 (XAI and Integration Engineer)
Privacy Principle: Stores metadata and results only (subject, sender,
classification, risk score, ML prediction/confidence, timestamp).
Does NOT permanently store complete email bodies by default.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "scan_history.db"


@contextmanager
def _connect(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create the scan_history table if it does not already exist.

    Also performs a safe, backwards-compatible migration to add `details_json`
    for structured investigation metadata (without storing full email bodies).
    """
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                sender TEXT NOT NULL,
                classification TEXT NOT NULL,
                risk_score INTEGER NOT NULL,
                ml_prediction TEXT DEFAULT '',
                ml_confidence REAL DEFAULT 0.0,
                timestamp TEXT NOT NULL,
                details_json TEXT DEFAULT ''
            )
            """
        )
        # Backwards-compatible migration for pre-existing databases.
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(scan_history)").fetchall()
        }
        if "details_json" not in cols:
            conn.execute("ALTER TABLE scan_history ADD COLUMN details_json TEXT DEFAULT ''")
        conn.commit()


def save_scan(
    subject: str,
    sender: str,
    classification: str,
    risk_score: int,
    ml_prediction: str = "",
    ml_confidence: float | None = None,
    details: dict[str, Any] | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Persist a scan summary record without storing the full email body."""
    init_db(db_path)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    clean_subject = (subject or "(No subject)").strip()[:200]
    clean_sender = (sender or "(No sender)").strip()[:200]
    conf = float(ml_confidence) if ml_confidence is not None else 0.0
    details_json = json.dumps(details) if details is not None else ""

    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO scan_history
                (subject, sender, classification, risk_score, ml_prediction, ml_confidence, timestamp, details_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clean_subject,
                clean_sender,
                str(classification),
                int(max(0, min(100, risk_score))),
                str(ml_prediction),
                conf,
                ts,
                details_json,
            ),
        )
        conn.commit()
        return int(cur.lastrowid or 0)


def get_scan_by_id(
    scan_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Retrieve a single scan record including its structured analysis details."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, subject, sender, classification, risk_score,
                   ml_prediction, ml_confidence, timestamp, details_json
            FROM scan_history
            WHERE id = ?
            """,
            (int(scan_id),),
        ).fetchone()

    if row is None:
        return None

    record = dict(row)
    raw_details = record.pop("details_json", "") or ""
    if raw_details:
        try:
            record["details"] = json.loads(raw_details)
        except json.JSONDecodeError:
            record["details"] = None
    else:
        record["details"] = None
    return record


def get_recent_scans(
    limit: int = 50,
    classification_filter: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return recent scan metadata ordered newest first."""
    init_db(db_path)
    with _connect(db_path) as conn:
        if classification_filter and classification_filter != "ALL":
            rows = conn.execute(
                """
                SELECT id, subject, sender, classification, risk_score,
                       ml_prediction, ml_confidence, timestamp
                FROM scan_history
                WHERE classification = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (classification_filter, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, subject, sender, classification, risk_score,
                       ml_prediction, ml_confidence, timestamp
                FROM scan_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
    return [dict(r) for r in rows]


def get_dashboard_stats(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Compute aggregate scan metrics for the BankShield AI dashboard."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN classification = 'HIGH RISK' THEN 1 ELSE 0 END) AS high_risk,
                SUM(CASE WHEN classification = 'SUSPICIOUS' THEN 1 ELSE 0 END) AS suspicious,
                SUM(CASE WHEN classification = 'LIKELY GENUINE' THEN 1 ELSE 0 END) AS likely_genuine,
                AVG(risk_score) AS avg_risk_score
            FROM scan_history
            """
        ).fetchone()

    total = int(row["total"] or 0)
    return {
        "total": total,
        "high_risk": int(row["high_risk"] or 0),
        "suspicious": int(row["suspicious"] or 0),
        "likely_genuine": int(row["likely_genuine"] or 0),
        "avg_risk_score": round(float(row["avg_risk_score"] or 0.0), 1),
    }


def clear_history(db_path: Path | str = DEFAULT_DB_PATH) -> int:
    """Delete all stored scan history entries and return count deleted."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM scan_history")
        conn.commit()
        return int(cur.rowcount or 0)
