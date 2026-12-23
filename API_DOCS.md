# VERIMAIL API Documentation

FastAPI backend connecting **Siva's HTML/CSS/JavaScript frontend** and **Rishi's n8n workflows** to the existing **BankShield AI** ML, SHAP, security analysis, and SQLite modules.

---

## Authentication (`X-API-Key`)

All `/api/*` endpoints **except `GET /api/health`** require API-key authentication using the **`X-API-Key`** HTTP header.

- The expected key is read from the server environment variable **`VERIMAIL_API_KEY`**.
- Keys are validated in constant time using `secrets.compare_digest()`.
- Missing or invalid keys return **`401 Unauthorized`**.
- If `VERIMAIL_API_KEY` is not set on the server, protected endpoints fail closed with **`503 Service Unavailable`**.
- Never commit or hardcode real API keys in source code or public frontend repos.

### Local Setup (PowerShell)
```powershell
cd BankShield-AI
$env:VERIMAIL_API_KEY = "replace-with-a-strong-random-secret"
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

### Local Setup (bash / macOS / Linux)
```bash
cd BankShield-AI
export VERIMAIL_API_KEY="replace-with-a-strong-random-secret"
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

Generate a strong key anytime with Python:
```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

### Testing in Swagger UI (`/docs`)
1. Open `http://localhost:8000/docs`.
2. Click the **Authorize 🔒** button (top right).
3. Enter your `VERIMAIL_API_KEY` value under **`APIKeyHeader (X-API-Key)`**.
4. Click **Authorize** → **Close**, then test any protected endpoint.

---

## Running the Backend

- **Base URL:** `http://localhost:8000`
- **Interactive Swagger UI:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`

The existing Streamlit UI (`streamlit run app.py`) continues to work independently and shares the same SQLite database (`data/scan_history.db`).

---

## Endpoints Summary

| Method | Endpoint | Auth | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | **Public** | Backend availability, model readiness, SHAP, DB & `auth_configured` status |
| `POST` | `/api/analyze` | `X-API-Key` | Analyze an email (`sender`, `subject`, `body`), store structured results, return full XAI verdict |
| `GET` | `/api/dashboard` | `X-API-Key` | Live SQLite KPI stats (`total_scans`, counts by risk, `average_risk_score`) |
| `GET` | `/api/history` | `X-API-Key` | Recent scan metadata (`?limit=50&classification=HIGH RISK`) |
| `GET` | `/api/scan/{scan_id}` | `X-API-Key` | Complete structured investigation details for one scan (`body_stored: false`) |
| `GET` | `/api/scan/{scan_id}/report` | `X-API-Key` | Download plain-text report for a scan |

---

## 1. JavaScript `fetch()` Examples (for Siva)

CORS is pre-configured for `http://localhost:*` and `http://127.0.0.1:*` development servers and explicitly permits the `X-API-Key` header in preflight `OPTIONS` requests (override origins with `VERIMAIL_CORS_ORIGINS="https://your-site.com"` if needed).

> **Security Tip:** During local hackathon demos you can pass the key via a prompt/config input in your dev client. For a public production site, proxy API calls through a lightweight server-side backend/serverless function so secrets are never exposed in client-side browser bundles.

```javascript
const API_BASE = "http://localhost:8000";
const API_HEADERS = (apiKey) => ({
  "Content-Type": "application/json",
  "X-API-Key": apiKey,
});

// Analyze an Email (POST /api/analyze)
async function analyzeEmail({ sender, subject, body }, apiKey) {
  const res = await fetch(`${API_BASE}/api/analyze`, {
    method: "POST",
    headers: API_HEADERS(apiKey),
    body: JSON.stringify({ sender, subject, body }),
  });

  if (res.status === 401) {
    throw new Error("Unauthorized: missing or invalid X-API-Key.");
  }
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || `Request failed (${res.status})`);
  }
  return await res.json();
}

// Load Dashboard KPIs (GET /api/dashboard)
async function getDashboard(apiKey) {
  const res = await fetch(`${API_BASE}/api/dashboard`, {
    headers: { "X-API-Key": apiKey },
  });
  return await res.json();
}

// Load Scan History (GET /api/history)
async function getHistory(apiKey, limit = 25) {
  const res = await fetch(`${API_BASE}/api/history?limit=${limit}`, {
    headers: { "X-API-Key": apiKey },
  });
  return await res.json();
}

// Investigate a Scan (GET /api/scan/{scan_id})
async function getScanDetails(scanId, apiKey) {
  const res = await fetch(`${API_BASE}/api/scan/${scanId}`, {
    headers: { "X-API-Key": apiKey },
  });
  return await res.json();
}
```

### `POST /api/analyze` Response Keys
- `scan_id`, `timestamp`, `subject`, `sender`
- `classification` (`"LIKELY GENUINE"` | `"SUSPICIOUS"` | `"HIGH RISK"`)
- `risk_score` (`0`–`100` heuristic score)
- `ml_prediction` (`"Legitimate"` | `"Phishing"`)
- `ml_confidence` (`0.0`–`1.0`, **kept separate** from `risk_score`)
- `ml_phishing_probability`, `ml_legitimate_probability`
- `summary`, `score_breakdown`, `thresholds`
- `security_findings` (non-SHAP evidence-based rule cards)
- `content_indicators` (6 phishing indicator flags)
- `suspicious_urls` (**defanged** URLs — never visited)
- `anchor_mismatches`, `suspicious_phrases`
- `shap_explanations` (`method`, `is_shap`, `phishing_drivers`, `legitimate_drivers`, `top_contributions`)
- `recommendations`, `disclaimer`, `body_stored: false`

---

## 2. n8n HTTP Request Node Setup (for Rishi)

1. Add an **HTTP Request** node after your Gmail / IMAP Email Trigger node.
2. Configure:
   - **Method:** `POST`
   - **URL:** `https://<your-deployed-url>/api/analyze` (or `http://localhost:8000/api/analyze` / `http://host.docker.internal:8000/api/analyze`)
   - **Authentication:** `Generic Credential Type` → `Header Auth` *(recommended — keeps secret out of workflow JSON)*, OR add a Header directly:
     - **Name:** `X-API-Key`
     - **Value:** `<your VERIMAIL_API_KEY>`
   - **Send Body:** `ON`
   - **Body Content Type:** `JSON`
   - **Specify Body:** `Using JSON`
   ```json
   {
     "sender": "{{ $json.from.text || $json.from }}",
     "subject": "{{ $json.subject }}",
     "body": "{{ $json.text || $json.snippet }}"
   }
   ```
3. Extra fields sent by n8n are safely ignored (`extra="ignore"`), and `body_html` / `reply_to` / `return_path` are accepted optionally.
4. Route alerts using an **IF** node checking:
   - `{{ $json.classification }}` equals `HIGH RISK` or `SUSPICIOUS`
   - Or `{{ $json.risk_score }}` `>= 65`

---

## Security & Privacy Notes

- **API-key protected:** All non-health endpoints validate `X-API-Key` via `secrets.compare_digest()` against `VERIMAIL_API_KEY`.
- **Never visits URLs:** All URL analysis is static; returned URLs are defanged (`hxxp://`, `[.]`).
- **No raw email body persistence:** SQLite stores structured investigation metadata (`details_json`) and **excludes** the raw full email body (`body_stored: false`).
- **Honest separation:** `ml_confidence` is separate from `risk_score`, and `shap_explanations` explains **only** the ML model while `security_findings` lists rule-based evidence.
- **No guaranteed detection:** Even `LIKELY GENUINE` results carry an explicit verification disclaimer.
