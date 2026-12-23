# BankShield AI — Explainable Detection of Fake Bank Transaction Emails

BankShield AI is an explainable cybersecurity prototype built with **Python**, **Streamlit**, **Scikit-learn** (`TF-IDF + Logistic Regression`), **SHAP**, **BeautifulSoup**, and **SQLite**.

It inspects bank transaction emails (pasted text or uploaded `.eml` files), classifies them into **`LIKELY GENUINE`**, **`SUSPICIOUS`**, or **`HIGH RISK`**, and clearly explains **why** an email was flagged — separating **ML/SHAP feature explanations** from **evidence-based security rule findings**.

> **Important Disclaimer:** BankShield AI provides probabilistic and heuristic risk indicators only. It **cannot guarantee fraud detection** and **never claims an email is genuine based solely on its text or sender address**. Always verify unexpected financial alerts through your bank's official app, website, or phone number printed on your card.

---

## Dataset Transparency

- `data/emails.csv` is **synthetic demonstration data** created specifically for hackathon prototyping and educational evaluation (`140` labelled samples: `70` legitimate, `70` phishing).
- All displayed evaluation metrics (Accuracy, Precision, Recall, F1-score, Confusion Matrix) are computed strictly on a held-out stratified test split of this dataset — nothing is fabricated.
- Because the dataset is synthetic and modest in size, production deployments should retrain on validated, real-world, privacy-sanitized phishing corpora.

---

## Project Structure

```text
BankShield-AI/
├── app.py                   # Streamlit dashboard & UI (Member 3)
├── requirements.txt         # Python dependencies
├── README.md                # Setup, architecture & team guide (Member 4)
├── data/
│   ├── emails.csv           # Synthetic labelled demonstration dataset (Member 1)
│   └── scan_history.db      # SQLite scan metadata (auto-created, no email bodies)
├── models/
│   └── email_detector.pkl   # Saved TF-IDF + Logistic Regression bundle (Member 1)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py     # HTML stripping & text normalization (Member 1)
│   ├── train_model.py       # Training, evaluation, Joblib export & predict (Member 1)
│   ├── url_analyzer.py      # Static URL parser & spoof checks (Member 2)
│   ├── email_analyzer.py    # .eml parsing, sender & phishing indicator checks (Member 2)
│   ├── risk_engine.py       # Configurable heuristic risk score & reports (Member 2)
│   ├── explainability.py    # SHAP LinearExplainer + fallback & summaries (Member 4)
│   └── database.py          # Privacy-first SQLite history store (Member 4)
└── assets/
    └── style.css            # Enterprise dark cybersecurity theme (Member 3)
```

---

## Team Development & Module Interfaces

| Member | Role | Files Owned | Key Functions |
| :--- | :--- | :--- | :--- |
| **Member 1** | ML Engineer | `data/emails.csv`, `src/preprocessing.py`, `src/train_model.py`, `models/email_detector.pkl` | `clean_text()`, `combine_email_fields()`, `train_and_evaluate()`, `load_model_bundle()`, `predict_email()` |
| **Member 2** | Backend & Security | `src/email_analyzer.py`, `src/url_analyzer.py`, `src/risk_engine.py` | `parse_eml_bytes()`, `analyze_sender()`, `analyze_urls()`, `analyze_content_indicators()`, `analyze_email()`, `assess_risk()`, `build_report_text()`, `build_report_json()` |
| **Member 3** | Frontend Engineer | `app.py`, `assets/style.css` | Streamlit UI, dashboard KPIs, email scanner, charts, badges, report download |
| **Member 4** | XAI & Integration | `src/explainability.py`, `src/database.py`, `README.md` | `explain_ml_prediction()`, `build_security_explanations()`, `render_highlighted_html()`, `init_db()`, `save_scan()`, `get_recent_scans()`, `get_dashboard_stats()`, `clear_history()` |

---

## Setup Instructions

### 1. Navigate to the project folder
```bash
cd BankShield-AI
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the ML model (generates `models/email_detector.pkl`)
```bash
python -m src.train_model
```

### 4. Launch the Streamlit web app
```bash
streamlit run app.py
```

---

## Privacy & Safety Guarantees

- **No Automatic URL Visiting:** `src/url_analyzer.py` analyzes URLs purely as strings. It never opens, fetches, or resolves suspicious links.
- **Safe `.eml` Parsing:** Uploaded `.eml` files are parsed strictly as untrusted RFC822 data using Python's standard `email` library. Attachments are listed by metadata only and never executed.
- **No Full Email Body Persistence:** `src/database.py` stores only `subject`, `sender`, `classification`, `risk_score`, `ml_prediction`, `ml_confidence`, and `timestamp` in SQLite.
- **Honest Explainability:** SHAP (`LinearExplainer`) explains **only** the TF-IDF + Logistic Regression model. If SHAP cannot run, a transparent `coef × tfidf` fallback is used and explicitly labeled. Rule-based security checks are always presented separately as **Evidence-Based Security Rules**.

---

## Testing Scenarios Covered

1. Legitimate-looking bank transaction email
2. Fake bank transaction email with urgent debit threat
3. Email requesting OTP (plus legitimate OTP notice saying *"Never share your OTP"*)
4. Email containing suspicious / shortened / raw-IP URL
5. Email from an impersonating or lookalike domain
6. Email without sender information
7. Invalid / corrupted / binary email file upload

Run the automated test suite from `BankShield-AI/`:
```bash
python tests/test_bankshield.py
```
