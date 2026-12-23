"""
Model training, evaluation, and inference for BankShield AI.

Owner: Member 1 (Machine Learning Engineer)
Model: TF-IDF Vectorizer + Logistic Regression saved with Joblib.
Dataset Note: The default dataset (data/emails.csv) is clearly labeled
SYNTHETIC DEMONSTRATION DATA intended for hackathon prototyping and education.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessing import clean_text, combine_email_fields

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "emails.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "email_detector.pkl"

LABEL_NAMES = {0: "Legitimate", 1: "Phishing"}


def load_dataset(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load and validate the labelled email dataset."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(path)
    required_cols = {"subject", "body", "label"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df = df.copy()
    df["subject"] = df["subject"].fillna("").astype(str)
    df["body"] = df["body"].fillna("").astype(str)
    df["label"] = df["label"].astype(int)
    df["combined_text"] = [
        combine_email_fields(s, b) for s, b in zip(df["subject"], df["body"])
    ]
    df["cleaned_text"] = [clean_text(t) for t in df["combined_text"]]
    df = df[df["cleaned_text"].str.len() > 0].reset_index(drop=True)

    if df["label"].nunique() < 2:
        raise ValueError("Dataset must contain both legitimate (0) and phishing (1) labels.")
    return df


def train_and_evaluate(
    csv_path: str | Path = DEFAULT_DATA_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train TF-IDF + Logistic Regression model, evaluate on held-out split, and save bundle."""
    df = load_dataset(csv_path)

    X = df["cleaned_text"].to_numpy()
    y = df["label"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=3000,
        sublinear_tf=True,
        stop_words="english",
    )
    classifier = LogisticRegression(
        C=2.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=random_state,
    )
    pipeline = Pipeline([
        ("tfidf", vectorizer),
        ("clf", classifier),
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Legitimate", "Phishing"],
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "total_samples": int(len(df)),
        "class_distribution": {
            "Legitimate": int((y == 0).sum()),
            "Phishing": int((y == 1).sum()),
        },
        "test_split_ratio": float(test_size),
    }

    is_synthetic = True
    if "source" in df.columns:
        sources = set(df["source"].dropna().astype(str).str.lower())
        is_synthetic = any("synthetic" in s or "demo" in s for s in sources)

    # Save a compact background matrix sample for SHAP LinearExplainer.
    rng = np.random.default_rng(random_state)
    sample_count = min(60, len(X_train))
    bg_indices = rng.choice(len(X_train), size=sample_count, replace=False)
    background_texts = [str(X_train[i]) for i in bg_indices]

    # Top global coefficients for model transparency page.
    feature_names = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[0]
    top_phishing_idx = np.argsort(coefs)[-15:][::-1]
    top_legit_idx = np.argsort(coefs)[:15]
    top_features = {
        "phishing": [
            {"feature": str(feature_names[i]), "weight": float(coefs[i])}
            for i in top_phishing_idx
        ],
        "legitimate": [
            {"feature": str(feature_names[i]), "weight": float(coefs[i])}
            for i in top_legit_idx
        ],
    }

    bundle: dict[str, Any] = {
        "pipeline": pipeline,
        "vectorizer": vectorizer,
        "classifier": classifier,
        "feature_names": feature_names.tolist(),
        "metrics": metrics,
        "label_names": LABEL_NAMES,
        "top_features": top_features,
        "background_texts": background_texts,
        "model_type": "TF-IDF (1,2-grams) + Logistic Regression",
        "dataset_info": {
            "path": str(Path(csv_path).name),
            "is_synthetic": is_synthetic,
            "total_samples": int(len(df)),
            "note": (
                "SYNTHETIC DEMONSTRATION DATA created for hackathon prototyping. "
                "Metrics reflect performance on a held-out split of this demo dataset "
                "and do not guarantee real-world fraud detection accuracy."
            ),
        },
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }

    out_path = Path(model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    return bundle


def load_model_bundle(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load a previously trained BankShield AI model bundle."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `python -m src.train_model` first."
        )
    return joblib.load(path)


def predict_email(
    subject: str,
    body: str,
    model_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Predict whether an email is Legitimate (0) or Phishing (1)."""
    bundle = model_bundle if model_bundle is not None else load_model_bundle()
    combined = combine_email_fields(subject, body)
    cleaned = clean_text(combined)

    if not cleaned:
        return {
            "label": 0,
            "label_name": "Insufficient Text",
            "phishing_probability": 0.0,
            "legitimate_probability": 0.0,
            "confidence": 0.0,
            "cleaned_text": "",
            "vector_nonzero": 0,
        }

    vectorizer = bundle["vectorizer"]
    classifier = bundle["classifier"]
    X_vec = vectorizer.transform([cleaned])
    probs = classifier.predict_proba(X_vec)[0]
    legit_prob = float(probs[0])
    phish_prob = float(probs[1])
    pred_label = int(phish_prob >= 0.5)
    confidence = phish_prob if pred_label == 1 else legit_prob

    return {
        "label": pred_label,
        "label_name": bundle["label_names"][pred_label],
        "phishing_probability": phish_prob,
        "legitimate_probability": legit_prob,
        "confidence": float(confidence),
        "cleaned_text": cleaned,
        "vector_nonzero": int(X_vec.nnz),
    }


if __name__ == "__main__":
    result = train_and_evaluate()
    m = result["metrics"]
    print("=" * 60)
    print("BankShield AI - Model Training Complete")
    print("=" * 60)
    print(f"Dataset note : {result['dataset_info']['note']}")
    print(f"Samples      : {m['total_samples']} (train={m['train_size']}, test={m['test_size']})")
    print(f"Classes      : {m['class_distribution']}")
    print(f"Accuracy     : {m['accuracy']:.4f}")
    print(f"Precision    : {m['precision']:.4f}")
    print(f"Recall       : {m['recall']:.4f}")
    print(f"F1-Score     : {m['f1']:.4f}")
    print(f"Saved model  : {DEFAULT_MODEL_PATH}")
