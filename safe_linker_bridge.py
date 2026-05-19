"""
safe_linker_bridge.py
=====================
Bridge module that imports the Safe-Linker-Phishing-Detector's feature extraction
and model logic. Provides URL classification callable from the main email pipeline.
"""

import os
import sys
import re
import joblib
import pandas as pd
import numpy as np

SAFE_LINKER_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "Safe-Linker-Phishing-Detector-main",
    "Safe-Linker-Phishing-Detector-main",
)
if SAFE_LINKER_DIR not in sys.path:
    sys.path.insert(0, SAFE_LINKER_DIR)

from features import extract_features, rule_based_severity  # noqa: E402

MODEL_PATH = os.path.join(SAFE_LINKER_DIR, "voting_model.joblib")
FEATURES_PATH = os.path.join(SAFE_LINKER_DIR, "feature_names.joblib")


def _train_safe_linker_model():
    """
    Trains the Safe-Linker VotingClassifier (RF + XGBoost) on the 650-lakh
    URL dataset and saves the model + feature names.
    """
    from sklearn.ensemble import RandomForestClassifier, VotingClassifier
    from xgboost import XGBClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    base = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base, "archive(650lakh)", "final_dataset_with_all_features_v3.1.csv")

    print("[Safe-Linker] Loading URL dataset for model training ...")
    df = pd.read_csv(csv_path)

    # Binary: 0 = benign, 1/2/3 = malicious
    df["binary_label"] = (df["label"] > 0).astype(int)

    # Balance 50/50
    mal = df[df["binary_label"] == 1]
    ben = df[df["binary_label"] == 0]
    min_count = min(len(mal), len(ben))
    df_bal = pd.concat([
        mal.sample(min_count, random_state=42),
        ben.sample(min_count, random_state=42),
    ]).sample(frac=1, random_state=42).reset_index(drop=True)

    # Use the URL column to extract features via Safe-Linker's extract_features
    print("[Safe-Linker] Extracting features from URLs ...")
    feat_dicts = df_bal["url"].apply(extract_features)
    X_df = pd.DataFrame(feat_dicts.tolist()).fillna(0)
    feature_names = X_df.columns.tolist()
    X = X_df.values
    y = df_bal["binary_label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    print("[Safe-Linker] Training RF + XGBoost VotingClassifier ...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    xgb = XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.1,
        use_label_encoder=False, eval_metric="logloss", verbosity=0,
    )
    voting_clf = VotingClassifier(
        estimators=[("rf", rf), ("xgb", xgb)],
        voting="soft", weights=[1, 1.5],
    )
    voting_clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, voting_clf.predict(X_test))
    print(f"[Safe-Linker] URL model accuracy: {acc*100:.2f}%")

    joblib.dump(voting_clf, MODEL_PATH)
    joblib.dump(feature_names, FEATURES_PATH)
    print(f"[Safe-Linker] Model saved -> {MODEL_PATH}")
    return voting_clf, feature_names


def _load_model():
    """Load the Safe-Linker model; train if missing."""
    if os.path.exists(MODEL_PATH) and os.path.exists(FEATURES_PATH):
        model = joblib.load(MODEL_PATH)
        feature_names = joblib.load(FEATURES_PATH)
    else:
        model, feature_names = _train_safe_linker_model()
    return model, feature_names


# Lazy-loaded globals
_model = None
_feature_names = None


def _ensure_model():
    global _model, _feature_names
    if _model is None:
        _model, _feature_names = _load_model()


def classify_url(url: str) -> dict:
    """
    Classify a single URL using the Safe-Linker model.

    Returns:
        dict with keys: prediction (safe/unsafe), risk_score (0-100),
        reasons (list[str]), features (dict)
    """
    _ensure_model()

    feat_dict = extract_features(url)
    if not feat_dict:
        return {
            "url": url,
            "prediction": "unknown",
            "risk_score": 50.0,
            "reasons": ["Could not parse URL"],
            "features": {},
        }

    # Ensure column order matches training
    for col in _feature_names:
        if col not in feat_dict:
            feat_dict[col] = 0
    df_input = pd.DataFrame([feat_dict], columns=_feature_names).fillna(0)

    ml_prob = _model.predict_proba(df_input.values)[0][1]  # prob of malicious

    # Rule-based severity
    rule_score, rule_reasons = rule_based_severity(feat_dict)

    # Hybrid score: 60% ML + 40% rule-based
    hybrid = 0.6 * ml_prob + 0.4 * rule_score
    risk_pct = min(hybrid * 100, 100.0)

    prediction = "unsafe" if risk_pct > 50 else "safe"

    return {
        "url": url,
        "prediction": prediction,
        "risk_score": round(risk_pct, 1),
        "reasons": rule_reasons if rule_reasons else ["No rule-based risks detected"],
        "features": feat_dict,
    }


# Regex to find URLs in free text
_URL_RE = re.compile(r"https?://[^\s<>\"']+|www\.[^\s<>\"']+", re.IGNORECASE)


def classify_urls_in_email(email_text: str) -> list:
    """
    Extract all URLs from an email body and classify each one.

    Returns:
        list of dicts (one per URL found), each from classify_url().
    """
    urls = list(set(_URL_RE.findall(email_text)))
    if not urls:
        return []
    return [classify_url(u) for u in urls]


def get_url_feature_for_email(email_text: str) -> float:
    """
    Returns a single aggregate URL risk score (0-1) for use in the
    main email feature vector. 0 = all safe / no URLs, 1 = all unsafe.
    """
    results = classify_urls_in_email(email_text)
    if not results:
        return 0.0
    return np.mean([r["risk_score"] / 100.0 for r in results])
