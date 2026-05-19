"""
data_loader.py
==============
Centralized data pipeline that merges the three heterogeneous datasets,
extracts features, and produces a perfectly balanced (50/50) unified dataset
for training the email phishing detector.
"""

import os
import re
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import issparse, hstack as sp_hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# URGENCY / PHISHING INDICATORS
# ---------------------------------------------------------------------------
URGENCY_KEYWORDS = [
    "urgent", "immediately", "action required", "act now",
    "suspended", "verify", "update your",
    "click here", "limited time", "winner",
    "password", "credentials", "login",
    "unauthorized", "locked", "restricted",
    "your account has been", "your account will be",
    "click below", "click the link", "reset your password",
]


def _count_urgency(text: str) -> int:
    """Count how many urgency/phishing keywords appear in the text."""
    text_lower = text.lower()
    return sum(1 for kw in URGENCY_KEYWORDS if kw in text_lower)


def _has_urgency(text: str) -> int:
    return 1 if _count_urgency(text) > 0 else 0


def _uppercase_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if c.isupper()) / len(letters)


def _count_urls(text: str) -> int:
    return len(re.findall(r"https?://[^\s]+|www\.[^\s]+", text, re.I))


def _has_at_symbol(text: str) -> int:
    return 1 if "@" in text else 0


def _has_ip_address(text: str) -> int:
    return 1 if re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", text) else 0


# ---------------------------------------------------------------------------
# DATASET 1: 10K Text Dataset -> NLP + Content Features
# ---------------------------------------------------------------------------

def _load_10k():
    """Load the 10K text dataset and extract TF-IDF + content features."""
    path = os.path.join(BASE_DIR, "archive(10k)", "phishing_legit_dataset_KD_10000.csv")
    print("[data_loader] Loading 10K text dataset ...")
    df = pd.read_csv(path)
    df["label"] = df["label"].astype(int)  # already 0/1
    return df


def _extract_text_features(texts: pd.Series):
    """Extract TF-IDF + hand-crafted content features from raw email texts."""
    # TF-IDF (unigrams + bigrams, capped at 5000 features)
    tfidf = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        stop_words="english",
        strip_accents="unicode",
        min_df=10,
        dtype=np.float32,
    )
    X_tfidf = tfidf.fit_transform(texts.fillna(""))
    tfidf_names = [f"tfidf_{n}" for n in tfidf.get_feature_names_out()]

    # Hand-crafted content features
    content = pd.DataFrame({
        "urgency_keyword_count": texts.apply(_count_urgency),
        "has_urgency": texts.apply(_has_urgency),
        "uppercase_ratio": texts.apply(_uppercase_ratio),
        "url_count": texts.apply(_count_urls),
        "has_at_symbol": texts.apply(_has_at_symbol),
        "has_ip_address": texts.apply(_has_ip_address),
        "text_length": texts.str.len().fillna(0).astype(int),
    })

    content_names = content.columns.tolist()
    X_content = csr_matrix(content.values.astype(np.float32))

    X_combined = sp_hstack([X_tfidf, X_content])
    all_names = tfidf_names + content_names

    return X_combined, all_names, tfidf


# ---------------------------------------------------------------------------
# DATASET 2: 1-Lakh Metadata Dataset -> Header / Auth Features
# ---------------------------------------------------------------------------

def _load_1lakh():
    """Load the 100K email metadata dataset and extract header features."""
    path = os.path.join(BASE_DIR, "archive(1lakh)", "email_dataset_100k.csv")
    print("[data_loader] Loading 1-lakh metadata dataset ...")
    df = pd.read_csv(path)
    df["label"] = df["label"].astype(int)  # already 0/1
    return df


def _extract_metadata_features(df: pd.DataFrame):
    """Extract metadata/header features from the 1-lakh dataset."""

    feats = pd.DataFrame()

    # SPF / DKIM / DMARC -> binary pass flags
    for col in ["spf_result", "dkim_result", "dmarc_result"]:
        if col in df.columns:
            feats[f"{col}_pass"] = (
                df[col].astype(str).str.lower().str.strip().isin(["pass", "1", "true"])
            ).astype(int)

    # Sender vs Reply-To domain mismatch
    if "from_domain" in df.columns and "reply_to" in df.columns:
        def _reply_domain(val):
            val = str(val).strip().lower()
            if val in ("", "nan", "none"):
                return ""
            match = re.search(r"@([\w.-]+)", val)
            return match.group(1) if match else val
        reply_domains = df["reply_to"].apply(_reply_domain)
        from_domains = df["from_domain"].astype(str).str.lower().str.strip()
        feats["sender_reply_mismatch"] = (
            (reply_domains != "") & (reply_domains != from_domains)
        ).astype(int)

    # Numeric header features
    for col in ["num_urls", "num_received_headers", "num_emails_in_body",
                "num_phone_numbers", "hour_of_day"]:
        if col in df.columns:
            feats[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(np.float32)

    # Binary flags
    for col in ["has_attachments", "has_html", "contains_tracking_token"]:
        if col in df.columns:
            feats[col] = df[col].astype(str).str.lower().isin(["1", "true", "yes"]).astype(int)

    # x_spam_score
    if "x_spam_score" in df.columns:
        feats["x_spam_score"] = pd.to_numeric(df["x_spam_score"], errors="coerce").fillna(0).astype(np.float32)

    # Text features from raw_text (urgency, uppercase, etc.)
    raw = df["raw_text"].fillna("") if "raw_text" in df.columns else pd.Series([""] * len(df))
    feats["urgency_keyword_count"] = raw.apply(_count_urgency)
    feats["has_urgency"] = raw.apply(_has_urgency)
    feats["uppercase_ratio"] = raw.apply(_uppercase_ratio)
    feats["url_count_from_text"] = raw.apply(_count_urls)
    feats["has_at_symbol"] = raw.apply(_has_at_symbol)
    feats["has_ip_address"] = raw.apply(_has_ip_address)
    feats["text_length"] = raw.str.len().astype(int)

    feature_names = feats.columns.tolist()
    X = csr_matrix(feats.values.astype(np.float32))
    return X, feature_names


# ---------------------------------------------------------------------------
# DATASET 3: 650-Lakh URL Statistical Features
# ---------------------------------------------------------------------------

# Top discriminative URL feature columns to keep
URL_STAT_COLS = [
    "url_len", "@", "?", "-", "=", ".", "#", "%", "+", "$", "!",
    "digits", "letters", "abnormal_url", "https", "Shortining_Service",
    "having_ip_address", "web_security_score", "web_forms_count",
    "web_password_fields", "web_hidden_inputs", "web_has_login",
    "phish_urgency_words", "phish_security_words", "phish_brand_mentions",
    "phish_brand_hijack", "phish_multiple_subdomains", "phish_long_path",
    "phish_many_params", "phish_suspicious_tld",
    "phish_adv_exact_brand_match", "phish_adv_brand_in_subdomain",
    "phish_adv_hyphen_count", "phish_adv_number_count",
    "phish_adv_encoded_chars", "phish_adv_has_redirect",
    "path_has_hacked_terms", "suspicious_extension", "is_gov_edu",
]


def _load_650lakh():
    """Load the 650-lakh URL stat dataset."""
    path = os.path.join(BASE_DIR, "archive(650lakh)", "final_dataset_with_all_features_v3.1.csv")
    print("[data_loader] Loading 650-lakh URL features dataset ...")
    df = pd.read_csv(path)
    return df


def _extract_url_stat_features(df: pd.DataFrame):
    """Extract the selected URL statistical features."""
    # Convert label: 0 = legit, 1/2/3 = malicious -> binary
    df = df.copy()
    df["label"] = (df["label"] > 0).astype(int)

    available = [c for c in URL_STAT_COLS if c in df.columns]
    feats = df[available].copy()
    for c in available:
        feats[c] = pd.to_numeric(feats[c], errors="coerce").fillna(0).astype(np.float32)

    feature_names = [f"url_stat_{c}" for c in available]
    feats.columns = feature_names
    X = csr_matrix(feats.values)
    return X, feature_names, df["label"].values


# ---------------------------------------------------------------------------
# BALANCING UTILITY
# ---------------------------------------------------------------------------

def _balance_5050(X, y):
    """Downsample to achieve exact 50/50 class balance."""
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    min_count = min(len(idx_pos), len(idx_neg))
    rng = np.random.RandomState(42)
    sel_pos = rng.choice(idx_pos, min_count, replace=False)
    sel_neg = rng.choice(idx_neg, min_count, replace=False)
    sel = np.concatenate([sel_pos, sel_neg])
    rng.shuffle(sel)
    return X[sel], y[sel]


# ---------------------------------------------------------------------------
# PROTOTYPE API: get_training_data_10k_only()
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# SAFE EMAIL AUGMENTATION — diverse legitimate email patterns
# ---------------------------------------------------------------------------
_SAFE_AUGMENTATION = [
    "Dear Student, Congratulations on successfully completing the course! This certificate is awarded in recognition of your achievement. Warm regards, The Academic Team.",
    "Hi team, please find the meeting notes attached from today's standup. Let me know if you have questions. Regards, Vaishnavi.",
    "Dear Applicant, We are pleased to inform you that your application has been accepted. Please find attached your admission letter. Best wishes.",
    "Hello, Thank you for your purchase order #12345. Your shipment has been dispatched and will arrive in 3-5 business days. Customer Support.",
    "Hi John, Just a reminder about our quarterly review meeting tomorrow at 10 AM in Conference Room B. Please bring your project updates.",
    "Dear Customer, Your monthly statement for March 2026 is now available. You can view it in your online banking portal. Thank you for banking with us.",
    "Hello everyone, the company picnic is scheduled for next Saturday at Central Park. Please RSVP by Friday. Looking forward to seeing you all there!",
    "Dear Parent, This is to inform you that the school will remain closed on Monday due to a public holiday. Regular classes will resume on Tuesday.",
    "Hi Priya, I wanted to follow up on the design mockups we discussed last week. Could you share the updated Figma link? Thanks!",
    "Dear Valued Customer, Thank you for contacting our support team. Your ticket #8821 has been resolved. Please let us know if you need further assistance.",
    "Hello Team, Attached are the quarterly sales figures and the updated budget forecast for Q2. Please review before Friday's meeting.",
    "Dear Professor, I am writing to request an extension on the research paper deadline. I have been unwell this week. Thank you for your understanding.",
    "Hi Manager, Please approve my leave request for April 25-28. I will ensure all pending tasks are completed before I leave.",
    "Dear Alumni, We are excited to invite you to the annual homecoming event on May 15th. Registration details are below.",
    "Good morning everyone, here is the daily standup summary. Backend: API fixes deployed. Frontend: Dashboard redesign in progress. QA: Regression suite passed.",
    "Hello, Your flight booking confirmation for DEL to BOM on April 30 is attached. Please arrive at the airport 2 hours before departure.",
    "Dear Team, The new HR policy document has been uploaded to the shared drive. Please review and acknowledge by end of this week.",
    "Hi, I hope this email finds you well. I wanted to share the conference presentation slides with you. Great talk yesterday!",
    "Dear Subscriber, Here is your weekly newsletter with the latest tech news, tutorials, and community highlights. Enjoy reading!",
    "Good afternoon, Please find the signed contract attached. Let me know if there are any changes needed before we proceed.",
]

_PHISH_AUGMENTATION = [
    "URGENT: Your account is locked. Click here immediately to verify: http://secure-login.com",
    "Your PayPal account has been limited. Verify your identity now or your account will be suspended: http://paypal-verify.net",
    "ALERT! Unauthorized login detected on your account. Reset your password immediately: http://reset-pass.info",
    "Congratulations! You have won a $1000 Walmart gift card! Claim now: http://claim-prize.com",
    "URGENT: Your Netflix subscription will be cancelled. Update your payment info: http://netflix-billing.co",
    "Dear Customer, Your Apple ID has been suspended due to suspicious activity. Click here to restore: http://apple-id-restore.net",
    "You have an unclaimed package. Confirm your delivery address immediately: http://usps-delivery.info",
    "FINAL WARNING: Your email account will be deactivated in 24 hours. Verify now: http://mail-verify.com",
    "Your bank account requires immediate verification. Click the link below: http://bank-secure-verify.net",
    "IT Support: Your password expires today. Reset your credentials here: http://reset-corp-pass.com",
    "URGENT ACTION REQUIRED: Your tax refund of $3,421.00 is pending. Submit your details: http://irs-refund.info",
    "Your Amazon order has been placed. If this was not you, cancel here immediately: http://amazon-cancel.net",
    "Security Alert: Someone tried to access your account from an unknown device. Verify your identity: http://account-verify.co",
    "You have been selected as a winner! Click here to claim your free iPhone: http://free-iphone-giveaway.com",
    "IMPORTANT: Your credit card has been charged $499.99. If unauthorized, dispute here: http://dispute-charge.net",
    "Dear User, We noticed unusual activity on your account. Login to verify: http://verify-unusual-activity.com",
    "ACT NOW! Limited time offer - Get 90% off on all products. Click here: http://mega-sale-deals.com",
    "Your Google account recovery code is 482913. If you did not request this, secure your account: http://google-secure.net",
    "NOTICE: Your subscription payment failed. Update billing information immediately: http://billing-update.info",
    "URGENT: Your social security number has been compromised. Click here to protect your identity: http://ssn-protect.com",
]


def get_training_data_10k_only():
    """
    Load ONLY the 10K text dataset for fast prototype training,
    augmented with diverse safe AND phishing email patterns.
    Returns the same tuple format as get_training_data().
    """
    print("\n" + "=" * 60)
    print("  PROTOTYPE MODE - 10K Dataset + Augmentation")
    print("=" * 60)

    df_10k = _load_10k()

    # Add safe augmentation samples (label=0 = legitimate)
    safe_df = pd.DataFrame({
        "text": _SAFE_AUGMENTATION,
        "label": [0] * len(_SAFE_AUGMENTATION),
    })
    # Add phishing augmentation samples (label=1 = spam/phishing)
    phish_df = pd.DataFrame({
        "text": _PHISH_AUGMENTATION,
        "label": [1] * len(_PHISH_AUGMENTATION),
    })
    df_10k = pd.concat([df_10k, safe_df, phish_df], ignore_index=True)
    print(f"  -> Added {len(_SAFE_AUGMENTATION)} safe + {len(_PHISH_AUGMENTATION)} phishing augmentation samples")

    X_10k, names_10k, tfidf_vec = _extract_text_features(df_10k["text"])
    y_10k = df_10k["label"].values
    X_10k, y_10k = _balance_5050(X_10k, y_10k)

    print(f"  -> 10K balanced: {X_10k.shape[0]} samples, {X_10k.shape[1]} features")
    print(f"  -> Class 0 (legit): {np.sum(y_10k==0)}, Class 1 (spam/phish): {np.sum(y_10k==1)}")

    feature_names = names_10k
    return X_10k, y_10k, feature_names, tfidf_vec


# ---------------------------------------------------------------------------
# MAIN API: get_training_data()
# ---------------------------------------------------------------------------

def get_training_data():
    """
    Load all 3 datasets, extract features, balance each to 50/50,
    vertically stack, and return a unified feature matrix.

    Returns:
        X: scipy.sparse.csr_matrix  (n_samples, n_features)
        y: np.ndarray               (n_samples,)
        feature_names: list[str]
        tfidf_vectorizer: fitted TfidfVectorizer (for inference)
    """
    # ---------- Dataset 1: 10K text ----------
    df_10k = _load_10k()
    X_10k, names_10k, tfidf_vec = _extract_text_features(df_10k["text"])
    y_10k = df_10k["label"].values
    X_10k, y_10k = _balance_5050(X_10k, y_10k)
    n_feat_10k = X_10k.shape[1]
    print(f"  -> 10K balanced: {X_10k.shape[0]} samples, {n_feat_10k} features")

    # ---------- Dataset 2: 1-Lakh metadata (keep ≥60K for better ham representation) ----------
    df_1l = _load_1lakh()
    X_1l, names_1l = _extract_metadata_features(df_1l)
    y_1l = df_1l["label"].values
    # Ensure at least 60K samples (30K per class) from this dataset
    # This provides high-quality professional email examples to reduce false positives
    idx_pos = np.where(y_1l == 1)[0]
    idx_neg = np.where(y_1l == 0)[0]
    min_per_class = max(min(len(idx_pos), len(idx_neg)), 30000)
    min_per_class = min(min_per_class, len(idx_pos), len(idx_neg))
    rng = np.random.RandomState(42)
    sel = np.concatenate([
        rng.choice(idx_pos, min_per_class, replace=False),
        rng.choice(idx_neg, min_per_class, replace=False),
    ])
    rng.shuffle(sel)
    X_1l, y_1l = X_1l[sel], y_1l[sel]
    n_feat_1l = X_1l.shape[1]
    print(f"  -> 1-Lakh balanced: {X_1l.shape[0]} samples ({min_per_class} per class), {n_feat_1l} features")

    # ---------- Dataset 3: 650-Lakh URL stats ----------
    df_650 = _load_650lakh()
    X_650, names_650, y_650_raw = _extract_url_stat_features(df_650)
    X_650, y_650 = _balance_5050(X_650, y_650_raw)
    n_feat_650 = X_650.shape[1]
    print(f"  -> 650-Lakh balanced: {X_650.shape[0]} samples, {n_feat_650} features")

    # ---------- Unify feature space ----------
    # All 3 datasets will share a common column space. Missing features -> 0.
    all_names = sorted(set(names_10k + names_1l + names_650))
    n_total_feats = len(all_names)
    name_to_idx = {n: i for i, n in enumerate(all_names)}

    def _reindex(X_src, src_names):
        """Map a source feature matrix into the unified column order."""
        from scipy.sparse import lil_matrix
        n_rows = X_src.shape[0]
        X_out = lil_matrix((n_rows, n_total_feats), dtype=np.float32)
        for j, nm in enumerate(src_names):
            col_idx = name_to_idx[nm]
            X_out[:, col_idx] = X_src[:, j].toarray() if issparse(X_src) else X_src[:, j].reshape(-1, 1)
        return csr_matrix(X_out)

    print("[data_loader] Aligning feature spaces ...")
    X_10k_u = _reindex(X_10k, names_10k)
    X_1l_u = _reindex(X_1l, names_1l)
    X_650_u = _reindex(X_650, names_650)

    from scipy.sparse import vstack as sp_vstack
    X = sp_vstack([X_10k_u, X_1l_u, X_650_u])
    y = np.concatenate([y_10k, y_1l, y_650])

    # Final balance (should already be close, but ensure exact 50/50)
    X, y = _balance_5050(X, y)

    print(f"\n[data_loader] DONE Final unified dataset: {X.shape[0]} samples x {X.shape[1]} features")
    print(f"  -> Class 0 (legit): {np.sum(y==0)}, Class 1 (spam/phish): {np.sum(y==1)}")
    print(f"  -> Balance: {np.mean(y==0)*100:.1f}% / {np.mean(y==1)*100:.1f}%")

    return X, y, all_names, tfidf_vec


# ---------------------------------------------------------------------------
# INFERENCE HELPER: extract features from a raw email for prediction
# ---------------------------------------------------------------------------

def extract_email_features(raw_email_text: str, tfidf_vec, feature_names: list):
    """
    Extract the unified feature vector from a single raw email string.
    Used at inference time by the Flask app.

    Returns:
        scipy.sparse.csr_matrix of shape (1, n_features)
    """
    n_feats = len(feature_names)
    name_to_idx = {n: i for i, n in enumerate(feature_names)}
    from scipy.sparse import lil_matrix

    X_out = lil_matrix((1, n_feats), dtype=np.float32)

    # --- TF-IDF features ---
    X_tfidf = tfidf_vec.transform([raw_email_text])
    tfidf_names_out = [f"tfidf_{n}" for n in tfidf_vec.get_feature_names_out()]
    for j, nm in enumerate(tfidf_names_out):
        if nm in name_to_idx:
            X_out[0, name_to_idx[nm]] = X_tfidf[0, j]

    # --- Content features ---
    content_map = {
        "urgency_keyword_count": _count_urgency(raw_email_text),
        "has_urgency": _has_urgency(raw_email_text),
        "uppercase_ratio": _uppercase_ratio(raw_email_text),
        "url_count": _count_urls(raw_email_text),
        "url_count_from_text": _count_urls(raw_email_text),
        "has_at_symbol": _has_at_symbol(raw_email_text),
        "has_ip_address": _has_ip_address(raw_email_text),
        "text_length": len(raw_email_text),
    }
    for nm, val in content_map.items():
        if nm in name_to_idx:
            X_out[0, name_to_idx[nm]] = val

    # --- URL stats (via Safe-Linker bridge) ---
    try:
        from safe_linker_bridge import classify_urls_in_email
        url_results = classify_urls_in_email(raw_email_text)
        if url_results:
            # Average Safe-Linker features across all URLs found
            from safe_linker_bridge import extract_features as sl_extract
            for url_r in url_results:
                feats = url_r.get("features", {})
                for k, v in feats.items():
                    col_name = f"url_stat_{k}"
                    if col_name in name_to_idx:
                        X_out[0, name_to_idx[col_name]] += float(v) / len(url_results)
    except Exception:
        pass  # Safe-Linker features default to 0

    return csr_matrix(X_out)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    X, y, names, tfidf = get_training_data()
    print(f"\nFeature sample names (first 20): {names[:20]}")
    print("Done.")
