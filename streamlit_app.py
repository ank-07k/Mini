
import os
import sys
import joblib
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="Email Phishing Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    /* ---------- global ---------- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="st-"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 40%, #24243e 100%);
    }

    .glass-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 1.5rem 1.8rem;
        backdrop-filter: blur(12px);
        margin-bottom: 1rem;
    }

    .flag-chip {
        display: inline-block;
        padding: 0.35rem 0.9rem;
        border-radius: 20px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 0.2rem 0.3rem;
    }
    .flag-high   { background: rgba(255,23,68,0.2);  color: #ff6e7f; border: 1px solid rgba(255,23,68,0.3); }
    .flag-medium { background: rgba(255,145,0,0.2);  color: #ffb74d; border: 1px solid rgba(255,145,0,0.3); }
    .flag-low    { background: rgba(0,210,255,0.15);  color: #80deea; border: 1px solid rgba(0,210,255,0.2); }


    .url-safe   { color: #69f0ae; font-weight: 600; }
    .url-unsafe { color: #ff5252; font-weight: 600; }

 
    .stTextArea textarea {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(255,255,255,0.12) !important;
        color: #e0e0e0 !important;
        border-radius: 12px !important;
        font-family: 'Inter', monospace !important;
        font-size: 0.95rem !important;
    }

 
    .stButton > button {
        background: linear-gradient(135deg, #7b2ff7, #00d2ff) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.65rem 2.5rem !important;
        font-weight: 700 !important;
        font-size: 1.05rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(123,47,247,0.3) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 25px rgba(123,47,247,0.5) !important;
    }
</style>
""", unsafe_allow_html=True)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource
def load_model():
    model_path = os.path.join(BASE_DIR, "v6_generalized.pkl")
    tfidf_path = os.path.join(BASE_DIR, "tfidf_vectorizer.pkl")
    names_path = os.path.join(BASE_DIR, "feature_names.pkl")
    metrics_path = os.path.join(BASE_DIR, "model_metrics_v6.pkl")
    model = joblib.load(model_path)
    tfidf = joblib.load(tfidf_path)
    names = joblib.load(names_path)
    metrics = joblib.load(metrics_path) if os.path.exists(metrics_path) else {}
    return model, tfidf, names, metrics


model, tfidf_vec, feature_names, model_metrics = load_model()



st.title("🛡️ Email Safety Checker")

st.subheader("Paste your email below:")
email_text = st.text_area(
    label="Email content",
    height=200,
    placeholder="Paste the full email text here ...",
    label_visibility="collapsed",
)
col_btn, col_space = st.columns([1, 4])
with col_btn:
    check_clicked = st.button("🔍  Check Email", use_container_width=True)



if check_clicked and email_text.strip():
  try:
    with st.spinner("🔄 Analyzing email content ..."):
        # Feature extraction
        from data_loader import (
            extract_email_features,
            _count_urgency,
            _has_ip_address,
            _count_urls,
            _uppercase_ratio,
        )

        X = extract_email_features(email_text, tfidf_vec, feature_names)

      
        proba = model.predict_proba(X)[0]
        spam_prob = float(proba[1])  # probability of class 1 (spam/phishing)
        confidence = float(max(proba)) * 100

        if spam_prob > 0.80:
            verdict = "🚨 SPAM (Unsafe)"
            verdict_class = "danger"
            pred_label = 1
        else:
            verdict = "✅ NOT SPAM (Safe)"
            verdict_class = "safe"
            pred_label = 0

        url_results = []
        try:
            from safe_linker_bridge import classify_urls_in_email
            url_results = classify_urls_in_email(email_text)
        except Exception:
            pass

        # 4. Feature flags
        flags = []
        urgency_count = _count_urgency(email_text)
        if urgency_count > 0:
            flags.append({
                "label": "Urgency Keywords Detected",
                "detail": f"{urgency_count} urgency / phishing keyword(s)",
                "severity": "high" if urgency_count >= 3 else "medium",
            })
        if _has_ip_address(email_text):
            flags.append({
                "label": "IP Address in Body",
                "detail": "Raw IP address detected in email body",
                "severity": "high",
            })
        url_count = _count_urls(email_text)
        if url_count > 0:
            flags.append({
                "label": f"{url_count} URL(s) Found",
                "detail": f"Email contains {url_count} embedded link(s)",
                "severity": "medium" if url_count <= 2 else "high",
            })
        upper_ratio = _uppercase_ratio(email_text)
        if upper_ratio > 0.3:
            flags.append({
                "label": "Excessive Uppercase",
                "detail": f"{upper_ratio * 100:.0f}% of letters are uppercase",
                "severity": "medium",
            })
        import re
        emails_found = re.findall(r"[\w.-]+@[\w.-]+", email_text)
        if emails_found:
            domains = list(set(e.split("@")[1].lower() for e in emails_found))
            if len(domains) > 1:
                flags.append({
                    "label": "Multiple Sender Domains",
                    "detail": f"Domains: {', '.join(domains)}",
                    "severity": "high",
                })
        unsafe_urls = [u for u in url_results if u.get("prediction") == "unsafe"]
        if unsafe_urls:
            flags.append({
                "label": f"{len(unsafe_urls)} Unsafe URL(s)",
                "detail": "Safe-Linker flagged URL(s) as phishing",
                "severity": "high",
            })

    with st.container():
        # Verdict banner
        st.markdown("### Result")
        if verdict_class == "safe":
            st.success(f"**{verdict}**")
        else:
            st.error(f"**{verdict}**")

        st.markdown("")

        # Metrics row
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Confidence", f"{confidence:.1f}%")
        with m2:
            st.metric("Legitimate Prob.", f"{proba[0] * 100:.1f}%")
        with m3:
            st.metric("Spam Prob.", f"{proba[1] * 100:.1f}%")
        with m4:
            st.metric("URLs Analyzed", f"{len(url_results)}")

        st.markdown("")

        # Two-column detail layout
        left_col, right_col = st.columns([1, 1])

        # LEFT: Feature Flags
        with left_col:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("#### 🚩 Threat Indicators")
            if flags:
                for f in flags:
                    sev = f["severity"]
                    st.markdown(
                        f'<span class="flag-chip flag-{sev}">{f["label"]}</span> '
                        f'<span style="color:#aaa;font-size:0.85rem;">{f["detail"]}</span>',
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown("_No suspicious indicators detected._")
            st.markdown('</div>', unsafe_allow_html=True)

        # RIGHT: URL Breakdown
        with right_col:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("#### 🔗 URL Analysis (Safe-Linker)")
            if url_results:
                for ur in url_results:
                    pred = ur.get("prediction", "unknown")
                    risk = ur.get("risk_score", 0)
                    url_display = ur.get("url", "")[:80]
                    if pred == "safe":
                        st.markdown(
                            f'<span class="url-safe">✓ SAFE</span> '
                            f'<span style="color:#bbb;font-size:0.85rem;">{url_display}</span> '
                            f'<span style="color:#777;font-size:0.78rem;">({risk}% risk)</span>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<span class="url-unsafe">✗ UNSAFE</span> '
                            f'<span style="color:#bbb;font-size:0.85rem;">{url_display}</span> '
                            f'<span style="color:#777;font-size:0.78rem;">({risk}% risk)</span>',
                            unsafe_allow_html=True,
                        )
                    # Reasons
                    reasons = ur.get("reasons", [])
                    if reasons and reasons != ["No rule-based risks detected"]:
                        for r in reasons:
                            st.markdown(
                                f'<span style="color:#888;font-size:0.78rem;margin-left:1.5rem;">— {r}</span>',
                                unsafe_allow_html=True,
                            )
            else:
                st.markdown("_No URLs found in the email content._")
            st.markdown('</div>', unsafe_allow_html=True)

        # Final verdict callout
        st.markdown("---")
        if verdict_class == "safe":
            st.success(f"**Final Verdict:** {verdict}")
        else:
            st.error(f"**Final Verdict:** {verdict}")

  except Exception as e:
    st.error(f"⚠️ Analysis failed: {str(e)}. Please check the email content and try again.")

elif check_clicked:
    st.warning("⚠️ Please paste some email content before clicking **Check Email**.")



st.markdown("---")
st.caption("Email Safety Checker v6 (Generalized) • Random Forest + XGBoost + KNN Ensemble • Powered by Streamlit")
