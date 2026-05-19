"""
qa_test_v5.py
=============
QA verification script: runs 3 test cases through the v5 Best Fit model
and prints predicted probabilities + verdict (threshold = 0.80).
"""

import os, sys, joblib
import numpy as np

# Force UTF-8 output
sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model artifacts
model = joblib.load(os.path.join(BASE_DIR, "v5_best_fit.pkl"))
tfidf_vec = joblib.load(os.path.join(BASE_DIR, "tfidf_vectorizer.pkl"))
feature_names = joblib.load(os.path.join(BASE_DIR, "feature_names.pkl"))

from data_loader import extract_email_features

THRESHOLD = 0.80

# ---- Test Cases ----
test_cases = [
    {
        "name": "Test Case 1 -- The Certificate (previously failing)",
        "text": (
            "Dear Student,\n\n"
            "Congratulations on successfully completing the course 'Introduction to Data Science'!\n"
            "This is to certify that you have fulfilled all the requirements and are hereby awarded\n"
            "this Certificate of Completion.\n\n"
            "We wish you the best in your future endeavors.\n\n"
            "Warm regards,\n"
            "The Academic Team\n"
            "University of Technology"
        ),
        "expected": "NOT SPAM",
    },
    {
        "name": "Test Case 2 -- The Phish",
        "text": "URGENT: Your account is locked. Click here immediately to verify: http://fake-login.com",
        "expected": "SPAM",
    },
    {
        "name": "Test Case 3 -- Short Professional",
        "text": "Hi team, please find the meeting notes attached. Regards, Vaishnavi.",
        "expected": "NOT SPAM",
    },
]

print("=" * 70)
print("  QA VERIFICATION -- Email Phishing Detector v5 (Best Fit)")
print("  Decision Threshold: spam_prob > 0.80 -> SPAM")
print("=" * 70)

results = []
for tc in test_cases:
    X = extract_email_features(tc["text"], tfidf_vec, feature_names)
    proba = model.predict_proba(X)[0]
    spam_prob = float(proba[1])
    legit_prob = float(proba[0])
    verdict = "SPAM" if spam_prob > THRESHOLD else "NOT SPAM"
    passed = verdict == tc["expected"]
    results.append(passed)

    print(f"\n{'-' * 70}")
    print(f"  {tc['name']}")
    print(f"{'-' * 70}")
    print(f"  Email snippet : {tc['text'][:80]}...")
    print(f"  Legit prob    : {legit_prob*100:.2f}%")
    print(f"  Spam prob     : {spam_prob*100:.2f}%")
    print(f"  Verdict       : {verdict}")
    print(f"  Expected      : {tc['expected']}")
    print(f"  Result        : {'PASS' if passed else 'FAIL'}")

print(f"\n{'=' * 70}")
print(f"  OVERALL: {sum(results)}/{len(results)} tests passed")
print(f"{'=' * 70}")
