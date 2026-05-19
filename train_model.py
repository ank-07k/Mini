"""
train_model.py
==============
Trains the Email Phishing Detector v6 (Generalized) using a VotingClassifier
(Random Forest + XGBoost + KNN) with structural regularization and
5-fold cross-validation.

Usage:
    python train_model.py --mode prototype    # 10K dataset only (fast)
    python train_model.py --mode production   # Full 3-dataset merge (5.5L)
"""

import os
import sys
import argparse
import warnings
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    # ------------------------------------------------------------------
    # 0. Parse CLI args
    # ------------------------------------------------------------------
    parser = argparse.ArgumentParser(description="Train Email Phishing Detector v6 (Generalized)")
    parser.add_argument(
        "--mode",
        choices=["prototype", "production"],
        default="prototype",
        help="prototype = 10K only (fast), production = full 3-dataset merge",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 1. Load dataset based on mode
    # ------------------------------------------------------------------
    from data_loader import get_training_data, get_training_data_10k_only

    print("=" * 60)
    print("  EMAIL PHISHING DETECTOR v6 — GENERALIZED MODEL TRAINING")
    print("  Algorithms: Random Forest + XGBoost + KNN")
    print(f"  Mode: {args.mode.upper()}")
    print("=" * 60)

    if args.mode == "prototype":
        X, y, feature_names, tfidf_vec = get_training_data_10k_only()
    else:
        X, y, feature_names, tfidf_vec = get_training_data()

    # ------------------------------------------------------------------
    # 2. Train / Test Split
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y,
    )
    print(f"\nTrain set: {X_train.shape[0]} samples")
    print(f"Test  set: {X_test.shape[0]} samples")

    # ------------------------------------------------------------------
    # 3. Build VotingClassifier (RF + XGBoost + KNN)
    # ------------------------------------------------------------------
    print("\n[Training] Random Forest ...")
    rf = RandomForestClassifier(
        n_estimators=100,
        min_samples_leaf=10,
        max_samples=0.8,
        random_state=42,
        n_jobs=-1,
    )

    print("[Training] XGBoost ...")
    from xgboost import XGBClassifier
    xgb = XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        gamma=0.5,
        subsample=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        use_label_encoder=False,
        eval_metric="logloss",
        verbosity=0,
        n_jobs=-1,
        tree_method="hist",
    )

    print("[Training] K-Nearest Neighbors (KNN) ...")
    knn = KNeighborsClassifier(
        n_neighbors=11,
        n_jobs=-1,
    )

    print("[Training] VotingClassifier (soft voting) ...")
    voting_clf = VotingClassifier(
        estimators=[("rf", rf), ("xgb", xgb), ("knn", knn)],
        voting="soft",
        weights=[2, 1, 1],   # RF weighted highest; balanced for generalization
        n_jobs=-1,
    )
    voting_clf.fit(X_train, y_train)

    # ------------------------------------------------------------------
    # 3b. 5-Fold Cross-Validation
    # ------------------------------------------------------------------
    print("\n[Cross-Validation] Running 5-fold CV on training set ...")
    cv_scores = cross_val_score(voting_clf, X_train, y_train, cv=5, scoring="accuracy", n_jobs=-1)
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()
    print(f"  Fold Accuracies : {[f'{s*100:.2f}%' for s in cv_scores]}")
    print(f"  Mean Accuracy   : {cv_mean * 100:.2f}%")
    print(f"  Std Deviation   : {cv_std * 100:.4f}%")
    if cv_std < 0.02:
        print("  [OK] Low variance -- model has reached GENERALIZED (Best Fit) status.")
    else:
        print("  [!!] Moderate variance -- consider further regularization.")

    # ------------------------------------------------------------------
    # 4. Evaluation — ensemble + individual estimators
    # ------------------------------------------------------------------
    y_pred = voting_clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n" + "=" * 60)
    print(f"  ENSEMBLE ACCURACY : {acc * 100:.2f}%")
    print(f"  ENSEMBLE F1-SCORE : {f1 * 100:.2f}%")
    print("=" * 60)
    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=["Legitimate (0)", "Spam/Phishing (1)"],
    ))

    # Per-estimator accuracy
    estimator_metrics = {}
    for name, est in voting_clf.named_estimators_.items():
        est_pred = est.predict(X_test)
        est_acc = accuracy_score(y_test, est_pred)
        est_f1 = f1_score(y_test, est_pred)
        estimator_metrics[name] = {"accuracy": est_acc, "f1": est_f1}
        print(f"  {name:>4s} accuracy: {est_acc*100:.2f}%  |  F1: {est_f1*100:.2f}%")

    estimator_metrics["ensemble"] = {"accuracy": acc, "f1": f1}

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Legitimate", "Spam/Phishing"],
    )
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title("Email Phishing Detector v6 (Generalized) — Confusion Matrix", fontsize=13)
    cm_path = os.path.join(BASE_DIR, "confusion_matrix.png")
    fig.tight_layout()
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"\nConfusion matrix saved -> {cm_path}")

    # ------------------------------------------------------------------
    # 5. Save model + artifacts
    # ------------------------------------------------------------------
    model_path = os.path.join(BASE_DIR, "v6_generalized.pkl")
    tfidf_path = os.path.join(BASE_DIR, "tfidf_vectorizer.pkl")
    names_path = os.path.join(BASE_DIR, "feature_names.pkl")
    metrics_path = os.path.join(BASE_DIR, "model_metrics_v6.pkl")

    joblib.dump(voting_clf, model_path)
    joblib.dump(tfidf_vec, tfidf_path)
    joblib.dump(feature_names, names_path)
    estimator_metrics["cross_validation"] = {"mean": cv_mean, "std": cv_std, "folds": cv_scores.tolist()}
    joblib.dump(estimator_metrics, metrics_path)

    print(f"\nModel saved        -> {model_path}")
    print(f"TF-IDF vectorizer  -> {tfidf_path}")
    print(f"Feature names      -> {names_path}")
    print(f"Model metrics      -> {metrics_path}")
    print(f"\n{'=' * 60}")
    print("  TRAINING COMPLETE — Model ready for Streamlit deployment")
    print(f"  Launch: python -m streamlit run streamlit_app.py")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
