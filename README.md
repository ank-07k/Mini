# 🛡️ Email & Phishing Detection System (SafeLinker Integration)

A production-grade AI-powered Email Phishing Detector that classifies emails as **Legitimate** or **Spam/Phishing** using a soft-voting ensemble of **Random Forest + XGBoost + KNN**, trained on a unified 3-dataset pipeline with SafeLinker URL analysis.

---

## ✨ Key Features

- **Voting Classifier Ensemble** — Random Forest, XGBoost, and KNN combined via soft voting for maximum accuracy
- **3-Dataset Unified Pipeline** — Merges 10K text, 100K metadata, and 650L URL-statistical features into a single balanced dataset
- **SafeLinker URL Integration** — Real-time URL classification using a hybrid ML + rule-based scoring engine
- **50/50 Class Balancing** — Guaranteed balanced training across all dataset sources
- **Professional Streamlit Dashboard** — Dark-themed glassmorphic UI with real-time email analysis
- **Two-Step Training** — Prototype mode (10K, fast) and Production mode (5.5L, full)

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.12+ |
| ML Framework | Scikit-Learn, XGBoost |
| NLP | TF-IDF Vectorizer (unigrams + bigrams) |
| Visualization | Matplotlib, Seaborn |
| Web Interface | Streamlit |
| Data Processing | Pandas, NumPy, SciPy |
| URL Analysis | SafeLinker Phishing Detector |

---

## 📁 Project Structure

```
email_detector/
├── train_model.py              # Production training script (--mode prototype|production)
├── data_loader.py              # Unified data pipeline with 50/50 balancing
├── streamlit_app.py            # Streamlit dashboard (loads v3 model)
├── safe_linker_bridge.py       # SafeLinker URL classification bridge
├── generate_graphs.py          # Research graph generation script
├── model_comparison.ipynb      # Jupyter notebook: algorithm & dataset comparison
├── FINAL_REPORT.md             # Performance summary report
├── README.md                   # This file
├── requirements.txt            # Python dependencies
├── email_phishing_detector_v3.pkl  # Trained VotingClassifier model
├── tfidf_vectorizer.pkl        # Fitted TF-IDF vectorizer
├── feature_names.pkl           # Unified feature name list
├── model_metrics_v3.pkl        # Per-estimator accuracy & F1 metrics
├── confusion_matrix.png        # Confusion matrix visualization
├── archive(10k)/               # 10K email text dataset
├── archive(1lakh)/             # 100K email metadata dataset
├── archive(650lakh)/           # 650L URL statistical features dataset
└── Safe-Linker-Phishing-Detector-main/  # SafeLinker feature extractor
```

---

## 🚀 Installation

```bash
# 1. Clone or download the project
cd email_detector

# 2. Install dependencies
python -m pip install -r requirements.txt
```

### Dependencies

- streamlit
- scikit-learn
- pandas, numpy, scipy
- xgboost
- matplotlib, seaborn
- joblib

---

## 📖 Usage

### Train the Model

```bash
# Prototype (10K dataset — fast, ~30 seconds)
python train_model.py --mode prototype

# Production (5.5L unified dataset — full accuracy)
python train_model.py --mode production
```

### Launch the Streamlit App

```bash
python -m streamlit run streamlit_app.py
```

The app will open at `http://localhost:8501`. Paste any email content and click **Check Email** to get:
- Spam/Phishing probability with confidence score
- Threat indicators (urgency keywords, IP addresses, unsafe URLs)
- SafeLinker URL analysis for all embedded links

### Generate Comparison Graphs

```bash
# Via standalone script
python generate_graphs.py

# Or open the Jupyter notebook
jupyter notebook model_comparison.ipynb
```

---

## 📊 Model Architecture

| Component | Configuration |
|-----------|---------------|
| **Algorithm** | VotingClassifier (Soft Voting) |
| **Estimator 1** | Random Forest (n_estimators=100, n_jobs=-1) |
| **Estimator 2** | XGBoost (n_estimators=100, tree_method=hist) |
| **Estimator 3** | KNN (n_neighbors=5, n_jobs=-1) |
| **Voting Weights** | RF=1.0, XGBoost=1.5, KNN=1.0 |

---

## 📈 Dataset Acknowledgment

This project uses a **Unified 5.5 Lakh Dataset** created by merging three complementary sources:

| Dataset | Samples | Feature Type |
|---------|---------|-------------|
| 10K Text Corpus | ~10,000 | TF-IDF NLP + content features |
| 100K Metadata | ~100,000 | SPF/DKIM/DMARC + header auth |
| 650L URL Stats | ~650,000 | URL statistical + SafeLinker features |

The diversity of features — combining NLP text analysis, email authentication metadata, and URL-level threat indicators from the **SafeLinker** engine — enables the model to detect phishing attacks across all attack surfaces, achieving superior accuracy compared to single-source training.

---

## 📝 License

This project is developed for academic and research purposes.

---

*Email & Phishing Detection System v3 • Random Forest + XGBoost + KNN Ensemble • April 2026*
