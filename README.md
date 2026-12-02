<div align="center">

# 🔍 AI-Powered Fake Review Detection System

### *NLP Feature Engineering, Logistic Regression Classification & Explainable Streamlit UI*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Explainable%20UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20LogReg-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![NLTK](https://img.shields.io/badge/NLTK-VADER%20%2B%20WordNet-154f3c?style=for-the-badge)](https://www.nltk.org/)
[![CI](https://img.shields.io/github/actions/workflow/status/punithkarri/Fake-Review-Detection-System/ci.yml?style=for-the-badge&label=CI)](https://github.com/punithkarri/Fake-Review-Detection-System/actions)

> An explainable NLP web application that combines TF-IDF text modeling with linguistic/sentiment signals (VADER compound score, uppercase ratio, punctuation intensity) and per-token model feature contributions.

</div>

---

## 📌 Overview

Online marketplaces suffer from deceptive promotional reviews that rely on exaggerated sentiment, capitalization spikes, and repetitive phrasing. **Fake Review Detection System** extracts stylometric signals alongside unigram/bigram TF-IDF vectors to classify reviews (`Fake` vs `Genuine`) and explain each decision visually with per-token contribution charts and safe HTML-escaped term highlighting.

---

## 📸 Application Preview

![Fake Review Detection System Streamlit UI](docs/screenshots/fake-review-ui.png)

*Verified local Streamlit preview (`app.py`) analyzing a suspicious review: `Prediction: Fake • Confidence: 95.85%`, stylometric metrics, top token contributions chart, and highlighted indicators.*

---

## 🏗️ Pipeline Architecture

```mermaid
flowchart LR
    Input["Review Text"] --> Clean["clean_text + lemmatize (preprocess.py)"]
    Clean --> Vectorizer["TF-IDF Vectorizer (train_model.py)"]
    Clean --> Patterns["VADER Sentiment, Caps Ratio, Punctuation Signals"]
    Vectorizer --> Model["Logistic Regression Classifier"]
    Patterns --> UI["Streamlit Explainable Dashboard (app.py)"]
    Model --> UI
```

---

## 📁 Project Structure

```text
Fake-Review-Detection-System/
├── .github/workflows/ci.yml             # Automated NLTK + train/predict roundtrip CI
├── .gitignore                           # Excludes trained models/*.pkl, venv, caches
├── app.py                               # Explainable Streamlit UI (XSS-safe highlighting)
├── preprocess.py                        # Cleaning, NLTK resource bootstrap & stylometric signals
├── train_model.py                       # Model training & evaluation pipeline
├── predict.py                           # Inference & token-level feature contribution helper
├── requirements.txt                     # Pinned Python runtime dependencies
├── docs/screenshots/fake-review-ui.png  # Live UI verification screenshot
└── tests/
    └── test_fake_review.py              # Preprocessing & synthetic train/predict roundtrip tests
```

---

## ⚙️ Installation & Running Locally

### 1. Install Dependencies
```bash
git clone https://github.com/punithkarri/Fake-Review-Detection-System.git
cd Fake-Review-Detection-System
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train Model Artifacts & Launch Streamlit App
```bash
python train_model.py
streamlit run app.py
```

---

## 🧪 Testing & Verification

Run the automated unit test suite (`2` end-to-end test cases covering preprocessing pattern extraction and a synthetic training + prediction roundtrip):

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## ⚠️ Dataset & Benchmark Scope

- `train_model.py` uses a built-in synthetic demonstration review generator when no external labeled dataset CSV is supplied. Because synthetic templates follow predictable patterns, the included synthetic validation split reaches `1.00` accuracy by design — treat this as an architectural demonstration pipeline rather than a benchmark against real-world e-commerce datasets until evaluated on labeled production data.

---

## 👤 Author

**Karri Punith**
- GitHub: [@punithkarri](https://github.com/punithkarri)
- Portfolio: [karri-punith.vercel.app](https://karri-punith.vercel.app/)
- LinkedIn: [linkedin.com/in/karripunith](https://www.linkedin.com/in/karripunith/)
