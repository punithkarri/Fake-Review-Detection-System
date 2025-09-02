import os
import json
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import joblib

from preprocess import preprocess_text, build_tfidf_vectorizer


MODELS_DIR = "models"
VECTOR_PATH = os.path.join(MODELS_DIR, "vectorizer.pkl")
MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")
META_PATH = os.path.join(MODELS_DIR, "model_meta.json")


def _generate_synthetic_reviews(n: int = 1200, random_state: int = 42) -> Tuple[List[str], List[int]]:

    rng = np.random.default_rng(random_state)

    real_templates = [
        "I bought this last week and it works as expected.",
        "The product arrived on time, packaging was fine, and setup was easy.",
        "Solid quality for the price. I would consider buying again.",
        "After a month of use, performance is stable and reliable.",
        "Customer support responded quickly and resolved my issue.",
        "Battery life is decent, screen is sharp, and the keyboard feels nice.",
        "Fits well and materials feel sturdy."
    ]

    fake_templates = [
        "AMAZING AMAZING AMAZING!!! Best product ever ever ever!!!",
        "This changed my life!!! 1000 stars!!! MUST BUY NOW!!!",
        "Totally perfect perfect perfect. I love it sooo much!!!",
        "Worst thing ever!!! Scam scam scam!!! Do not buy!!!",
        "Unbelievable quality!!! I cannot describe how perfect it is!!!",
        "This is the only product you will ever need!!!",
        "Buy it today!!! Incredible!!!"
    ]

    texts: List[str] = []
    labels: List[int] = []

    for _ in range(n):
        if rng.random() < 0.5:
            t = rng.choice(real_templates)
            noise = " ".join(rng.choice(["Overall", "In summary", "Additionally", "Personally"], size=rng.integers(0, 3)))
            texts.append(f"{noise} {t}")
            labels.append(0)
        else:
            t = rng.choice(fake_templates)
            bangs = "!" * int(rng.integers(0, 5))
            repeat = " ".join([rng.choice(["amazing", "perfect", "incredible", "best"]) for _ in range(rng.integers(0, 3))])
            texts.append(f"{t} {repeat}{bangs}")
            labels.append(1)

    return texts, labels


def _load_dataset_if_available() -> Tuple[List[str], List[int]]:

    csv_path = os.path.join("data", "reviews.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        if not {"text", "label"}.issubset(df.columns):
            raise ValueError("CSV must have columns: text,label where label is 0=real,1=fake")
        texts = df["text"].astype(str).tolist()
        labels = df["label"].astype(int).tolist()
        return texts, labels
    return _generate_synthetic_reviews()


def train_and_save(random_state: int = 42) -> dict:

    os.makedirs(MODELS_DIR, exist_ok=True)
    texts, labels = _load_dataset_if_available()

    processed = [preprocess_text(t) for t in texts]
    X_train, X_test, y_train, y_test = train_test_split(processed, labels, test_size=0.2, random_state=random_state, stratify=labels)

    pipeline = Pipeline([
        ("tfidf", build_tfidf_vectorizer(ngram_range=(1, 2), max_features=20000)),
        ("clf", LogisticRegression(max_iter=200, solver="liblinear")),
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary")

    # Persist components
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    joblib.dump(tfidf, VECTOR_PATH)
    joblib.dump(clf, MODEL_PATH)

    meta = {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n_features": len(tfidf.get_feature_names_out()),
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Evaluation metrics:")
    print(classification_report(y_test, y_pred, digits=3))
    print("Saved model to:", MODEL_PATH)
    print("Saved vectorizer to:", VECTOR_PATH)

    return meta


if __name__ == "__main__":
    train_and_save()


