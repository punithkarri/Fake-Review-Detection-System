import os
from typing import Dict, List, Tuple

import numpy as np
import joblib

from preprocess import preprocess_text, ensure_nltk_resources, get_sentiment_score, extract_simple_patterns


MODELS_DIR = "models"
VECTOR_PATH = os.path.join(MODELS_DIR, "vectorizer.pkl")
MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")


class Predictor:

    def __init__(self):
        ensure_nltk_resources()
        if not (os.path.exists(VECTOR_PATH) and os.path.exists(MODEL_PATH)):
            raise FileNotFoundError(
                "Model files not found. Please run train_model.py to train and save the model first."
            )
        self.vectorizer = joblib.load(VECTOR_PATH)
        self.model = joblib.load(MODEL_PATH)

    def _get_feature_contributions(self, processed_text: str) -> List[Tuple[str, float]]:

        feature_names = self.vectorizer.get_feature_names_out()
        vec = self.vectorizer.transform([processed_text])
        # For LogisticRegression, coef_ shape (1, n_features)
        coefs = self.model.coef_.ravel()
        # Element-wise multiply sparse row by coefs
        contributions = vec.multiply(coefs).toarray().ravel()

        nonzero_indices = contributions.nonzero()[0]
        pairs = [(feature_names[i], float(contributions[i])) for i in nonzero_indices]
        # Sort descending by contribution to class 1 (fake)
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs

    def explain(self, raw_text: str, processed_text: str, proba_fake: float) -> Dict[str, object]:

        feature_contribs = self._get_feature_contributions(processed_text)

        sentiment = get_sentiment_score(raw_text)
        patterns = extract_simple_patterns(raw_text)

        reasons: List[str] = []

        if sentiment > 0.85 or sentiment < -0.85:
            reasons.append("Extreme sentiment detected")
        if patterns["uppercase_ratio"] > 0.3:
            reasons.append("High uppercase usage")
        if patterns["num_exclamations"] >= 3:
            reasons.append("Excessive exclamation marks")
        if patterns["repeated_word_count"] >= 3:
            reasons.append("Repetitive words/phrases")

        top_tokens = feature_contribs[:10]
        if top_tokens and top_tokens[0][1] > 0:
            reasons.append("Model indicates strong fake-likelihood tokens present")

        return {
            "sentiment": sentiment,
            "patterns": patterns,
            "top_token_contributions": top_tokens,
            "reasons": reasons,
        }

    def predict(self, text: str) -> Dict[str, object]:

        processed = preprocess_text(text)
        X = self.vectorizer.transform([processed])
        proba_fake = float(self.model.predict_proba(X)[:, 1][0])
        label = int(proba_fake >= 0.5)
        explanation = self.explain(text, processed, proba_fake)
        return {
            "label": label,
            "label_str": "Fake" if label == 1 else "Real",
            "confidence": round(proba_fake * 100 if label == 1 else (1 - proba_fake) * 100, 2),
            "proba_fake": proba_fake,
            "explanation": explanation,
        }


_predictor_singleton: Predictor = None


def get_predictor() -> Predictor:

    global _predictor_singleton
    if _predictor_singleton is None:
        _predictor_singleton = Predictor()
    return _predictor_singleton


def predict_review(text: str) -> Dict[str, object]:

    return get_predictor().predict(text)


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 2:
        print(predict_review(" ".join(sys.argv[1:])))
    else:
        print("Usage: python predict.py \"your review text\"")


