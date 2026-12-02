import re
import string
from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# NLTK for lemmatization, stopwords and sentiment
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.sentiment import SentimentIntensityAnalyzer


_NLTK_CHECKED = False


def ensure_nltk_resources() -> None:

    global _NLTK_CHECKED
    if _NLTK_CHECKED:
        return
    resources = [
        ("sentiment/vader_lexicon.zip", "vader_lexicon"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ]
    for path, pkg in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)
    _NLTK_CHECKED = True


def _get_wordnet_pos(tag: str) -> str:

    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("N"):
        return wordnet.NOUN
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def clean_text(text: str) -> str:

    ensure_nltk_resources()
    if text is None:
        return ""
    text = text.strip().lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def lemmatize_and_remove_stopwords(text: str) -> str:

    ensure_nltk_resources()
    tokens = nltk.word_tokenize(text)
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()
    pos_tags = nltk.pos_tag(tokens)

    processed_tokens: List[str] = []
    for token, pos in pos_tags:
        if token in stop_words:
            continue
        wn_pos = _get_wordnet_pos(pos)
        processed_tokens.append(lemmatizer.lemmatize(token, wn_pos))
    return " ".join(processed_tokens)


def preprocess_text(text: str) -> str:

    return lemmatize_and_remove_stopwords(clean_text(text))


def build_tfidf_vectorizer(ngram_range: Tuple[int, int] = (1, 2), max_features: int = 20000) -> TfidfVectorizer:

    return TfidfVectorizer(ngram_range=ngram_range, max_features=max_features, min_df=2)


def get_sentiment_score(text: str) -> float:

    ensure_nltk_resources()
    sia = SentimentIntensityAnalyzer()
    return float(sia.polarity_scores(text).get("compound", 0.0))


def extract_simple_patterns(raw_text: str) -> dict:

    text = raw_text or ""
    num_exclamations = text.count("!")
    num_questions = text.count("?")
    words = re.findall(r"\b\w+\b", text)
    total_words = len(words) if words else 1
    uppercase_tokens = [w for w in words if len(w) > 2 and w.isupper()]
    uppercase_ratio = len(uppercase_tokens) / total_words

    lowered = [w.lower() for w in words]
    repeats = 0
    seen = {}
    for w in lowered:
        seen[w] = seen.get(w, 0) + 1
        if seen[w] > 1:
            repeats += 1

    return {
        "num_exclamations": num_exclamations,
        "num_questions": num_questions,
        "uppercase_ratio": round(uppercase_ratio, 4),
        "repeated_word_count": repeats,
        "avg_word_len": round(np.mean([len(w) for w in words]) if words else 0.0, 3),
        "char_len": len(text),
    }


