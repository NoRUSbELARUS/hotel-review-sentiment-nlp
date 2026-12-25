"""Text vectorizers shared by training and inference.

All preprocessing lives inside a scikit-learn Pipeline so that training and
serving apply exactly the same tokenization and weighting.
"""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline


def make_word_vectorizer(max_features: int = 40_000) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=max_features,
        sublinear_tf=True,
        strip_accents="unicode",
        token_pattern=r"(?u)\b\w+\b",
    )


def make_char_vectorizer(max_features: int = 40_000) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=max_features,
        sublinear_tf=True,
        lowercase=True,
    )


def make_text_features(include_char: bool = False) -> FeatureUnion | TfidfVectorizer:
    """Return the feature extractor (word-only or word + character n-grams)."""
    if not include_char:
        return make_word_vectorizer()
    return FeatureUnion([
        ("word", make_word_vectorizer()),
        ("char", make_char_vectorizer()),
    ])


def make_pipeline(estimator: object, include_char: bool = False) -> Pipeline:
    return Pipeline([("tfidf", make_text_features(include_char)), ("clf", estimator)])
