"""Tests for the interpretable aspect extraction."""

from src.aspects import analyze_review, corpus_aspect_summary
from src.data import REVIEW_COL, TARGET_COL, load_reviews


def test_detects_multiple_aspects():
    aspects = {a["aspect"]: a for a in analyze_review(
        "The room was clean and the staff were friendly, but parking was expensive."
    )}
    assert "room" in aspects
    assert "staff_service" in aspects
    assert "parking" in aspects
    assert aspects["staff_service"]["sentiment"] == "positive"
    assert aspects["parking"]["sentiment"] == "negative"


def test_negation_flips_polarity():
    positive = analyze_review("The room was very clean and comfortable.")
    negative = analyze_review("The room was not clean and not comfortable.")
    pos_room = next(a for a in positive if a["aspect"] == "room")
    neg_room = next(a for a in negative if a["aspect"] == "room")
    assert pos_room["sentiment"] == "positive"
    assert neg_room["sentiment"] == "negative"


def test_empty_text():
    assert analyze_review("") == []


def test_corpus_validation_is_negative():
    df = load_reviews().head(400)
    summary = corpus_aspect_summary(df)
    assert summary["validation"]["spearman_negative_aspects_vs_rating"] < 0
