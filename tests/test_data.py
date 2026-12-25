"""Tests for dataset loading, label construction and splitting."""

from src.data import (
    NEUTRAL_STARS,
    REVIEW_COL,
    SENTIMENT_COL,
    TARGET_COL,
    load_reviews,
    split_binary,
    to_binary,
)


def test_load_reviews_valid():
    df = load_reviews()
    assert len(df) == 20_491
    assert set(df[TARGET_COL].unique()) == {1, 2, 3, 4, 5}
    assert df["Review"].isna().sum() == 0


def test_to_binary_excludes_neutral():
    raw = load_reviews()
    binary = to_binary(raw)
    assert len(binary) == len(raw) - (raw[TARGET_COL] == 3).sum()
    assert NEUTRAL_STARS[0] not in set(binary[TARGET_COL].unique())
    assert set(binary[SENTIMENT_COL].unique()) == {0, 1}


def test_split_preserves_class_balance():
    binary = to_binary(load_reviews())
    train, test = split_binary(binary)
    assert len(train) + len(test) == len(binary)
    assert abs(train[SENTIMENT_COL].mean() - test[SENTIMENT_COL].mean()) < 0.01
    assert set(train[REVIEW_COL]).isdisjoint(set(test[REVIEW_COL]))
