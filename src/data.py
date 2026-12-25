"""Dataset loading, label construction and leakage-safe splits.

The raw corpus is the public TripAdvisor Hotel Reviews dataset (20,491 reviews,
star ratings 1-5). It is already lowercased/lemmatized by its authors; see README
for the implications for tokenization and model deployment.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "tripadvisor_hotel_reviews.csv"

REVIEW_COL = "Review"
TARGET_COL = "Rating"
SENTIMENT_COL = "sentiment"

POSITIVE_STARS = (4, 5)
NEGATIVE_STARS = (1, 2)
NEUTRAL_STARS = (3,)

RANDOM_STATE = 42


def load_reviews(path: Path | str | None = None) -> pd.DataFrame:
    """Load and validate the raw review corpus."""
    source = Path(path) if path is not None else DATA_PATH
    df = pd.read_csv(source)

    missing = {REVIEW_COL, TARGET_COL} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df[[REVIEW_COL, TARGET_COL]].copy()
    df[REVIEW_COL] = df[REVIEW_COL].astype("string").fillna("").str.strip()
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce").astype("Int64")

    # Drop invalid rows and exact duplicate texts so identical reviews cannot
    # end up in both train and test splits.
    before = len(df)
    df = df.dropna(subset=[TARGET_COL])
    df = df[df[TARGET_COL].between(1, 5)]
    df = df[df[REVIEW_COL].str.len() >= 10]
    df = df.drop_duplicates(subset=[REVIEW_COL], keep="first").reset_index(drop=True)
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    if len(df) == 0:
        raise ValueError("No valid reviews left after cleaning")
    if before != len(df):
        print(f"Cleaning removed {before - len(df):,} rows -> {len(df):,} remaining")
    return df


def to_binary(df: pd.DataFrame) -> pd.DataFrame:
    """Return copies of 1-2* (negative) and 4-5* (positive) reviews.

    3-star reviews are excluded: they are mixed/neutral and would inject label
    noise into a binary sentiment task. Star ratings are kept for diagnostics.
    """
    mask = df[TARGET_COL].isin([*POSITIVE_STARS, *NEGATIVE_STARS])
    out = df.loc[mask, [REVIEW_COL, TARGET_COL]].copy()
    out[SENTIMENT_COL] = (out[TARGET_COL].isin(POSITIVE_STARS)).astype(int)
    return out.reset_index(drop=True)


def split_binary(
    df: pd.DataFrame, test_size: float = 0.20, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified hold-out split stratified on the 5-star target.

    Stratifying on Rating (rather than only on the binary label) preserves both
    the class balance and the star distribution in train and test.
    """
    if SENTIMENT_COL not in df.columns:
        df = to_binary(df)
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[TARGET_COL],
        random_state=random_state,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
