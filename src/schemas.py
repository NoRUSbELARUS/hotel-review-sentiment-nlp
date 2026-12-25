"""Pydantic schemas for the sentiment API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ReviewInput(BaseModel):
    review: str = Field(..., min_length=10, max_length=20_000,
                        description="Raw hotel review text")


class AspectSentiment(BaseModel):
    aspect: str
    sentiment: Literal["positive", "negative", "neutral"]
    score: int
    mentions: int
    evidence: str


class PredictionOutput(BaseModel):
    sentiment: Literal["positive", "negative"]
    positive_probability: float
    threshold: float
    predicted_stars: int
    aspects: list[AspectSentiment]
    model: str
