"""FastAPI service for hotel review sentiment & aspect analysis.

Run locally:
    uvicorn src.app:app --reload
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from fastapi import FastAPI

from src.aspects import analyze_review
from src.schemas import AspectSentiment, PredictionOutput, ReviewInput

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
bundle = joblib.load(ARTIFACTS / "model.joblib")
aspect_summary = json.loads((ARTIFACTS / "aspects.json").read_text(encoding="utf-8"))

app = FastAPI(
    title="Hotel Review Sentiment & Aspect Analyzer",
    version="1.0.0",
    description="TF-IDF + calibrated LinearSVC sentiment model with interpretable aspect extraction.",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": bundle["model_name"]}


@app.post("/predict", response_model=PredictionOutput)
def predict(payload: ReviewInput) -> PredictionOutput:
    text = payload.review
    probability = float(bundle["pipeline"].predict_proba([text])[0, 1])
    threshold = float(bundle["threshold"])
    stars = int(bundle["rating_pipeline"].predict([text])[0])
    aspects = [AspectSentiment(**item) for item in analyze_review(text)]
    return PredictionOutput(
        sentiment="positive" if probability >= threshold else "negative",
        positive_probability=round(probability, 4),
        threshold=round(threshold, 4),
        predicted_stars=stars,
        aspects=aspects,
        model=bundle["model_name"],
    )


@app.get("/aspects")
def aspect_report() -> dict:
    """Corpus-level aspect polarity summary from the full 20,491-review dataset."""
    return aspect_summary
