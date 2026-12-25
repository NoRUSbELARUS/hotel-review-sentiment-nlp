"""Smoke and behaviour tests for the sentiment prediction API."""

from fastapi.testclient import TestClient

from src.app import app

client = TestClient(app)

POSITIVE_REVIEW = (
    "Excellent hotel! The staff were friendly and helpful, the room was spotless "
    "and very comfortable, breakfast was delicious and the location was perfect. "
    "We had a wonderful stay and would definitely recommend it."
)

NEGATIVE_REVIEW = (
    "Terrible experience. The room was dirty and noisy, the staff were rude and "
    "unhelpful, the bathroom smelled awful and the breakfast was cold. "
    "Overpriced and definitely not worth the money, do not stay here."
)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_positive_review():
    response = client.post("/predict", json={"review": POSITIVE_REVIEW})
    assert response.status_code == 200
    body = response.json()
    assert body["sentiment"] == "positive"
    assert body["positive_probability"] >= body["threshold"]
    assert body["predicted_stars"] in (1, 2, 4, 5)
    assert any(a["aspect"] in ("staff_service", "room") for a in body["aspects"])


def test_predict_negative_review():
    response = client.post("/predict", json={"review": NEGATIVE_REVIEW})
    assert response.status_code == 200
    body = response.json()
    assert body["sentiment"] == "negative"
    assert body["positive_probability"] < body["threshold"]
    assert any(a["sentiment"] == "negative" for a in body["aspects"])


def test_probability_ordering():
    pos = client.post("/predict", json={"review": POSITIVE_REVIEW}).json()["positive_probability"]
    neg = client.post("/predict", json={"review": NEGATIVE_REVIEW}).json()["positive_probability"]
    assert pos > neg


def test_validation_error_on_short_review():
    response = client.post("/predict", json={"review": "nice"})
    assert response.status_code == 422


def test_aspect_report_endpoint():
    response = client.get("/aspects")
    assert response.status_code == 200
    body = response.json()
    assert body["n_reviews"] == 20_491
    assert "cleanliness" in body["aspects"]
