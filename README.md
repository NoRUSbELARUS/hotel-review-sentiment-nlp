# Hotel Review Sentiment & Aspect Analysis

End-to-end **NLP** project: from imbalanced text classification and probability calibration to interpretable aspect-based insights, served via FastAPI in Docker with CI.

**Task:** predict whether a TripAdvisor hotel review is negative (1–2★) or positive (4–5★), estimate its star rating, and explain *which aspects* (cleanliness, staff, room, location, …) drove the sentiment.

**Dataset:** [TripAdvisor Hotel Reviews](https://www.kaggle.com/datasets/andrewmvd/trip-advisor-hotel-reviews) (public GitHub mirror), **20,491 reviews, 1–5 stars**. Stored in `data/tripadvisor_hotel_reviews.csv`.

## Key design decisions

- **Leakage-safe splits:** exact duplicate texts removed (0 found); stratified 80/20 hold-out on the 5-star label preserves both sentiment balance and star distribution. All model selection and threshold tuning happen on the training split only (5-fold stratified CV), and the test set is evaluated once.
- **Ambiguous labels excluded:** 3-star reviews (2,184) are dropped for the binary task → **18,307 reviews, 17.56% negative**. They remain in the corpus-level aspect report.
- **Imbalance handled properly:** `class_weight="balanced"` inside the estimator + sigmoid calibration via `CalibratedClassifierCV(cv=3)` (rather than naive oversampling), so predicted probabilities are usable for threshold tuning and Brier scoring.
- **All preprocessing in a `Pipeline`:** word (1–2 gram) and optional character (`char_wb` 3–5 gram) TF-IDF with `sublinear_tf` — identical vectorization at train and inference time.
- **CV-based model selection:** 5-fold out-of-fold (OOF) comparison of dummy, ComplementNB, balanced/unweighted Logistic Regression, calibrated LinearSVC, and word+char Logistic Regression. The winner is selected by OOF-tuned macro-F1 with Brier as tie-break; its decision threshold (**0.62**) is tuned on the same OOF predictions to maximize macro-F1.
- **Beyond binary polarity:** an auxiliary 4-class star-rating model (1, 2, 4, 5★) and a transparent, clause-aware aspect-polarity baseline provide more informative outputs than a single label.

## Results (stratified 80/20 hold-out, 3,662 test reviews)

### 5-fold CV on train (out-of-fold predictions)

| Model | ROC-AUC | macro-F1 @ 0.50 | OOF-tuned macro-F1 | Brier |
|---|---:|---:|---:|---:|
| Dummy (most frequent) | 0.5000 | 0.4519 | 0.4519 | 0.1756 |
| ComplementNB | 0.9809 | 0.9076 | 0.9134 | 0.0439 |
| Logistic Regression (balanced) | 0.9884 | 0.9315 | 0.9347 | 0.0398 |
| Logistic Regression | 0.9882 | 0.9072 | 0.9355 | 0.0385 |
| Calibrated LinearSVC (word TF-IDF) | **0.9890** | **0.9343** | **0.9369** | **0.0276** |
| Logistic Regression (word+char TF-IDF) | 0.9886 | 0.9279 | 0.9361 | 0.0306 |

### Final test evaluation

| Model | Threshold | ROC-AUC | PR-AUC | macro-F1 | Precision | Recall | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dummy (most frequent) | 0.50 | 0.5000 | 0.8244 | 0.4519 | 0.8244 | 1.0000 | 0.1756 |
| Calibrated LinearSVC | 0.50 | 0.9896 | 0.9977 | 0.9378 | 0.9750 | 0.9821 | **0.0263** |
| Calibrated LinearSVC (tuned) | **0.62** | **0.9896** | **0.9977** | **0.9379** | **0.9807** | 0.9752 | **0.0263** |

Calibrated LinearSVC beat word+char LogReg on both discrimination (ROC-AUC) and probability quality (Brier 0.0276 vs 0.0306 on OOF), despite using the simpler word-only feature space.

**Star rating model** (word TF-IDF + multinomial Logistic Regression): accuracy **0.6936** vs 0.4945 majority baseline, macro-F1 **0.6512**, MAE **0.3725 stars**, **95.22%** of predictions within ±1 star.

**Aspect insights** (11 aspects, clause-aware lexicon baseline): reviews mentioning *cleanliness* show the widest rating gap between positively- and negatively-polarized mentions (**4.19★ vs 2.09★, Δ = 2.11 stars**), followed by *staff_service* (Δ = 1.75) and *room* (Δ = 1.70), while *location* is the most consistently praised aspect (92.9% positive among polarized mentions, Δ = 0.84). As a sanity check, the number of negatively-polarized aspects per review correlates with star rating at **Spearman ρ = −0.411** (p < 1e-100).

Diagnostics in `artifacts/metrics.json`, `artifacts/error_analysis.json` (macro-F1 by review-length quartile, top confident mistakes, top coefficients) and `figures/01..07_*.png` (calibration reliability diagram, confusion matrix, aspect charts).

> **Limitations:** (1) the source corpus is already lowercased/lemmatized with most punctuation removed, so the model should be retrained on raw text before production use on new sources; (2) no hotel or date identifiers are available, so temporal/geographic drift and per-hotel performance cannot be measured; (3) aspect polarity uses a small curated lexicon with clause boundaries rather than a transformer-based ABSA model, so it is an interpretable baseline, not a state-of-the-art extractor.

## Quickstart

```bash
pip install -r requirements.txt
uvicorn src.app:app --reload
```

Open `http://localhost:8000/docs`, or call the API:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"review":"Excellent staff and a spotless room, but parking was expensive and noisy."}'
```

```json
{
  "sentiment": "positive",
  "positive_probability": 0.9132,
  "threshold": 0.62,
  "predicted_stars": 5,
  "aspects": [
    {"aspect": "cleanliness", "sentiment": "positive", "score": 2, "mentions": 1,
     "evidence": "Excellent staff and a spotless room, but parking was"},
    {"aspect": "parking", "sentiment": "negative", "score": -2, "mentions": 1,
     "evidence": "a spotless room, but parking was expensive and noisy"}
  ],
  "model": "word_tfidf_calibrated_svc"
}
```

(The `aspects` array above is abbreviated; the API returns all detected aspects, including `room`, `staff_service`, `noise` and `price_value` for this review.)

`GET /aspects` returns the corpus-level aspect polarity report.

### Docker

```bash
docker build -t hotel-review-sentiment .
docker run -p 8000:8000 hotel-review-sentiment
```

### Retrain & test

```bash
python -m src.train
python -m pytest -q
```

Notebooks `notebooks/01_eda.ipynb` and `notebooks/02_modeling.ipynb` provide a step-by-step walkthrough.

## Project structure

```text
data/tripadvisor_hotel_reviews.csv   # raw dataset (20,491 rows)
src/data.py                          # loading, label construction, stratified splits
src/features.py                      # word / char TF-IDF vectorizers
src/aspects.py                       # clause-aware aspect & polarity extraction
src/train.py                         # CV selection, calibration, threshold, rating model
src/diagnostics.py                   # figures, error analysis, aspect report
src/app.py, src/schemas.py           # FastAPI service + Pydantic schemas
artifacts/model.joblib               # fitted pipeline + rating model + threshold
artifacts/metrics.json               # CV & test evaluation report
artifacts/error_analysis.json        # slice metrics + confident mistakes
artifacts/aspects.json               # corpus-level aspect summary
figures/01..07_*.png                 # EDA, calibration, confusion, aspects, terms
notebooks/01_eda.ipynb, 02_modeling.ipynb
tests/test_api.py, test_aspects.py, test_data.py   # 13 pytest tests
.github/workflows/ci.yml             # GitHub Actions: pip install + pytest
Dockerfile, requirements.txt
```
