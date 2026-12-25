"""Train, select and evaluate hotel-review sentiment models.

Run from the project root:
    python -m src.train

Model selection uses 5-fold stratified CV on the training split only; the 20%
hold-out test set is evaluated once at the end. Writes:
    artifacts/model.joblib      (sentiment + rating pipelines, tuned threshold)
    artifacts/metrics.json      (full evaluation report)
    artifacts/error_analysis.json
    artifacts/aspects.json
    figures/01..07_*.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from src.data import (
    RANDOM_STATE,
    REVIEW_COL,
    SENTIMENT_COL,
    TARGET_COL,
    load_reviews,
    split_binary,
    to_binary,
)
from src.diagnostics import (
    ARTIFACTS,
    FIGURES,
    error_analysis,
    plot_calibration,
    plot_confusion,
    plot_eda,
    plot_top_terms,
    save_aspect_report,
)
from src.features import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
THRESHOLD_GRID = np.arange(0.05, 0.96, 0.01)


def tune_threshold_macro_f1(y_true: np.ndarray, probs: np.ndarray) -> float:
    scores = [f1_score(y_true, (probs >= t).astype(int), average="macro") for t in THRESHOLD_GRID]
    return float(THRESHOLD_GRID[int(np.argmax(scores))])


def classification_report(name: str, y_true: np.ndarray, probs: np.ndarray,
                          threshold: float) -> dict[str, Any]:
    y_pred = (probs >= threshold).astype(int)
    return {
        "model": name,
        "threshold": round(threshold, 3),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "f1_positive": round(float(f1_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "balanced_accuracy": round(float(
            (recall_score(y_true, y_pred, zero_division=0)
             + recall_score(1 - y_true, 1 - y_pred, zero_division=0)) / 2
        ), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
    }


def calibration_bins(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> list[dict]:
    edges = np.linspace(0, 1, n_bins + 1)
    bins = np.digitize(probs, edges[1:-1], right=True)
    out = []
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            out.append({
                "bin": f"[{edges[b]:.1f},{edges[b+1]:.1f})",
                "count": int(mask.sum()),
                "mean_predicted": round(float(probs[mask].mean()), 4),
                "observed_positive_rate": round(float(y_true[mask].mean()), 4),
            })
    return out


def cv_oof(pipeline: object, X: pd.Series, y: np.ndarray) -> np.ndarray:
    return cross_val_predict(
        pipeline, X, y, cv=CV, method="predict_proba", n_jobs=1
    )[:, 1]


def main() -> None:
    raw = load_reviews()
    binary = to_binary(raw)
    train_df, test_df = split_binary(binary)

    X_train, y_train = train_df[REVIEW_COL], train_df[SENTIMENT_COL].to_numpy()
    X_test, y_test = test_df[REVIEW_COL], test_df[SENTIMENT_COL].to_numpy()
    prevalence_positive = float(y_train.mean())

    print(f"Loaded {len(raw):,} reviews; binary subset {len(binary):,} "
          f"(negative={int((y_train == 0).sum()) + int((y_test == 0).sum()):,}, "
          f"positive={int((y_train == 1).sum()) + int((y_test == 1).sum()):,})")
    print(f"Train: {len(train_df):,} | Test: {len(test_df):,} "
          f"| positive prevalence: {prevalence_positive:.2%}")

    plot_eda(raw)

    # ---- Stage 1: model selection by 5-fold stratified CV on train only ----
    candidates = {
        "dummy": make_pipeline(DummyClassifier(strategy="most_frequent")),
        "complement_nb": make_pipeline(ComplementNB(alpha=0.3)),
        "logreg_balanced": make_pipeline(LogisticRegression(
            C=2.0, class_weight="balanced", solver="liblinear", max_iter=1000,
            random_state=RANDOM_STATE,
        )),
        "logreg": make_pipeline(LogisticRegression(
            C=2.0, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE,
        )),
        "calibrated_linear_svc": make_pipeline(
            CalibratedClassifierCV(
                LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE),
                cv=3, method="sigmoid",
            ),
        ),
    }
    cv_reports = []
    oofs: dict[str, np.ndarray] = {}
    for name, pipe in candidates.items():
        oof = cv_oof(pipe, X_train, y_train)
        oofs[name] = oof
        rep = classification_report(name, y_train, oof, 0.50)
        rep["oof_tuned_threshold"] = round(tune_threshold_macro_f1(y_train, oof), 3)
        rep["oof_tuned_macro_f1"] = round(float(f1_score(
            y_train, (oof >= rep["oof_tuned_threshold"]).astype(int), average="macro"
        )), 4)
        cv_reports.append(rep)
        print(f"CV {name:24s} ROC-AUC={rep['roc_auc']:.4f}  "
              f"macro-F1={rep['macro_f1']:.4f}  Brier={rep['brier']:.4f}", flush=True)

    # ---- Stage 2: final feature/estimator choice by CV on train only ----
    # Reuse the calibrated-SVC OOF from stage 1 and add a word+char LogReg
    # candidate; both are compared on the same 5 folds before touching test.
    finalists = {
        "word+char_tfidf_logreg": make_pipeline(LogisticRegression(
            C=3.0, solver="liblinear", max_iter=1500, random_state=RANDOM_STATE,
        ), include_char=True),
        "word_tfidf_calibrated_svc": candidates["calibrated_linear_svc"],
    }
    final_cv_reports = []
    final_oofs: dict[str, np.ndarray] = {"word_tfidf_calibrated_svc": oofs["calibrated_linear_svc"]}
    for name, pipe in finalists.items():
        if name not in final_oofs:
            print(f"\n5-fold CV for finalist {name}...", flush=True)
            final_oofs[name] = cv_oof(pipe, X_train, y_train)
        oof = final_oofs[name]
        rep = classification_report(name, y_train, oof, 0.50)
        t = tune_threshold_macro_f1(y_train, oof)
        rep["oof_tuned_threshold"] = round(t, 3)
        rep["oof_tuned_macro_f1"] = round(float(f1_score(
            y_train, (oof >= t).astype(int), average="macro"
        )), 4)
        final_cv_reports.append(rep)
        print(f"  {name:32s} ROC-AUC={rep['roc_auc']:.4f}  "
              f"macro-F1@0.5={rep['macro_f1']:.4f}  "
              f"OOF-tuned macro-F1={rep['oof_tuned_macro_f1']:.4f}  "
              f"Brier={rep['brier']:.4f}", flush=True)

    # Select by out-of-fold tuned macro-F1, break ties by lower Brier score.
    best_name = max(
        final_cv_reports,
        key=lambda r: (r["oof_tuned_macro_f1"], -r["brier"]),
    )["model"]
    final_pipe = finalists[best_name]
    oof_final = final_oofs[best_name]
    final_cv = next(r for r in final_cv_reports if r["model"] == best_name)
    threshold = final_cv["oof_tuned_threshold"]
    print(f"\nSelected by CV: {best_name} | tuned threshold={threshold:.2f}")

    final_pipe.fit(X_train, y_train)
    test_probs = final_pipe.predict_proba(X_test)[:, 1]
    test_dummy = candidates["dummy"].fit(X_train, y_train).predict_proba(X_test)[:, 1]
    test_reports = [
        classification_report("dummy (0.50)", y_test, test_dummy, 0.50),
        classification_report(f"{best_name} (0.50)", y_test, test_probs, 0.50),
        classification_report(f"{best_name} (tuned)", y_test, test_probs, threshold),
    ]
    test_default, test_tuned = test_reports[1], test_reports[2]
    print(f"TEST default  macro-F1={test_default['macro_f1']:.4f} "
          f"ROC-AUC={test_default['roc_auc']:.4f}")
    print(f"TEST tuned    macro-F1={test_tuned['macro_f1']:.4f} "
          f"recall={test_tuned['recall']:.4f} precision={test_tuned['precision']:.4f}")

    # ---- Stage 3: auxiliary 5-star ordinal rating model ----
    rating_pipe = make_pipeline(LogisticRegression(
        C=3.0, max_iter=1000, random_state=RANDOM_STATE,
    ))
    rating_pipe.fit(X_train, train_df[TARGET_COL].to_numpy())
    pred_stars = rating_pipe.predict(X_test)
    true_stars = test_df[TARGET_COL].to_numpy()
    dummy_stars = pd.Series(train_df[TARGET_COL]).mode().iloc[0]
    rating_report = {
        "model": "word_tfidf_multinomial_logreg",
        "classes": sorted(int(c) for c in rating_pipe.classes_),
        "accuracy": round(float(accuracy_score(true_stars, pred_stars)), 4),
        "macro_f1": round(float(f1_score(true_stars, pred_stars, average="macro")), 4),
        "mae_stars": round(float(mean_absolute_error(true_stars, pred_stars)), 4),
        "within_1_star_accuracy": round(float(
            np.mean(np.abs(pred_stars - true_stars) <= 1)
        ), 4),
        "dummy_majority_accuracy": round(float(
            (true_stars == dummy_stars).mean()
        ), 4),
    }
    print(f"Rating model: accuracy={rating_report['accuracy']:.4f} "
          f"MAE={rating_report['mae_stars']:.3f} stars")

    # ---- Diagnostics, error analysis and aspect report ----
    FIGURES.mkdir(exist_ok=True)
    plot_confusion(y_test, (test_probs >= threshold).astype(int))
    plot_calibration(y_test, test_probs, test_tuned["brier"])
    terms = plot_top_terms(final_pipe)
    errors = error_analysis(test_df, test_probs, threshold)
    aspect_report = save_aspect_report(raw)

    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump({
        "pipeline": final_pipe,
        "rating_pipeline": rating_pipe,
        "threshold": threshold,
        "model_name": best_name,
    }, ARTIFACTS / "model.joblib", compress=3)
    (ARTIFACTS / "error_analysis.json").write_text(
        json.dumps(errors, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    metrics = {
        "dataset": "TripAdvisor Hotel Reviews (andrewmvd / Kaggle, 20,491 labeled reviews)",
        "rows_raw": int(len(raw)),
        "rows_binary": int(len(binary)),
        "neutral_3_star_excluded": int((raw[TARGET_COL] == 3).sum()),
        "binary_class_balance": {
            "negative_1_2_star": int((binary[SENTIMENT_COL] == 0).sum()),
            "positive_4_5_star": int((binary[SENTIMENT_COL] == 1).sum()),
            "positive_prevalence": round(float(binary[SENTIMENT_COL].mean()), 4),
        },
        "split": "stratified 80/20 on 5-star label; 5-fold stratified CV on train only",
        "cv_model_selection": {
            "folds": 5,
            "word_tfidf_reports": cv_reports,
            "finalists": final_cv_reports,
            "selection_rule": "max OOF-tuned macro-F1 among finalists; Brier as tie-break",
            "selected": best_name,
        },
        "final_cv": final_cv,
        "threshold_selection": {
            "objective": "macro-F1 on 5-fold out-of-fold train predictions",
            "threshold": round(threshold, 3),
        },
        "test_reports": test_reports,
        "calibration": {
            "brier_score": test_tuned["brier"],
            "bins": calibration_bins(y_test, test_probs),
        },
        "rating_model": rating_report,
        "top_terms": terms,
        "aspect_validation": aspect_report["validation"],
    }
    (ARTIFACTS / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved artifacts to {ARTIFACTS} and figures to {FIGURES}")


if __name__ == "__main__":
    main()
