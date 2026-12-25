"""Figures and error analysis produced by training / reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.aspects import aspect_sentiment_by_star, corpus_aspect_summary
from src.data import REVIEW_COL, SENTIMENT_COL, TARGET_COL
from src.features import make_text_features

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
ARTIFACTS = ROOT / "artifacts"

PLOT_PARAMS = {"figure.dpi": 110, "savefig.dpi": 130, "font.size": 10}
plt.rcParams.update(PLOT_PARAMS)


def plot_eda(df: pd.DataFrame, out_dir: Path = FIGURES) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = ["#c0392b", "#e67e22", "#95a5a6", "#27ae60", "#1e8449"]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    counts = df[TARGET_COL].value_counts().sort_index()
    bars = ax.bar(counts.index.astype(str), counts.values, color=colors, width=0.65)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 120, f"{val:,}",
                ha="center", va="bottom", fontsize=9)
    ax.set_title("TripAdvisor Hotel Reviews — star rating distribution")
    ax.set_xlabel("Star rating")
    ax.set_ylabel("Reviews")
    ax.set_ylim(0, counts.max() * 1.13)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "01_rating_distribution.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for star in [1, 2, 4, 5]:
        lengths = df.loc[df[TARGET_COL] == star, REVIEW_COL].str.len()
        ax.hist(lengths, bins=60, range=(0, 3000), alpha=0.45, density=True,
                label=f"{star}★", color=colors[star - 1])
    ax.set_title("Review character length by star rating")
    ax.set_xlabel("Characters (clipped at 3,000)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "02_review_length.png")
    plt.close(fig)


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray,
                   out_dir: Path = FIGURES) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["negative", "positive"])
    ax.set_yticks([0, 1], ["negative", "positive"])
    ax.set_xlabel("Predicted sentiment")
    ax.set_ylabel("True sentiment")
    ax.set_title("Test confusion matrix (tuned threshold)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out_dir / "03_confusion_matrix.png")
    plt.close(fig)


def plot_calibration(y_true: np.ndarray, probs: np.ndarray, brier: float,
                     out_dir: Path = FIGURES) -> None:
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, probs, n_bins=10, strategy="quantile"
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2),
                                   gridspec_kw={"width_ratios": [1.25, 1]})
    ax1.plot([0, 1], [0, 1], "k--", label="perfectly calibrated")
    ax1.plot(mean_predicted_value, fraction_of_positives, "s-",
             color="#2980b9", label=f"model (Brier={brier:.4f})")
    ax1.set_title("Reliability diagram (test set)")
    ax1.set_xlabel("Mean predicted probability")
    ax1.set_ylabel("Fraction of positive reviews")
    ax1.legend(frameon=False, loc="upper left")
    ax1.spines[["top", "right"]].set_visible(False)

    ax2.hist(probs, bins=25, range=(0, 1), color="#2980b9", alpha=0.85)
    ax2.set_title("Predicted probability distribution")
    ax2.set_xlabel("P(positive)")
    ax2.set_ylabel("Reviews")
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "04_calibration.png")
    plt.close(fig)


def plot_aspects(df: pd.DataFrame, summary: dict[str, Any], out_dir: Path = FIGURES) -> None:
    aspects = summary["aspects"]
    names = sorted(aspects, key=lambda a: -(aspects[a]["rating_gap_pos_minus_neg"] or -9))
    gaps = [aspects[a]["rating_gap_pos_minus_neg"] or 0.0 for a in names]
    mentions = [aspects[a]["reviews_mentioned"] for a in names]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    y = np.arange(len(names))
    bars = ax.barh(y, gaps, color=["#27ae60" if g >= 0 else "#c0392b" for g in gaps])
    ax.set_yticks(y, [f"{a} (n={m:,})" for a, m in zip(names, mentions)])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Mean star rating when positive − when negative")
    ax.set_title("Aspect polarity vs. guest rating (lexicon baseline)")
    ax.spines[["top", "right"]].set_visible(False)
    for bar, gap in zip(bars, gaps):
        ax.text(bar.get_width() + (0.05 if gap >= 0 else -0.05), bar.get_y() + bar.get_height() / 2,
                f"{gap:+.2f}", va="center", ha="left" if gap >= 0 else "right", fontsize=8)
    ax.set_xlim(min(gaps) - 1.0, max(gaps) + 1.0)
    fig.tight_layout()
    fig.savefig(out_dir / "05_aspect_rating_gap.png")
    plt.close(fig)

    by_star = aspect_sentiment_by_star(df)
    pivot = by_star.pivot(index="aspect", columns="star", values="negative_share")
    order = sorted(pivot.index, key=lambda a: -(aspects[a]["reviews_mentioned"]))
    pivot = pivot.loc[order]
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    im = ax.imshow(pivot.to_numpy(), cmap="RdYlGn_r", vmin=0.1, vmax=0.85, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), [f"{c}★" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_title("Share of negatively-polarized aspect mentions by star rating")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if val > 0.55 or val < 0.2 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="negative share")
    fig.tight_layout()
    fig.savefig(out_dir / "06_aspect_negative_by_star.png")
    plt.close(fig)


def plot_top_terms(pipeline: object, out_dir: Path = FIGURES) -> list[dict[str, Any]]:
    """Plot the most positive / negative word n-gram coefficients.

    Character n-gram coefficients are excluded from the chart for readability
    (they largely duplicate the word-level signal, e.g. 'great' / ' grea').
    """
    clf = pipeline.named_steps["clf"]
    vec = pipeline.named_steps["tfidf"]
    if hasattr(clf, "calibrated_classifiers_"):
        clf = clf.calibrated_classifiers_[0].estimator
    if not hasattr(clf, "coef_"):
        return []
    names = vec.get_feature_names_out()
    coefs = clf.coef_.ravel()
    word_mask = np.array([str(n).startswith("word__") for n in names])
    word_names = np.array([str(n).replace("word__", "", 1) for n in names[word_mask]])
    word_coefs = coefs[word_mask]
    top_pos = np.argsort(word_coefs)[-15:][::-1]
    top_neg = np.argsort(word_coefs)[:15]

    terms = {
        "positive": [{"term": str(word_names[i]), "weight": round(float(word_coefs[i]), 4)}
                     for i in top_pos],
        "negative": [{"term": str(word_names[i]), "weight": round(float(word_coefs[i]), 4)}
                     for i in top_neg],
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, idx, title, color in [
        (axes[0], top_pos[::-1], "Strongest positive word n-grams", "#27ae60"),
        (axes[1], top_neg[::-1], "Strongest negative word n-grams", "#c0392b"),
    ]:
        ax.barh(range(len(idx)), word_coefs[idx], color=color)
        ax.set_yticks(range(len(idx)), [str(word_names[i]) for i in idx])
        ax.set_title(title)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "07_top_terms.png")
    plt.close(fig)
    return terms


def error_analysis(test_df: pd.DataFrame, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    """Confident mistakes and macro-F1 by review-length quartile."""
    y_true = test_df[SENTIMENT_COL].to_numpy()
    y_pred = (probs >= threshold).astype(int)
    lengths = test_df[REVIEW_COL].str.len().to_numpy()
    quartiles = np.quantile(lengths, [0.25, 0.5, 0.75])
    bins = np.digitize(lengths, quartiles)
    slices = []
    for b in range(4):
        mask = bins == b
        slices.append({
            "quartile": f"Q{b + 1}",
            "char_length_range": [int(lengths[mask].min()), int(lengths[mask].max())],
            "n_reviews": int(mask.sum()),
            "f1": round(float(f1_score(y_true[mask], y_pred[mask], zero_division=0)), 4),
            "precision": round(float(precision_score(y_true[mask], y_pred[mask], zero_division=0)), 4),
            "recall": round(float(recall_score(y_true[mask], y_pred[mask], zero_division=0)), 4),
        })

    def pick(mask: np.ndarray, k: int = 8) -> list[dict[str, Any]]:
        idx = np.flatnonzero(mask)
        idx = idx[np.argsort(np.abs(probs[idx] - threshold))[::-1]][:k]
        return [{
            "stars": int(test_df[TARGET_COL].iloc[i]),
            "probability": round(float(probs[i]), 4),
            "text": str(test_df[REVIEW_COL].iloc[i])[:320],
        } for i in idx]

    return {
        "slices_by_length": slices,
        "confident_false_positives": pick((y_pred == 1) & (y_true == 0)),
        "confident_false_negatives": pick((y_pred == 0) & (y_true == 1)),
    }


def save_aspect_report(df: pd.DataFrame) -> dict[str, Any]:
    report = corpus_aspect_summary(df)
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "aspects.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_aspects(df, report)
    return report
