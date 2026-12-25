"""Interpretable aspect-based sentiment extraction (lexicon baseline).

This module is deliberately rule-based and transparent: it detects recurring
hotel aspects with curated regexes and scores the local token window around each
mention with a small polarity lexicon plus negation handling. It serves two
purposes: (1) business-facing aspect analytics, (2) a sanity check on the
supervised sentiment model. A transformer-based ABSA model would be the next
iteration; see README limitations.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.data import REVIEW_COL, TARGET_COL

WINDOW = 6
MAX_MATCHES_PER_ASPECT = 5
EVIDENCE_MAX_CHARS = 140

ASPECT_PATTERNS: dict[str, str] = {
    "room": r"\b(room|rooms|suite|suites|bed|beds|mattress|pillow|pillows|linen|balcony|view|views)\b",
    "staff_service": r"\b(staff|service|waiter|waitress|reception|desk|concierge|manager|housekeeping|maid|bellman|porter|check[- ]?in|check[- ]?out)\b",
    "location": r"\b(location|located|walking distance|downtown|centre|center|airport|station|subway|metro|neighborhood|neighbourhood|area|beach|sightseeing)\b",
    "cleanliness": r"\b(clean|cleanliness|dirty|dust|dusty|stain|stained|smell|smelly|odor|odour|mould|mold|hair|filthy|spotless|hygiene)\b",
    "food_breakfast": r"\b(breakfast|food|restaurant|dinner|lunch|buffet|bar|coffee|meal|meals|menu|dining|cereal|eggs)\b",
    "price_value": r"\b(price|priced|rate|rates|cost|expensive|cheap|value|money|charge|charged|fee|fees|overpriced|refund|bargain)\b",
    "noise": r"\b(noise|noisy|loud|quiet|soundproof|music|hallway|neighbors|neighbours|traffic)\b",
    "wifi": r"\b(wifi|wi-fi|internet|connection|signal)\b",
    "parking": r"\b(parking|valet|garage)\b",
    "bathroom": r"\b(bathroom|bath|shower|toilet|tub|towels)\b",
    "facilities": r"\b(pool|spa|gym|fitness|sauna|jacuzzi|elevator|lift|shuttle)\b",
}

COMPILED_ASPECTS = {name: re.compile(pattern) for name, pattern in ASPECT_PATTERNS.items()}

POSITIVE_WORDS = frozenset("""
amazing awesome beautiful best breathtaking central charming clean comfortable
courteous cozy delicious efficient excellent exceptional fantastic flawless fresh
friendly generous gorgeous great helpful immaculate lovely luxurious modern nice
outstanding peaceful perfect pleasant polite prime prompt quick recommend
recommended reliable reasonable responsive satisfying smooth spacious spotless
stunning superb tasty thank thanks thankful warm welcoming well wonderful
affordable bargain quiet easy attentive professional good enjoy enjoyed happy
pleased satisfied value comfortable luxurious
""".split())

NEGATIVE_WORDS = frozenset("""
annoying awful bad bland boring broken bugs crowded damp dangerous dirty
disappointed disappointing disgusting disorganized far filthy gross hard horrid
horrible inaccessible inconvenient issue issues leak leaking leaky loud messy
mediocre missing mold mould moldy nasty negligible noisy old outdated overpriced
painful problem problems refused rude rusty slow smelly stale stiff stained
sticky terrible uncomfortable unfriendly unhelpful unsatisfactory unsafe
unwelcome waste worst ants cockroach cold overcharged ignore ignored dismissive
chaos complaint complained delayed disputed ripped expensive costly pricey
""".split())

NEGATORS = frozenset("""
not no never none without neither nor hardly barely cannot can't couldn't
didn't doesn't don't wasn't weren't isn't aren't wouldn't shouldn't won't
""".split())

TOKEN_RE = re.compile(r"[a-z0-9']+")
_SPACE_RE = re.compile(r"\s+")
PUNCT_RE = re.compile(r"[,.;:!?]")
CLAUSE_BREAKERS = frozenset({"but", "however", "although", "though", "yet", "except"})


def _tokenize(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text.lower())]


def _polarity(tokens: list[str], idx: int) -> int:
    """Return +1 / -1 for a sentiment token at idx, flipping under negation."""
    word = tokens[idx]
    base = 0
    if word in POSITIVE_WORDS:
        base = 1
    elif word in NEGATIVE_WORDS:
        base = -1
    if base == 0:
        return 0
    prefix = tokens[max(0, idx - 2):idx]
    if any(tok in NEGATORS for tok in prefix):
        return -base
    return base


def _evidence(tokens: list[tuple[str, int, int]], text: str, start: int, end: int) -> str:
    lo = max(0, start - 3)
    hi = min(len(tokens), end + 3)
    snippet = text[tokens[lo][1]:tokens[hi - 1][2]] if hi > lo else ""
    snippet = _SPACE_RE.sub(" ", snippet).strip()
    if len(snippet) > EVIDENCE_MAX_CHARS:
        snippet = snippet[: EVIDENCE_MAX_CHARS - 3].rstrip() + "..."
    return snippet


def analyze_review(text: str) -> list[dict[str, Any]]:
    """Detect aspects and estimate local sentiment for a single review."""
    lowered = text.lower()
    tokens = _tokenize(text)
    token_words = [t[0] for t in tokens]
    if not tokens:
        return []

    # A clause boundary (punctuation or contrast conjunction) stops window
    # expansion so that praise in one clause cannot cancel a complaint in another.
    boundary_before = [False] * len(tokens)
    for i in range(1, len(tokens)):
        gap = text[tokens[i - 1][2]:tokens[i][1]]
        if token_words[i] in CLAUSE_BREAKERS or PUNCT_RE.search(gap):
            boundary_before[i] = True

    results: list[dict[str, Any]] = []
    for aspect, pattern in COMPILED_ASPECTS.items():
        matches = list(pattern.finditer(lowered))
        if not matches:
            continue
        matches = matches[:MAX_MATCHES_PER_ASPECT]
        score = 0
        mentions = 0
        evidence = ""
        best_abs_score = -1

        for m in matches:
            m_start, m_end = m.start(), m.end()
            overlapping = [
                i for i, (_, ts, te) in enumerate(tokens)
                if ts < m_end and te > m_start
            ]
            if not overlapping:
                continue
            mentions += 1
            first, last = min(overlapping), max(overlapping)
            lo = first
            while lo > 0 and not boundary_before[lo] and first - lo < WINDOW:
                lo -= 1
            hi = last + 1
            while hi < len(tokens) and not boundary_before[hi] and hi - (last + 1) < WINDOW:
                hi += 1
            window_score = sum(_polarity(token_words, i) for i in range(lo, hi))
            window_score = int(np.clip(window_score, -3, 3))
            score += window_score
            if abs(window_score) > best_abs_score:
                best_abs_score = abs(window_score)
                evidence = _evidence(tokens, text, lo, hi)

        if mentions == 0:
            continue
        sentiment = "positive" if score > 0 else "negative" if score < 0 else "neutral"
        results.append({
            "aspect": aspect,
            "sentiment": sentiment,
            "score": int(score),
            "mentions": mentions,
            "evidence": evidence,
        })

    results.sort(key=lambda r: (-abs(r["score"]), -r["mentions"], r["aspect"]))
    return results


def corpus_aspect_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate aspect mentions and polarity across a review dataframe."""
    per_aspect: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "reviews": 0, "positive": 0, "negative": 0, "neutral": 0,
        "ratings": [], "ratings_positive": [], "ratings_negative": [],
    })
    negative_aspect_counts = []

    for review, rating in zip(df[REVIEW_COL], df[TARGET_COL]):
        aspects = analyze_review(str(review))
        neg_count = sum(1 for a in aspects if a["sentiment"] == "negative")
        negative_aspect_counts.append(neg_count)
        for item in aspects:
            rec = per_aspect[item["aspect"]]
            rec["reviews"] += 1
            rec[f"{item['sentiment']}"] += 1
            rec["ratings"].append(int(rating))
            if item["sentiment"] == "positive":
                rec["ratings_positive"].append(int(rating))
            elif item["sentiment"] == "negative":
                rec["ratings_negative"].append(int(rating))

    n_reviews = len(df)
    summary: dict[str, Any] = {}
    for aspect, rec in sorted(per_aspect.items(), key=lambda kv: -kv[1]["reviews"]):
        pos_mean = float(np.mean(rec["ratings_positive"])) if rec["ratings_positive"] else None
        neg_mean = float(np.mean(rec["ratings_negative"])) if rec["ratings_negative"] else None
        polarity_known = rec["positive"] + rec["negative"]
        summary[aspect] = {
            "reviews_mentioned": rec["reviews"],
            "share_of_reviews": round(rec["reviews"] / n_reviews, 4),
            "positive": rec["positive"],
            "negative": rec["negative"],
            "neutral": rec["neutral"],
            "positive_share_of_polar": round(rec["positive"] / polarity_known, 4)
            if polarity_known else None,
            "mean_rating": round(float(np.mean(rec["ratings"])), 3),
            "mean_rating_when_positive": round(pos_mean, 3) if pos_mean is not None else None,
            "mean_rating_when_negative": round(neg_mean, 3) if neg_mean is not None else None,
            "rating_gap_pos_minus_neg": round(pos_mean - neg_mean, 3)
            if pos_mean is not None and neg_mean is not None else None,
        }

    rho, pval = spearmanr(negative_aspect_counts, df[TARGET_COL].to_numpy())
    return {
        "n_reviews": n_reviews,
        "aspects": summary,
        "validation": {
            "spearman_negative_aspects_vs_rating": round(float(rho), 4),
            "p_value": float(f"{pval:.3g}"),
            "note": "Negative correlation expected: more negatively-polarized aspects -> lower star rating.",
        },
    }


def aspect_sentiment_by_star(df: pd.DataFrame) -> pd.DataFrame:
    """Return share of negative aspect mentions within each star bucket."""
    rows = []
    for star in sorted(df[TARGET_COL].unique()):
        subset = df.loc[df[TARGET_COL] == star, REVIEW_COL]
        counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for review in subset:
            for item in analyze_review(str(review)):
                if item["sentiment"] in ("positive", "negative"):
                    counts[item["aspect"]][0 if item["sentiment"] == "negative" else 1] += 1
        for aspect, (neg, pos) in counts.items():
            rows.append({
                "star": int(star), "aspect": aspect,
                "negative_share": round(neg / (neg + pos), 4),
                "mentions": neg + pos,
            })
    return pd.DataFrame(rows)
