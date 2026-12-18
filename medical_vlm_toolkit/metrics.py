"""Transparent baselines for text and soft-mask comparisons."""

from collections import Counter

import numpy as np


def exact_match(prediction: str, reference: str) -> float:
    """Ignore case and surrounding whitespace but preserve punctuation."""
    return float(prediction.strip().lower() == reference.strip().lower())


def token_f1(prediction: str, reference: str) -> float:
    """Multiset F1 on lowercased, whitespace-separated tokens."""
    predicted = Counter(prediction.lower().split())
    expected = Counter(reference.lower().split())
    total = predicted.total() + expected.total()
    return 2 * (predicted & expected).total() / total if total else 1.0


def weighted_jaccard(a, b) -> float:
    """Soft intersection over union. Two empty supports score zero."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape or not x.size:
        raise ValueError("Mask shapes must be identical and nonempty")
    for mask in (x, y):
        if not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
            raise ValueError("Expected finite values in [0, 1]")
    union = np.maximum(x, y).sum()
    return float(np.minimum(x, y).sum() / union) if union else 0.0
