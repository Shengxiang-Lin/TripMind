"""Candidate-set score normalization, independent of model dependencies."""
from __future__ import annotations

import math
from typing import Sequence


def normalize_candidate_scores(raw_scores: Sequence[float]) -> list[float]:
    values = [float(x) for x in raw_scores]
    if not values:
        return []
    if len(values) == 1:
        return [0.5]
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / len(values)
    std = math.sqrt(variance)
    if std < 1e-8:
        return [0.5 for _ in values]
    return [1.0 / (1.0 + math.exp(-(x - mean) / std)) for x in values]
