# ai-engine/app/utils/scoring.py

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


def safe_percentage(part: float | int, whole: float | int) -> float:
    """
    Safely compute percentage value.

    Returns:
        0.0 when denominator is zero or invalid
    """
    try:
        numerator = float(part)
        denominator = float(whole)
    except (TypeError, ValueError):
        return 0.0

    if denominator <= 0:
        return 0.0

    return (numerator / denominator) * 100.0


def clamp_score(
    value: float | int,
    minimum: int = 0,
    maximum: int = 100,
) -> int:
    """
    Clamp a score into a bounded integer range.
    """
    try:
        numeric = int(round(float(value)))
    except (TypeError, ValueError):
        numeric = minimum

    return max(minimum, min(maximum, numeric))


def normalize_score(
    value: float | int,
    *,
    source_min: float = 0.0,
    source_max: float = 100.0,
    target_min: int = 0,
    target_max: int = 100,
) -> int:
    """
    Normalize a score from one range into another.
    """
    try:
        numeric = float(value)
        src_min = float(source_min)
        src_max = float(source_max)
    except (TypeError, ValueError):
        return target_min

    if src_max <= src_min:
        return target_min

    ratio = (numeric - src_min) / (src_max - src_min)
    normalized = target_min + ratio * (target_max - target_min)
    return clamp_score(normalized, target_min, target_max)


def weighted_average(
    values: Mapping[str, float | int],
    weights: Mapping[str, float | int],
    *,
    default: float = 0.0,
) -> float:
    """
    Compute weighted average across matching keys.

    Only keys present in both mappings are used.
    Non-positive weights are ignored.
    """
    total = 0.0
    weight_sum = 0.0

    for key, raw_value in values.items():
        if key not in weights:
            continue

        try:
            value = float(raw_value)
            weight = float(weights[key])
        except (TypeError, ValueError):
            continue

        if weight <= 0:
            continue

        total += value * weight
        weight_sum += weight

    if weight_sum <= 0:
        return float(default)

    return total / weight_sum


def score_band(
    score: float | int,
    bands: Mapping[str, Tuple[int, int]],
    *,
    default: str = "UNKNOWN",
) -> str:
    """
    Resolve a score band from a numeric score and band ranges.

    Example:
        bands = {
            "LOW": (0, 39),
            "MEDIUM": (40, 69),
            "HIGH": (70, 100),
        }
    """
    numeric = clamp_score(score, 0, 100)

    for label, (low, high) in bands.items():
        if low <= numeric <= high:
            return label

    return default


def overlap_count(
    left: Iterable[str],
    right: Iterable[str],
    *,
    case_sensitive: bool = False,
) -> int:
    """
    Count unique overlap between two string iterables.
    """
    left_set = _normalize_string_set(left, case_sensitive=case_sensitive)
    right_set = _normalize_string_set(right, case_sensitive=case_sensitive)
    return len(left_set & right_set)


def overlap_ratio(
    left: Iterable[str],
    right: Iterable[str],
    *,
    case_sensitive: bool = False,
) -> float:
    """
    Compute overlap ratio relative to the right-hand side set size.

    Commonly useful for:
    - matched keywords / target keywords
    """
    left_set = _normalize_string_set(left, case_sensitive=case_sensitive)
    right_set = _normalize_string_set(right, case_sensitive=case_sensitive)

    if not right_set:
        return 0.0

    return len(left_set & right_set) / len(right_set)


def jaccard_similarity(
    left: Iterable[str],
    right: Iterable[str],
    *,
    case_sensitive: bool = False,
) -> float:
    """
    Compute Jaccard similarity between two string collections.
    """
    left_set = _normalize_string_set(left, case_sensitive=case_sensitive)
    right_set = _normalize_string_set(right, case_sensitive=case_sensitive)

    union = left_set | right_set
    if not union:
        return 0.0

    intersection = left_set & right_set
    return len(intersection) / len(union)


def score_delta(before: float | int, after: float | int) -> int:
    """
    Compute rounded score delta: after - before.
    """
    try:
        before_value = float(before)
        after_value = float(after)
    except (TypeError, ValueError):
        return 0

    return int(round(after_value - before_value))


def rank_scores(
    items: Sequence[Mapping[str, Any]],
    *,
    score_key: str = "score",
    descending: bool = True,
) -> List[Dict[str, Any]]:
    """
    Return a new list of dictionaries sorted by numeric score key.
    Invalid/missing scores are treated as negative infinity for descending
    and positive infinity for ascending.
    """
    def sort_key(item: Mapping[str, Any]) -> float:
        try:
            return float(item.get(score_key, 0))
        except (TypeError, ValueError):
            return float("-inf") if descending else float("inf")

    return [dict(item) for item in sorted(items, key=sort_key, reverse=descending)]


def top_n_scores(
    items: Sequence[Mapping[str, Any]],
    *,
    n: int = 5,
    score_key: str = "score",
    descending: bool = True,
) -> List[Dict[str, Any]]:
    """
    Return top N scored items.
    """
    if n <= 0:
        return []

    return rank_scores(items, score_key=score_key, descending=descending)[:n]


def average(values: Iterable[float | int], *, default: float = 0.0) -> float:
    """
    Compute numeric average safely.
    """
    numeric_values: List[float] = []

    for value in values:
        try:
            numeric_values.append(float(value))
        except (TypeError, ValueError):
            continue

    if not numeric_values:
        return float(default)

    return sum(numeric_values) / len(numeric_values)


def coverage_score(
    matched_items: Iterable[str],
    target_items: Iterable[str],
    *,
    multiplier: float = 100.0,
    case_sensitive: bool = False,
) -> float:
    """
    Compute simple coverage score.

    Equivalent to overlap ratio scaled by multiplier.
    """
    ratio = overlap_ratio(
        matched_items,
        target_items,
        case_sensitive=case_sensitive,
    )
    return ratio * multiplier


def dimension_score_summary(
    dimension_scores: Mapping[str, float | int],
) -> Dict[str, Any]:
    """
    Produce a lightweight summary for dimension-style scores.

    Returns:
        {
            "average": ...,
            "highest_dimension": ...,
            "highest_score": ...,
            "lowest_dimension": ...,
            "lowest_score": ...
        }
    """
    cleaned: Dict[str, float] = {}

    for key, value in dimension_scores.items():
        try:
            cleaned[str(key)] = float(value)
        except (TypeError, ValueError):
            continue

    if not cleaned:
        return {
            "average": 0.0,
            "highest_dimension": "",
            "highest_score": 0.0,
            "lowest_dimension": "",
            "lowest_score": 0.0,
        }

    highest_dimension = max(cleaned, key=cleaned.get)
    lowest_dimension = min(cleaned, key=cleaned.get)

    return {
        "average": average(cleaned.values()),
        "highest_dimension": highest_dimension,
        "highest_score": cleaned[highest_dimension],
        "lowest_dimension": lowest_dimension,
        "lowest_score": cleaned[lowest_dimension],
    }


def _normalize_string_set(
    values: Iterable[str],
    *,
    case_sensitive: bool,
) -> set[str]:
    result: set[str] = set()

    for value in values:
        if value is None:
            continue

        cleaned = str(value).strip()
        if not cleaned:
            continue

        normalized = cleaned if case_sensitive else cleaned.lower()
        result.add(normalized)

    return result