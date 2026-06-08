"""Extract numeric answers from agent response text and compare to gold."""

import re


def extract_number(text: str) -> float | str | None:
    """Extract a numeric answer from agent response text.

    Strategy:
    1. If a FINAL_ANSWER tag exists, parse the value immediately following it.
    2. Find all numeric patterns in the text.
    3. If no numbers found, check for yes/no text answers.
    4. Prefer the last non-year number if the last numeric token looks like a year.
    5. If a percentage sign follows the number, convert to decimal (25% -> 0.25).

    Returns float, "yes", "no", or None if no answer found.
    """
    text = text.strip()

    # Prefer explicit final answer tags if present
    final_match = re.search(
        r"(?:final[_\s-]?answer)\s*[:\-]?\s*([-\$]?\d[\d,]*\.?\d*(?:e[+-]?\d+)?(?:\s*%|\s*percent)?)",
        text,
        re.IGNORECASE,
    )
    if final_match:
        candidate = final_match.group(1)
        value = _parse_number_token(candidate)
        if value is not None:
            return value

    # Pattern: optional negative, optional $, at least one digit (with optional commas),
    # optional decimal, optional scientific notation, optional % or "percent"
    pattern = r"-?\$?\d[\d,]*\.?\d*(?:e[+-]?\d+)?(?:\s*%|\s*percent)?"

    matches = re.findall(pattern, text, re.IGNORECASE)
    if not matches:
        # No numbers found -- check for yes/no text answers
        lower = text.lower()
        if re.search(r"\byes\b", lower):
            return "yes"
        if re.search(r"\bno\b", lower):
            return "no"
        return None

    tokens = [m.strip() for m in matches]
    parsed = [(_parse_number_token(t), t) for t in tokens]
    numeric = [(v, t) for v, t in parsed if isinstance(v, float)]
    if not numeric:
        return None

    return _pick_best_numeric(numeric)


def _is_year(val: float) -> bool:
    return val.is_integer() and 1900 <= val <= 2100


def _pick_best_numeric(numeric: list[tuple[float, str]]) -> float:
    """Return the best candidate from parsed numeric tokens, preferring non-year values."""
    last_val, _last_tok = numeric[-1]
    if _is_year(last_val):
        for val, _tok in reversed(numeric[:-1]):
            if not _is_year(val):
                return val
    return last_val


def _parse_number_token(raw: str) -> float | None:
    """Parse a single numeric token that may include $, commas, or %."""
    is_pct = raw.strip().endswith("%") or raw.strip().lower().endswith("percent")
    cleaned = re.sub(r"[,$%]", "", raw)
    cleaned = re.sub(r"\s*percent\s*", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return value / 100.0 if is_pct else value


def parse_gold_answer(raw: float | int | str) -> float | str:
    """Parse a gold executed_answer from the dataset.

    The dataset has executed_answers as floats (100000.0, 0.25) but the sample
    test fixtures have them as strings ("100000", "0.25"). This normalizes both.
    """
    if isinstance(raw, (int, float)):
        return float(raw)
    # String -- try to normalize as number (commas, $, %, "percent")
    if isinstance(raw, str):
        cleaned = raw.strip()
        if re.fullmatch(r"(?i)\s*yes\s*", cleaned):
            return "yes"
        if re.fullmatch(r"(?i)\s*no\s*", cleaned):
            return "no"
        numeric = _parse_number_token(cleaned)
        if numeric is not None:
            return numeric
        return cleaned.lower()
    # Fallback
    return str(raw).strip().lower()


def numbers_match(
    predicted: float | str | None,
    gold: float | str,
    relative_tolerance: float = 0.01,
    absolute_tolerance: float = 0.005,
    is_percentage: bool = False,
) -> bool:
    """Compare predicted answer to gold executed_answer.

    Args:
        predicted: extracted answer from agent response
        gold: gold executed_answer
        relative_tolerance: max relative difference (default 1%)
        absolute_tolerance: max absolute difference for near-zero values
        is_percentage: if True, also try pred/100 vs gold (handles "25%" vs 0.25)
    """
    if predicted is None:
        return False

    # Text answers
    if isinstance(gold, str):
        if isinstance(predicted, str):
            return predicted.lower().strip() == gold.lower().strip()
        return False

    if isinstance(predicted, str):
        return False

    # Direct numeric comparison
    if _within_tolerance(predicted, gold, relative_tolerance, absolute_tolerance):
        return True

    # Percentage scale: agent says 25.0, gold is 0.25
    if is_percentage:
        if _within_tolerance(
            predicted / 100.0, gold, relative_tolerance, absolute_tolerance
        ):
            return True
        if _within_tolerance(
            predicted * 100.0, gold, relative_tolerance, absolute_tolerance
        ):
            return True

    return False


def _within_tolerance(
    predicted: float,
    gold: float,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> bool:
    """Check if predicted is within tolerance of gold."""
    predicted = round(predicted, 3)
    gold = round(gold, 3)
    diff = abs(predicted - gold)

    if abs(gold) <= absolute_tolerance:
        return diff <= absolute_tolerance

    return diff / abs(gold) <= relative_tolerance
