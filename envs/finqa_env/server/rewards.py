# envs/finqa_env/server/rewards.py
"""
Reward computation for the FinQA environment.

Uses fuzzy numerical matching to compare predicted answers against ground truth.
Handles various formats: \boxed{}, percentages, fractions, decimals.
"""

import re
from collections.abc import Iterator
from fractions import Fraction
from typing import Optional, Tuple


_BOXED_ANSWER = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})+)\}")


def extract_boxed_answer(text: str) -> Optional[str]:
    """
    Extract answer from \boxed{...} format.

    Args:
        text: Text potentially containing \boxed{answer}

    Returns:
        The extracted answer or None if not found
    """
    match = _BOXED_ANSWER.search(text)
    if match:
        return match.group(1).strip()
    return None


def extract_all_boxed_answers(text: str) -> list:
    """
    Extract all answers from \boxed{...} format.

    Args:
        text: Text potentially containing multiple \boxed{answer}

    Returns:
        List of extracted answers
    """
    matches = _BOXED_ANSWER.findall(text)
    return [m.strip() for m in matches]


_TEXT_ANNOTATION = re.compile(r"\\text\{([^}]*)\}")


_PERIOD_LABEL = re.compile(
    r"(?:Q(?:uarter)?\s*[1-4]|(?:FY|Fiscal\s+Year)\s*(?:\d{2}|\d{4}))", re.I
)


def _is_period_label(text: str) -> bool:
    return bool(_PERIOD_LABEL.fullmatch(_TEXT_ANNOTATION.sub(r"\1", text).strip()))


def _strip_number_annotations(text: str) -> str:
    """Remove LaTeX units and currency marks before interpreting the sign."""
    # Removing the label from a quarter or fiscal year would manufacture
    # a numeric answer. Preserve the displayed label in every scoring path.
    if _is_period_label(text):
        return _TEXT_ANNOTATION.sub(r"\1", text)
    text = _TEXT_ANNOTATION.sub("", text)
    return text.replace("\\$", "").replace("$", "").strip()


def parse_number(text: str, convert_percent: bool = True) -> Optional[float]:
    """
    Parse a string into a float, handling various formats.

    Handles:
    - Plain numbers: "6.118", "-3.14"
    - Percentages: "20.9%", "20.9 %"
    - Fractions: "1/2", "3/4"
    - Thousands separators: "1,234.56"
    - Negative numbers in parens: "(100)"

    Args:
        text: String to parse
        convert_percent: If True, divide percentages by 100. If False, just strip the % sign.

    Returns:
        Float value or None if parsing fails
    """
    if text is None:
        return None

    text = text.strip()

    if not text:
        return None

    try:
        text = _strip_number_annotations(text)

        # Handle percentage (including LaTeX escaped \%)
        if "%" in text or "\\%" in text:
            text = text.replace("\\%", "").replace("%", "").strip()
            if convert_percent:
                return float(text.replace(",", "")) / 100
            else:
                return float(text.replace(",", ""))

        # Handle parentheses for negative numbers
        if text.startswith("(") and text.endswith(")"):
            text = "-" + text[1:-1]

        # Handle fractions (e.g., "1/2", "3/4")
        if "/" in text and not text.startswith("-"):
            try:
                return float(Fraction(text))
            except (ValueError, ZeroDivisionError):
                pass

        # Handle negative fractions
        if text.startswith("-") and "/" in text:
            try:
                return -float(Fraction(text[1:]))
            except (ValueError, ZeroDivisionError):
                pass

        # Remove thousands separators and parse
        text = text.replace(",", "")
        return float(text)

    except (ValueError, TypeError):
        return None


def normalize_answer(
    answer: str, convert_percent: bool = True
) -> Tuple[Optional[float], str]:
    """
    Normalize an answer string to a comparable format.

    Args:
        answer: Raw answer string
        convert_percent: If True, divide percentages by 100. If False, just strip the % sign.

    Returns:
        Tuple of (parsed_number, cleaned_string)
    """
    if answer is None:
        return None, ""

    # Try to extract from \boxed{} first
    boxed = extract_boxed_answer(answer)
    if boxed:
        answer = boxed

    # Clean up whitespace
    answer = answer.strip()

    # Try to parse as number
    num = parse_number(answer, convert_percent)

    return num, answer.lower()


def extract_numbers_from_multi_value(text: str) -> list:
    """
    Extract all numbers from a comma/semicolon separated string.
    Handles formats like "2022: 0.933, 2023: 0.930" or "0.933, 0.931, 0.930".
    """
    parts = _split_multi_value(text)
    return [num for _, num in parts]


# Labels may contain metric names, markup and quarters. Do not consume
# another year or numeric value as part of a descriptor.
_DESCRIPTOR = re.compile(r"(?:[^\d,:;]|(?<=[Qq])[1-4](?!\d))*")
_YEAR_LABEL = re.compile(
    r"(?<!\d)(20\d{2})(?:\s*(?:\\rightarrow|\\to|→|->|−>|-+|–|to)\s*(20\d{2}))?"
    # Both "2024 EPS: 3" and "2024: EPS: 3" have a single labeled amount.
    rf"(?!\d)(?:{_DESCRIPTOR.pattern}:)+"
)
_LATEX_SPACE = re.compile(
    r"\\(?:[,;:! ]|(?:q?quad|thinspace|medspace|thickspace|enspace)\b)"
)
_SEPARATOR = re.compile(r"\\?[,;]\s*")


def _plain_values(text: str) -> Iterator[tuple[Optional[str], str]]:
    """Keep each year with the text up to the next label or delimiter."""
    for part in _SEPARATOR.split(text):
        part = part.replace("\\ ", " ").strip()
        if not part:
            continue
        labels = list(_YEAR_LABEL.finditer(part))
        if not labels:
            yield None, part.rpartition(":")[2].strip()
            continue

        for i, label in enumerate(labels):
            start, end = label.groups()
            key = f"{start} to {end}" if end else start
            stop = labels[i + 1].start() if i + 1 < len(labels) else len(part)
            value = part[label.end() : stop].strip()
            yield key, re.sub(r"\s+and$", "", value)


# LaTeX inline math and sized delimiters are formatting. Bare parentheses
# remain significant for accounting negatives, even around a math expression.
_MATH_PAREN = re.compile(r"\\(?:(?:left|right|[bB]igg?[lr]?)\s*)?[()]")


def _negative_box(prefix: str, suffix: str) -> bool:
    """Recognize a leading minus or accounting parentheses around a box."""
    prefix = _MATH_PAREN.sub("", prefix)
    prefix = re.sub(
        r"(?:\s|\\?[$€£¥]|\b(?:USD|EUR|GBP))+$",
        "",
        prefix.replace("\\ ", " "),
        flags=re.I,
    )
    if re.search(r"(?:[-−]|\bminus)$", prefix, re.I):
        return True
    # Allow units and percent marks before the closing parenthesis, but
    # never borrow a parenthesis from a later amount or year label.
    return prefix.endswith("(") and bool(
        re.match(r"[^(),;:\d]*\)", _MATH_PAREN.sub("", _LATEX_SPACE.sub(" ", suffix)))
    )


# A quantity followed by a unit is still an answer ("9 million"). A note
# such as "rounded to 2 decimals" is not an additional numeric claim.
_AMOUNT_START = re.compile(
    r"(?:[+\-−(~≈\s]|(?:about|around|roughly|approximately|minus)\b|approx\.?"
    r"|units?|thousand|million|billion|trillion|(?:[a-z]{1,3})?\\?[$€£¥]|USD|EUR|GBP)*\.?\d",
    re.I,
)


def _starts_with_amount(value: str) -> bool:
    if _is_period_label(value):
        return False
    # A wrapper may hold the amount itself or a unit preceding the amount.
    return bool(
        _AMOUNT_START.match(_TEXT_ANNOTATION.sub(r"\1", value))
        or _AMOUNT_START.match(_TEXT_ANNOTATION.sub("", value))
    )


def _box_gap(text: str) -> str:
    """Keep LaTeX separators next to plain amounts, but join sign and label fragments."""

    # In "3\; 2023: \boxed{7}" the first number is a separate answer.
    # In "2023: -\,\boxed{7}" the only digits outside the box are a label.
    def has_amount(field: str) -> bool:
        # Preserve numeric claims even if a trailing unit prevents parsing.
        return any(_starts_with_amount(value) for _, value in _plain_values(field))

    fields = re.split(r"(\\?[,;])", text)
    for i in range(1, len(fields), 2):
        if not fields[i].startswith("\\"):
            continue
        left, right = fields[i - 1], fields[i + 1]
        # Digits in a label such as "Q1 2024:" are not a separate value.
        # A space immediately after the colon belongs to the same claim.
        if left.rstrip().endswith(":"):
            continue
        if has_amount(left) or (not _YEAR_LABEL.search(right) and has_amount(right)):
            fields[i] = ","
    return _LATEX_SPACE.sub(" ", "".join(fields))


def _labeled_values(
    text: str,
    *,
    boxes_only: bool = False,
    ignore_prose: bool = False,
    ignore_period_notes: bool = False,
) -> list[tuple[Optional[str], str]]:
    """Pair each box with its label without losing claims outside the box."""
    if ":" in text:
        text = _strip_thousands_separators(text)

    results = []

    def add_unboxed(part: str) -> None:
        for year, value in _plain_values(part):
            if ignore_period_notes and not year and _is_period_label(value):
                continue
            if (
                not ignore_prose
                or year
                or _starts_with_amount(value)
                or parse_number(value) is not None
            ):
                results.append((year, value))

    start = 0
    for box in _BOXED_ANSWER.finditer(text):
        gap = _box_gap(text[start : box.start()])
        *parts, prefix = _SEPARATOR.split(gap)
        if start and parts and not _YEAR_LABEL.search(parts[0]):
            # Ignore units and punctuation immediately after the previous box.
            parts = parts[1:]
        if not boxes_only:
            for part in parts:
                add_unboxed(part)

        # Currency, units and prose may separate a label from its box.
        # A numeric value before the box is a separate claim.
        outer = None
        outer_value_prefix = prefix
        if _YEAR_LABEL.search(prefix):
            claims = list(_plain_values(prefix))
            if _DESCRIPTOR.fullmatch(claims[-1][1]):
                outer, outer_value_prefix = claims.pop()
            if not boxes_only:
                results.extend(claims)

        if ":" in box[1] or _SEPARATOR.search(_strip_thousands_separators(box[1])):
            inner = list(_plain_values(box[1]))
        else:
            inner = [(None, box[1].strip())]

        # An identical inner and outer year describes a single amount.
        if outer and (len(inner) != 1 or inner[0][0] not in (None, outer)):
            results.append((outer, ""))
        elif len(inner) == 1:
            year, amount = inner[0]
            # Apply the sign to the extracted amount. normalize_answer strips
            # everything outside a box, including a sign placed before it.
            if _negative_box(outer_value_prefix, text[box.end() :]):
                # Repeated negative markers describe one negative amount.
                # Keep the magnitude as text for fraction and percent handling.
                amount = _strip_number_annotations(amount)
                if amount.startswith("(") and amount.endswith(")"):
                    amount = amount[1:-1].strip()
                amount = "-" + amount.lstrip("+-−").strip()
            inner = [(outer or year, amount)]
        results.extend(inner)
        start = box.end()

    if boxes_only:
        return results

    tail = _box_gap(text[start:]) if start else text
    suffix, *parts = _SEPARATOR.split(tail)
    if not start or _YEAR_LABEL.search(suffix):
        add_unboxed(suffix)
    for part in parts:
        add_unboxed(part)
    return results


def _split_multi_value(text: str) -> list:
    """Extract (optional year, number) pairs from a multi-value answer."""
    results = []
    for key, value in _labeled_values(text):
        num, _ = normalize_answer(value)
        if num is not None:
            results.append((key, num))
        elif key is not None or _starts_with_amount(value):
            # Dropping a malformed entry could hide an extra amount or year.
            return []
    return results


def _align_by_year(predicted: list, truth: list) -> list:
    """Align unique year keys, keeping unlabeled entries positional."""
    years = [year for year, _ in truth]
    if None in years or len(set(years)) != len(years):
        # Repeated years (e.g. quarterly answers) cannot identify individual values.
        return predicted
    if len(predicted) != len(years):
        return []

    if any(year is None for year, _ in predicted):
        # A partial label must agree with the position it describes.
        if any(
            year and year != expected for (year, _), expected in zip(predicted, years)
        ):
            return []
        return predicted

    by_year = dict(predicted)
    if by_year.keys() != set(years):
        # Duplicate or unknown labels must not fall back to positional scoring.
        return []
    return [(year, by_year[year]) for year in years]


def _strip_thousands_separators(text: str) -> str:
    """Drop commas between digit groups, so "-3,514" stays one value when splitting."""
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)


def compare_single_values(
    pred_num: Optional[float],
    truth_num: Optional[float],
    pred_str: str,
    truth_str: str,
    tolerance: float = 0.01,
    max_absolute_diff: float = 1.0,
) -> bool:
    """Compare two single values."""
    # If both are numbers, compare numerically with tolerance
    if pred_num is not None and truth_num is not None:
        # Handle zero case
        if truth_num == 0:
            return abs(pred_num) < 0.001

        # Calculate both errors
        abs_diff = abs(pred_num - truth_num)
        relative_error = abs_diff / abs(truth_num)

        # BOTH conditions must pass
        return relative_error <= tolerance and abs_diff <= max_absolute_diff

    # If one is a number and other isn't, not equal
    if (pred_num is None) != (truth_num is None):
        return False

    # Fall back to string comparison
    return pred_str == truth_str


def _values_match(
    pred_values: list,
    truth_values: list,
    tolerance: float,
    max_absolute_diff: float,
) -> bool:
    """Compare predicted values with ground truth values pairwise, in order."""
    if len(pred_values) != len(truth_values):
        return False

    for pred_val, truth_val in zip(pred_values, truth_values):
        pred_num, pred_str = normalize_answer(pred_val)
        truth_num, truth_str = normalize_answer(truth_val)

        if not compare_single_values(
            pred_num, truth_num, pred_str, truth_str, tolerance, max_absolute_diff
        ):
            # Fallback: try without % conversion (for percentage points like "4.5%" vs "4.5")
            pred_num_no_pct, _ = normalize_answer(pred_val, convert_percent=False)
            if not compare_single_values(
                pred_num_no_pct,
                truth_num,
                pred_str,
                truth_str,
                tolerance,
                max_absolute_diff,
            ):
                return False

    return True


def compute_reward(
    predicted: str,
    ground_truth: str,
    tolerance: float = 0.01,
    max_absolute_diff: float = 1.0,
) -> float:
    """
    Compute reward based on answer correctness.

    Uses fuzzy numerical matching with BOTH relative and absolute tolerance checks.
    A prediction is correct only if it passes BOTH conditions.

    Handles multiple values (e.g., ground truth with multiple \boxed{} values).

    Args:
        predicted: The predicted answer from the agent
        ground_truth: The expected correct answer
        tolerance: Relative tolerance for numerical comparison (default 1%)
        max_absolute_diff: Maximum absolute difference allowed (default 1.0)

    Returns:
        1.0 if correct, 0.0 if incorrect
    """
    # Check for multiple boxed answers in ground truth
    truth_boxed = extract_all_boxed_answers(ground_truth)

    if len(truth_boxed) > 1:
        pred_text = predicted.strip()
        # Only boxes define reference answers. Preserve their labels and
        # signs, but do not count surrounding notes as additional values.
        truth_pairs = _labeled_values(ground_truth, boxes_only=True)
        pred_pairs = _labeled_values(pred_text)
        if len(pred_pairs) > len(truth_boxed):
            # Filter notes while we can still distinguish them from boxed answers.
            pred_pairs = _labeled_values(
                pred_text,
                ignore_prose=all(
                    normalize_answer(v)[0] is not None for _, v in truth_pairs
                ),
                ignore_period_notes=not any(
                    _is_period_label(v) for _, v in truth_pairs
                ),
            )
        if len(truth_pairs) == len(truth_boxed) and all(k for k, _ in truth_pairs):
            truth_boxed = [value for _, value in truth_pairs]
            if any(k for k, _ in pred_pairs):
                aligned = _align_by_year(pred_pairs, truth_pairs)
                values = [value for _, value in aligned]
                return float(
                    _values_match(values, truth_boxed, tolerance, max_absolute_diff)
                )

        # Unlabeled boxes are positional, but extracting their contents again
        # would discard any signs already recovered from outside the boxes.
        if _BOXED_ANSWER.search(pred_text) and len(pred_pairs) == len(truth_boxed):
            values = [value for _, value in pred_pairs]
            return float(
                _values_match(values, truth_boxed, tolerance, max_absolute_diff)
            )

        # Positional answers can contain thousands separators or their own boxes.
        candidates = [
            re.split(r"[,;]\s*", pred_text),
            re.split(r"[,;]\s*", _strip_thousands_separators(pred_text)),
            extract_all_boxed_answers(pred_text),
        ]
        if any(
            _values_match(
                [value.split(":", 1)[-1] for value in pred_values],
                truth_boxed,
                tolerance,
                max_absolute_diff,
            )
            for pred_values in candidates
        ):
            return 1.0
        return 0.0

    truth_num, truth_str = normalize_answer(ground_truth)
    # Validate the entire reply before a matching first box can earn credit
    # through the single-value string comparison.
    if len(truth_boxed) == 1 and truth_num is None:
        truth_pairs = _split_multi_value(truth_boxed[0])
        if len(truth_pairs) > 1:
            pred_pairs = _align_by_year(_split_multi_value(predicted), truth_pairs)
            if len(pred_pairs) != len(truth_pairs):
                return 0.0
            for (_, p), (_, t) in zip(pred_pairs, truth_pairs):
                abs_diff = abs(p - t)
                rel_err = (
                    abs_diff / abs(t) if t != 0 else (0 if p == 0 else float("inf"))
                )
                if not (rel_err <= tolerance and abs_diff <= max_absolute_diff):
                    return 0.0
            return 1.0

    pred_num, pred_str = normalize_answer(predicted)

    if compare_single_values(
        pred_num, truth_num, pred_str, truth_str, tolerance, max_absolute_diff
    ):
        return 1.0

    pred_num_no_pct, _ = normalize_answer(predicted, convert_percent=False)
    if compare_single_values(
        pred_num_no_pct, truth_num, pred_str, truth_str, tolerance, max_absolute_diff
    ):
        return 1.0

    return 0.0
