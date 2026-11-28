"""Transparent parsing, cleaning, and feature-availability checks."""

from __future__ import annotations

import math
import re
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .config import LABEL_MAP, POST_RENTAL_FIELDS

_HEIGHT_FEET_RE = re.compile(
    r"^\s*(?P<feet>\d+)\s*(?:'|ft|foot|feet)\s*(?P<inches>\d+(?:\.\d+)?)?\s*(?:\"|in|inch|inches)?\s*$",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_WEIGHT_RE = re.compile(
    r"^\s*(?P<value>[-+]?\d+(?:\.\d+)?)\s*"
    r"(?P<unit>lb|lbs|pound|pounds|kg|kgs|kilogram|kilograms)?\s*$",
    re.IGNORECASE,
)
_BUST_RE = re.compile(
    r"^\s*(?P<band>\d{2})\s*(?P<cup>[a-z]+(?:/[a-z]+)?\+?)\s*$",
    re.IGNORECASE,
)

CUP_INDEX = {
    "aa": 0.0,
    "a": 1.0,
    "b": 2.0,
    "c": 3.0,
    "d": 4.0,
    # The source questionnaire contains D+ as a distinct response between D
    # and DD. A half step preserves that information without inventing a new
    # nominal column solely for this common value.
    "d+": 4.5,
    "dd": 5.0,
    "e": 5.0,
    "ddd": 6.0,
    "ddd/e": 6.0,
    "f": 6.0,
    "dddd": 7.0,
    "g": 7.0,
    "h": 8.0,
    "i": 9.0,
    "j": 10.0,
}

RAW_RENAME_MAP = {
    "bust size": "bust_size",
    "rented for": "rented_for",
    "body type": "body_type",
}

# These columns are derived from outcome-time fields during cleaning. Keep the
# raw denylist in central configuration, while guarding the derived aliases at
# the boundary where estimator feature lists are checked.
_DERIVED_POST_RENTAL_FIELDS = frozenset({"rating_num", "review_datetime"})


def _missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        if bool(pd.isna(value)):
            return True
    except (TypeError, ValueError):
        pass
    return not str(value).strip()


def parse_height_inches(value: Any) -> float:
    """Parse feet/inches, explicit inches, or explicit centimetres."""

    if _missing(value):
        return math.nan
    if isinstance(value, (int, float, np.number)) and np.isfinite(value):
        numeric = float(value)
        return numeric if 36.0 <= numeric <= 96.0 else math.nan
    text = str(value).strip().lower().replace("’", "'").replace("″", '"')
    match = _HEIGHT_FEET_RE.match(text)
    if match:
        feet = float(match.group("feet"))
        inches = float(match.group("inches") or 0.0)
        result = 12.0 * feet + inches
        return result if 36.0 <= result <= 96.0 and inches < 12.0 else math.nan
    number_match = _NUMBER_RE.search(text)
    if not number_match:
        return math.nan
    numeric = float(number_match.group())
    if re.search(r"\b(?:cm|centimeters?)\b", text):
        numeric /= 2.54
    elif not re.search(r'(?:\b(?:in|inch(?:es)?)\b|")', text):
        return math.nan
    return numeric if 36.0 <= numeric <= 96.0 else math.nan


def parse_weight_lbs(value: Any) -> float:
    """Parse pounds, converting explicitly marked kilograms to pounds."""

    if _missing(value):
        return math.nan
    if isinstance(value, (int, float, np.number)) and np.isfinite(value):
        numeric = float(value)
    else:
        match = _WEIGHT_RE.fullmatch(str(value).replace(",", ""))
        if not match:
            return math.nan
        numeric = float(match.group("value"))
        unit = (match.group("unit") or "lb").lower()
        if unit in {"kg", "kgs", "kilogram", "kilograms"}:
            numeric *= 2.2046226218
    return numeric if 70.0 <= numeric <= 350.0 else math.nan


def parse_bust_size(value: Any) -> tuple[float, float]:
    """Return `(band, ordinal cup index)` or `(nan, nan)` when malformed."""

    if _missing(value):
        return math.nan, math.nan
    text = re.sub(r"[\s_-]+", "", str(value).lower())
    match = _BUST_RE.match(text)
    if not match:
        return math.nan, math.nan
    band = float(match.group("band"))
    cup = match.group("cup")
    if not 20.0 <= band <= 70.0 or cup not in CUP_INDEX:
        return math.nan, math.nan
    return band, CUP_INDEX[cup]


def normalize_review_text(value: Any) -> str:
    """Conservative whitespace/lowercase normalization for sparse text models."""

    if _missing(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def clean_dataframe(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create typed analysis columns while retaining all auditable raw fields."""

    frame = raw.rename(columns=RAW_RENAME_MAP).copy()
    required = {"fit", "user_id", "item_id", "review_date", "size"}
    missing_columns = sorted(required - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required fields: {missing_columns}")

    frame["fit"] = frame["fit"].astype("string").str.strip().str.lower()
    frame["target"] = frame["fit"].map(LABEL_MAP).astype("Int64")
    frame["review_datetime"] = pd.to_datetime(
        frame["review_date"], errors="coerce", format="mixed"
    )
    for raw_name, clean_name in (
        ("size", "size_num"),
        ("age", "age_num"),
        ("rating", "rating_num"),
    ):
        source = frame[raw_name] if raw_name in frame else pd.Series(np.nan, index=frame.index)
        frame[clean_name] = pd.to_numeric(source, errors="coerce")

    height_source = frame.get("height", pd.Series(np.nan, index=frame.index))
    weight_source = frame.get("weight", pd.Series(np.nan, index=frame.index))
    bust_source = frame.get("bust_size", pd.Series(np.nan, index=frame.index))
    frame["height_inches"] = height_source.map(parse_height_inches).astype(float)
    frame["weight_lbs"] = weight_source.map(parse_weight_lbs).astype(float)
    bust_parsed = bust_source.map(parse_bust_size)
    frame["bust_band"] = bust_parsed.map(lambda pair: pair[0]).astype(float)
    frame["bust_cup_index"] = bust_parsed.map(lambda pair: pair[1]).astype(float)

    # Values outside broad adult/data-domain bounds are treated as malformed,
    # not silently clipped. Raw columns remain available for auditing.
    plausible_bounds = {
        "age_num": (13.0, 100.0),
        "size_num": (0.0, 100.0),
        "rating_num": (0.0, 10.0),
    }
    implausible_counts: dict[str, int] = {}
    for column, (low, high) in plausible_bounds.items():
        mask = frame[column].notna() & ~frame[column].between(low, high)
        implausible_counts[column] = int(mask.sum())
        frame.loc[mask, column] = np.nan

    with np.errstate(divide="ignore", invalid="ignore"):
        frame["bmi"] = 703.0 * frame["weight_lbs"] / frame["height_inches"].pow(2)
    invalid_bmi = frame["bmi"].notna() & ~frame["bmi"].between(10.0, 80.0)
    implausible_counts["bmi"] = int(invalid_bmi.sum())
    frame.loc[invalid_bmi, "bmi"] = np.nan

    for source, flag in (
        ("height_inches", "height_missing"),
        ("weight_lbs", "weight_missing"),
        ("bust_band", "bust_missing"),
        ("age_num", "age_missing"),
    ):
        frame[flag] = frame[source].isna().astype(np.int8)

    for categorical in ("category", "rented_for", "body_type"):
        if categorical not in frame:
            frame[categorical] = pd.Series(pd.NA, index=frame.index, dtype="string")
        frame[categorical] = frame[categorical].astype("string").str.strip().str.lower()
        frame.loc[frame[categorical].isin(["", "nan", "none"]), categorical] = pd.NA
    # One source row uses a more specific spelling for the same high-level
    # occasion. Collapsing it avoids a singleton category without deleting it.
    frame["rented_for"] = frame["rented_for"].replace({"party: cocktail": "party"})

    review_text = frame.get("review_text", pd.Series("", index=frame.index))
    review_summary = frame.get("review_summary", pd.Series("", index=frame.index))
    frame["review_text_normalized"] = review_text.map(normalize_review_text)
    frame["review_summary_normalized"] = review_summary.map(normalize_review_text)
    frame["combined_review_text"] = (
        frame["review_summary_normalized"] + " " + frame["review_text_normalized"]
    ).str.strip()
    frame["review_word_count"] = frame["combined_review_text"].str.split().str.len().fillna(0)

    report = {
        "input_rows": int(len(raw)),
        "valid_label_rows": int(frame["target"].notna().sum()),
        "invalid_label_rows": int(frame["target"].isna().sum()),
        "valid_date_rows": int(frame["review_datetime"].notna().sum()),
        "invalid_date_rows": int(frame["review_datetime"].isna().sum()),
        "implausible_values_set_missing": implausible_counts,
    }
    return frame, report


def eligible_modeling_rows(frame: pd.DataFrame, require_date: bool = True) -> pd.DataFrame:
    """Return valid-target rows, optionally requiring the temporal proxy date."""

    mask = frame["target"].notna()
    if require_date:
        mask &= frame["review_datetime"].notna()
    result = frame.loc[mask].copy()
    result["target"] = result["target"].astype(int)
    return result


def assert_pre_rental_features(features: Iterable[str]) -> None:
    """Reject post-outcome columns from a pre-rental estimator allowlist."""

    selected = set(features)
    forbidden = sorted(selected & (POST_RENTAL_FIELDS | _DERIVED_POST_RENTAL_FIELDS))
    if forbidden:
        raise ValueError(f"Post-rental fields are forbidden in pre-rental models: {forbidden}")
