"""Regression tests for transparent cleaning and feature availability."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.config import POST_RENTAL_FIELDS
from src.preprocessing import (
    assert_pre_rental_features,
    clean_dataframe,
    eligible_modeling_rows,
    normalize_review_text,
    parse_bust_size,
    parse_height_inches,
    parse_weight_lbs,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("5' 6\"", 66.0),
        ("5 ft 6 in", 66.0),
        ("5 feet 6 inches", 66.0),
        ("66 in", 66.0),
        ("66 inches", 66.0),
        ("170 cm", 170.0 / 2.54),
        ("170 centimeters", 170.0 / 2.54),
        (66, 66.0),
    ],
)
def test_parse_height_supported_formats(raw: object, expected: float) -> None:
    assert parse_height_inches(raw) == pytest.approx(expected)


@pytest.mark.parametrize(
    "raw",
    [None, pd.NA, "", "unknown", "170", "5' 12\"", "2' 11\"", "250 cm"],
)
def test_parse_height_rejects_missing_malformed_or_implausible(raw: object) -> None:
    assert math.isnan(parse_height_inches(raw))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("130lbs", 130.0),
        ("130 lb", 130.0),
        ("130 pounds", 130.0),
        ("60 kg", 60.0 * 2.2046226218),
        ("60 kilograms", 60.0 * 2.2046226218),
        (150, 150.0),
        ("70lbs", 70.0),
        ("350 lbs", 350.0),
    ],
)
def test_parse_weight_supported_formats_and_inclusive_bounds(
    raw: object, expected: float
) -> None:
    assert parse_weight_lbs(raw) == pytest.approx(expected)


@pytest.mark.parametrize(
    "raw",
    [
        None,
        pd.NA,
        "",
        "heavy",
        "130 stone",
        "weight=130lbs",
        "69lbs",
        "351 lbs",
        "20 kg",
        np.inf,
    ],
)
def test_parse_weight_rejects_missing_malformed_or_out_of_bounds(raw: object) -> None:
    assert math.isnan(parse_weight_lbs(raw))


@pytest.mark.parametrize(
    ("raw", "expected_band", "expected_cup"),
    [
        ("34B", 34.0, 2.0),
        ("32 aa", 32.0, 0.0),
        ("34-D+", 34.0, 4.5),
        ("36dd", 36.0, 5.0),
        ("34ddd/e", 34.0, 6.0),
        ("38 DDD / E", 38.0, 6.0),
        ("36F", 36.0, 6.0),
    ],
)
def test_parse_bust_size_common_and_source_specific_variants(
    raw: object, expected_band: float, expected_cup: float
) -> None:
    band, cup = parse_bust_size(raw)
    assert band == expected_band
    assert cup == expected_cup


@pytest.mark.parametrize(
    "raw",
    [None, pd.NA, "", "34", "B34", "19B", "71B", "34Z", "not a bust size"],
)
def test_parse_bust_size_rejects_missing_or_malformed(raw: object) -> None:
    band, cup = parse_bust_size(raw)
    assert math.isnan(band)
    assert math.isnan(cup)


def test_clean_dataframe_maps_labels_bounds_values_and_normalizes_categories() -> None:
    raw = pd.DataFrame(
        {
            "fit": [" SMALL ", "fit", "Large", "unknown"],
            "user_id": ["u1", "u2", "u3", "u4"],
            "item_id": ["i1", "i2", "i3", "i4"],
            "review_date": ["January 1, 2017"] * 4,
            "size": [4, 6, 8, 10],
            "age": ["13", "100", "12", "101"],
            "height": ["5' 4\"", "170 cm", None, "malformed"],
            "weight": ["70lbs", "350 lbs", "69lbs", "351 lbs"],
            "bust size": ["34d+", "34ddd/e", None, "bad"],
            "category": [" Dress ", "UNSEEN CATEGORY", "", None],
            "rented for": [" Party: Cocktail ", "PARTY", "none", None],
            "body type": [None, "Athletic", "", "None"],
        }
    )

    cleaned, report = clean_dataframe(raw)

    assert len(cleaned) == len(raw)
    assert cleaned.loc[:2, "target"].tolist() == [0, 1, 2]
    assert pd.isna(cleaned.loc[3, "target"])
    assert cleaned.loc[:1, "age_num"].tolist() == [13.0, 100.0]
    assert cleaned.loc[2:, "age_num"].isna().all()
    assert cleaned.loc[:1, "weight_lbs"].tolist() == [70.0, 350.0]
    assert cleaned.loc[2:, "weight_lbs"].isna().all()
    assert cleaned.loc[0, "bust_cup_index"] == 4.5
    assert cleaned.loc[1, "bust_cup_index"] == 6.0
    assert cleaned.loc[0, "category"] == "dress"
    assert cleaned.loc[1, "category"] == "unseen category"
    assert cleaned.loc[2:, "category"].isna().all()
    assert cleaned.loc[:1, "rented_for"].tolist() == ["party", "party"]
    assert cleaned.loc[2:, "rented_for"].isna().all()
    assert pd.isna(cleaned.loc[0, "body_type"])
    assert cleaned.loc[1, "body_type"] == "athletic"
    assert cleaned.loc[2:, "body_type"].isna().all()
    assert cleaned.loc[2:, "weight_missing"].tolist() == [1, 1]
    assert cleaned.loc[2:, "age_missing"].tolist() == [1, 1]
    assert report["input_rows"] == 4
    assert report["valid_label_rows"] == 3
    assert report["invalid_label_rows"] == 1
    assert report["implausible_values_set_missing"]["age_num"] == 2


def test_missing_optional_fields_do_not_trigger_complete_case_deletion() -> None:
    raw = pd.DataFrame(
        {
            "fit": ["fit", "small"],
            "user_id": ["u1", "u2"],
            "item_id": ["i1", "i2"],
            "review_date": ["January 1, 2017", "not-a-date"],
            "size": [8, 10],
        }
    )

    cleaned, _ = clean_dataframe(raw)

    assert len(cleaned) == 2
    assert cleaned[["category", "rented_for", "body_type"]].isna().all().all()
    assert cleaned[["height_missing", "weight_missing", "bust_missing", "age_missing"]].eq(1).all().all()
    assert len(eligible_modeling_rows(cleaned)) == 1
    assert len(eligible_modeling_rows(cleaned, require_date=False)) == 2


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  This\tDRESS\nFIT!  ", "this dress fit!"),
        ("Runs—SMALL; keep punctuation.", "runs—small; keep punctuation."),
        (None, ""),
        (pd.NA, ""),
        ("", ""),
    ],
)
def test_normalize_review_text_is_conservative(raw: object, expected: str) -> None:
    assert normalize_review_text(raw) == expected


def test_clean_dataframe_normalizes_and_combines_review_text() -> None:
    raw = pd.DataFrame(
        {
            "fit": ["fit"],
            "user_id": ["u1"],
            "item_id": ["i1"],
            "review_date": ["January 1, 2017"],
            "size": [8],
            "review_summary": ["  Great\tFit "],
            "review_text": ["Wore it\nALL night!"],
        }
    )

    cleaned, _ = clean_dataframe(raw)

    assert cleaned.loc[0, "review_summary_normalized"] == "great fit"
    assert cleaned.loc[0, "review_text_normalized"] == "wore it all night!"
    assert cleaned.loc[0, "combined_review_text"] == "great fit wore it all night!"
    assert cleaned.loc[0, "review_word_count"] == 6


def test_pre_rental_feature_guard_accepts_only_available_fields() -> None:
    assert_pre_rental_features(["size_num", "category", "height_inches"])


@pytest.mark.parametrize(
    "field",
    sorted(POST_RENTAL_FIELDS | {"rating_num", "review_datetime"}),
)
def test_pre_rental_feature_guard_rejects_raw_and_derived_post_rental_fields(
    field: str,
) -> None:
    with pytest.raises(ValueError, match=field):
        assert_pre_rental_features(["size_num", field])


def test_clean_dataframe_requires_core_contract_columns() -> None:
    raw = pd.DataFrame(
        {
            "fit": ["fit"],
            "user_id": ["u1"],
            "review_date": ["January 1, 2017"],
            "size": [8],
        }
    )

    with pytest.raises(ValueError, match="item_id"):
        clean_dataframe(raw)
