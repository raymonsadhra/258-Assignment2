from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.splitting import (
    SplitResult,
    assert_chronological_order,
    assert_split_integrity,
    chronological_split,
    stratified_random_split,
)


def _chronological_frame() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for day, group_size in enumerate([2, 5, 3, 7, 2, 6, 4, 5, 3, 5], start=1):
        for within_day in range(group_size):
            rows.append(
                {
                    "review_datetime": pd.Timestamp(2020, 1, day)
                    + pd.Timedelta(hours=within_day),
                    "target": (day + within_day) % 3,
                    "user_id": f"u{within_day % 4}",
                    "item_id": f"i{day % 5}",
                }
            )
    frame = pd.DataFrame(rows)
    # Deliberately scramble row order and use non-consecutive original labels.
    frame = frame.sample(frac=1.0, random_state=17)
    frame.index = pd.Index(np.arange(500, 500 + len(frame)) * 7, name="source_row")
    return frame


def _random_frame() -> pd.DataFrame:
    target = np.tile(np.array([0, 1, 2]), 100)
    return pd.DataFrame(
        {
            "target": target,
            "review_datetime": pd.date_range("2020-01-01", periods=len(target)),
            "user_id": [f"u{i % 60}" for i in range(len(target))],
            "item_id": [f"i{i % 25}" for i in range(len(target))],
        },
        index=pd.Index(np.arange(1000, 1000 + len(target)) * 3, name="source_row"),
    )


def test_chronological_split_keeps_complete_dates_and_original_index_order() -> None:
    frame = _chronological_frame()
    split = chronological_split(frame)

    assert_split_integrity(frame.index, split)
    assert_chronological_order(frame, split)
    dates = frame["review_datetime"].dt.normalize()
    date_sets = [set(dates.loc[index]) for index in (split.train, split.val, split.test)]
    assert not (date_sets[0] & date_sets[1])
    assert not (date_sets[0] & date_sets[2])
    assert not (date_sets[1] & date_sets[2])

    # Membership follows time, but rows within each partition retain the input
    # frame's stable relative order and original labels.
    for index in (split.train, split.validation, split.test):
        expected = [label for label in frame.index if label in set(index)]
        assert list(index) == expected

    largest_date_group = int(dates.value_counts().max())
    assert abs(len(split.train) - 0.70 * len(frame)) <= largest_date_group
    assert abs(len(split.train) + len(split.validation) - 0.85 * len(frame)) <= (
        largest_date_group
    )
    assert split.summary["sizes"]["train"] == len(split.train)
    assert split.summary["date_ranges"]["test"]["max"].startswith("2020-01-10")
    assert set(split.summary["class_distribution"]["train"]["proportions"]) == {
        0,
        1,
        2,
    }
    assert "user_seen_row_fraction" in split.summary["overlap_with_train"]["test"]
    assert "item_seen_row_fraction" in split.summary["overlap_with_train"]["test"]
    assert "pair_seen_row_fraction" in split.summary["overlap_with_train"]["test"]


def test_random_split_is_seeded_stratified_stable_and_complete() -> None:
    frame = _random_frame()
    first = stratified_random_split(frame, seed=42)
    second = stratified_random_split(frame, seed=42)
    different = stratified_random_split(frame, seed=43)

    assert first.train.equals(second.train)
    assert first.validation.equals(second.validation)
    assert first.test.equals(second.test)
    assert not first.train.equals(different.train)
    assert (len(first.train), len(first.validation), len(first.test)) == (240, 30, 30)
    assert_split_integrity(frame.index, first)

    for index in (first.train, first.validation, first.test):
        assert index.is_monotonic_increasing
        counts = frame.loc[index, "target"].value_counts().sort_index()
        assert counts.nunique() == 1
    assert first.summary["class_distribution"]["validation"]["counts"] == {
        0: 10,
        1: 10,
        2: 10,
    }


def test_summary_reports_distinct_and_row_level_user_item_overlap() -> None:
    frame = _random_frame()
    split = stratified_random_split(frame)
    summary = split.summary["overlap_with_train"]["validation"]

    for key in (
        "user_overlap_unique_count",
        "user_overlap_unique_fraction",
        "user_seen_row_fraction",
        "item_overlap_unique_count",
        "item_overlap_unique_fraction",
        "item_seen_row_fraction",
        "pair_overlap_unique_count",
        "pair_overlap_unique_fraction",
        "pair_seen_row_fraction",
    ):
        assert key in summary
    for key, value in summary.items():
        if key.endswith("fraction"):
            assert value is not None
            assert 0.0 <= value <= 1.0


def test_split_guards_missing_dates_duplicate_indices_and_corrupt_coverage() -> None:
    frame = _chronological_frame()
    frame.loc[frame.index[0], "review_datetime"] = pd.NaT
    with pytest.raises(ValueError, match="invalid dates"):
        chronological_split(frame)

    duplicated = _random_frame().copy()
    duplicated.index = pd.Index([0] * len(duplicated))
    with pytest.raises(ValueError, match="unique"):
        stratified_random_split(duplicated)

    valid = _random_frame()
    split = stratified_random_split(valid)
    corrupt = SplitResult(
        train_indices=split.train[:-1],
        validation_indices=split.validation,
        test_indices=split.test,
        protocol=split.protocol,
        summary={},
    )
    with pytest.raises(AssertionError, match="coverage"):
        assert_split_integrity(valid.index, corrupt)


def test_chronological_split_requires_three_complete_date_groups() -> None:
    frame = _random_frame().iloc[:30].copy()
    frame["review_datetime"] = np.where(
        np.arange(len(frame)) < 15,
        np.datetime64("2020-01-01"),
        np.datetime64("2020-01-02"),
    )
    with pytest.raises(ValueError, match="three distinct"):
        chronological_split(frame)

