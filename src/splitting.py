"""Deterministic, leakage-aware train/validation/test splitting utilities.

The chronological protocol keeps every calendar-date group intact.  The
secondary random protocol is stratified by the fixed three-class target.  Both
protocols return original DataFrame index labels in their original row order so
that downstream feature matrices can be joined without positional ambiguity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import CLASS_LABELS, RANDOM_SEED

SplitName = Literal["train", "validation", "test"]


@dataclass(frozen=True)
class SplitResult:
    """Original row indices and diagnostics for one three-way split."""

    train_indices: pd.Index
    validation_indices: pd.Index
    test_indices: pd.Index
    protocol: str
    summary: dict[str, Any]

    @property
    def train(self) -> pd.Index:
        """Alias for ``train_indices``."""

        return self.train_indices

    @property
    def validation(self) -> pd.Index:
        """Alias for ``validation_indices``."""

        return self.validation_indices

    @property
    def val(self) -> pd.Index:
        """Short alias for ``validation_indices``."""

        return self.validation_indices

    @property
    def test(self) -> pd.Index:
        """Alias for ``test_indices``."""

        return self.test_indices

    @property
    def train_idx(self) -> pd.Index:
        """Compatibility alias for ``train_indices``."""

        return self.train_indices

    @property
    def validation_idx(self) -> pd.Index:
        """Compatibility alias for ``validation_indices``."""

        return self.validation_indices

    @property
    def test_idx(self) -> pd.Index:
        """Compatibility alias for ``test_indices``."""

        return self.test_indices

    def indices(self, name: SplitName) -> pd.Index:
        """Return the index for ``name``."""

        if name == "train":
            return self.train_indices
        if name == "validation":
            return self.validation_indices
        if name == "test":
            return self.test_indices
        raise ValueError(f"Unknown split name: {name!r}")

    def subset(self, frame: pd.DataFrame, name: SplitName) -> pd.DataFrame:
        """Select one split from ``frame`` while preserving stored row order."""

        return frame.loc[self.indices(name)].copy()


def _validate_frame_index(frame: pd.DataFrame) -> None:
    if not frame.index.is_unique:
        raise ValueError("Split input must have a unique DataFrame index")
    if len(frame) < 3:
        raise ValueError("At least three rows are required for a three-way split")


def _validate_fractions(train_fraction: float, validation_fraction: float) -> float:
    test_fraction = 1.0 - train_fraction - validation_fraction
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be strictly between 0 and 1")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be strictly between 0 and 1")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("train and validation fractions must leave a positive test split")
    return test_fraction


def _calendar_dates(frame: pd.DataFrame, date_col: str) -> pd.Series:
    if date_col not in frame:
        raise KeyError(f"Missing date column: {date_col}")
    dates = pd.to_datetime(frame[date_col], errors="coerce")
    if dates.isna().any():
        count = int(dates.isna().sum())
        raise ValueError(f"{date_col} contains {count} missing or invalid dates")
    # Review timestamps are a day-level proxy.  Normalizing also prevents two
    # times from the same calendar day from straddling a boundary.
    return dates.dt.normalize()


def _nearest_cumulative_boundary(
    cumulative_counts: np.ndarray,
    target_count: float,
    first_group_count: int,
    last_group_count: int,
) -> int:
    """Return a date-group count whose cumulative rows are nearest a target."""

    candidates = np.arange(first_group_count, last_group_count + 1, dtype=int)
    distances = np.abs(cumulative_counts[candidates - 1] - target_count)
    # np.argmin gives the earlier boundary on a tie, which is deterministic.
    return int(candidates[int(np.argmin(distances))])


def chronological_split(
    frame: pd.DataFrame,
    *,
    date_col: str = "review_datetime",
    target_col: str = "target",
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    user_col: str = "user_id",
    item_col: str = "item_id",
) -> SplitResult:
    """Split by complete calendar-date groups, approximately 70/15/15.

    Boundaries minimize row-count distance from the requested cumulative
    fractions subject to at least one complete date group in every partition.
    Returned rows retain the input frame's index labels and relative order.
    """

    _validate_frame_index(frame)
    _validate_fractions(train_fraction, validation_fraction)
    dates = _calendar_dates(frame, date_col)
    date_counts = dates.value_counts(sort=False).sort_index()
    if len(date_counts) < 3:
        raise ValueError(
            "Chronological splitting requires at least three distinct calendar dates"
        )

    cumulative = date_counts.to_numpy(dtype=np.int64).cumsum()
    group_count = len(date_counts)
    train_group_count = _nearest_cumulative_boundary(
        cumulative,
        len(frame) * train_fraction,
        first_group_count=1,
        last_group_count=group_count - 2,
    )
    validation_end_group_count = _nearest_cumulative_boundary(
        cumulative,
        len(frame) * (train_fraction + validation_fraction),
        first_group_count=train_group_count + 1,
        last_group_count=group_count - 1,
    )

    train_last_date = date_counts.index[train_group_count - 1]
    validation_last_date = date_counts.index[validation_end_group_count - 1]
    train_mask = dates <= train_last_date
    validation_mask = (dates > train_last_date) & (dates <= validation_last_date)
    test_mask = dates > validation_last_date

    result = _make_result(
        frame,
        train_indices=frame.index[train_mask],
        validation_indices=frame.index[validation_mask],
        test_indices=frame.index[test_mask],
        protocol="chronological",
        target_col=target_col,
        date_col=date_col,
        user_col=user_col,
        item_col=item_col,
    )
    assert_chronological_order(frame, result, date_col=date_col)
    return result


def stratified_random_split(
    frame: pd.DataFrame,
    *,
    target_col: str = "target",
    train_fraction: float = 0.80,
    validation_fraction: float = 0.10,
    seed: int = RANDOM_SEED,
    date_col: str = "review_datetime",
    user_col: str = "user_id",
    item_col: str = "item_id",
) -> SplitResult:
    """Return a seeded stratified random split, approximately 80/10/10."""

    _validate_frame_index(frame)
    test_fraction = _validate_fractions(train_fraction, validation_fraction)
    if target_col not in frame:
        raise KeyError(f"Missing target column: {target_col}")
    target = frame[target_col]
    if target.isna().any():
        raise ValueError(f"{target_col} must be complete for stratification")

    positions = np.arange(len(frame), dtype=np.int64)
    holdout_fraction = validation_fraction + test_fraction
    try:
        train_positions, holdout_positions = train_test_split(
            positions,
            train_size=train_fraction,
            random_state=seed,
            shuffle=True,
            stratify=target.to_numpy(),
        )
        relative_validation_fraction = validation_fraction / holdout_fraction
        validation_positions, test_positions = train_test_split(
            holdout_positions,
            train_size=relative_validation_fraction,
            random_state=seed + 1,
            shuffle=True,
            stratify=target.iloc[holdout_positions].to_numpy(),
        )
    except ValueError as error:
        raise ValueError(
            "Stratified 80/10/10 splitting requires enough rows from every class "
            "in both holdout partitions"
        ) from error

    # Membership is random, but ordering each selected position restores stable
    # input-relative row order and makes joins/debugging predictable.
    train_positions.sort()
    validation_positions.sort()
    test_positions.sort()
    return _make_result(
        frame,
        train_indices=frame.index.take(train_positions),
        validation_indices=frame.index.take(validation_positions),
        test_indices=frame.index.take(test_positions),
        protocol="stratified_random",
        target_col=target_col,
        date_col=date_col,
        user_col=user_col,
        item_col=item_col,
    )


def _make_result(
    frame: pd.DataFrame,
    *,
    train_indices: Iterable[Any],
    validation_indices: Iterable[Any],
    test_indices: Iterable[Any],
    protocol: str,
    target_col: str,
    date_col: str,
    user_col: str,
    item_col: str,
) -> SplitResult:
    train_index = pd.Index(train_indices, name=frame.index.name)
    validation_index = pd.Index(validation_indices, name=frame.index.name)
    test_index = pd.Index(test_indices, name=frame.index.name)
    provisional = SplitResult(
        train_indices=train_index,
        validation_indices=validation_index,
        test_indices=test_index,
        protocol=protocol,
        summary={},
    )
    assert_split_integrity(frame.index, provisional)
    summary = summarize_split(
        frame,
        provisional,
        target_col=target_col,
        date_col=date_col,
        user_col=user_col,
        item_col=item_col,
    )
    return SplitResult(
        train_indices=train_index,
        validation_indices=validation_index,
        test_indices=test_index,
        protocol=protocol,
        summary=summary,
    )


def assert_split_integrity(
    original_indices: Iterable[Any],
    split: SplitResult,
) -> None:
    """Assert pairwise disjointness, uniqueness, non-emptiness, and coverage."""

    original = pd.Index(original_indices)
    if not original.is_unique:
        raise AssertionError("Original indices must be unique")
    partitions = (split.train_indices, split.validation_indices, split.test_indices)
    if any(len(partition) == 0 for partition in partitions):
        raise AssertionError("Every split partition must be non-empty")
    if any(not partition.is_unique for partition in partitions):
        raise AssertionError("A split partition contains duplicate indices")

    train_set, validation_set, test_set = (set(partition) for partition in partitions)
    if train_set & validation_set or train_set & test_set or validation_set & test_set:
        raise AssertionError("Split partitions are not pairwise disjoint")
    covered = train_set | validation_set | test_set
    if covered != set(original):
        missing = len(set(original) - covered)
        extra = len(covered - set(original))
        raise AssertionError(
            f"Split coverage mismatch: {missing} missing and {extra} extra indices"
        )


def assert_chronological_order(
    frame: pd.DataFrame,
    split: SplitResult,
    *,
    date_col: str = "review_datetime",
) -> None:
    """Assert strict date ordering and no calendar-date overlap."""

    dates = _calendar_dates(frame, date_col)
    by_name = {
        "train": dates.loc[split.train_indices],
        "validation": dates.loc[split.validation_indices],
        "test": dates.loc[split.test_indices],
    }
    date_sets = {name: set(values) for name, values in by_name.items()}
    if (
        date_sets["train"] & date_sets["validation"]
        or date_sets["train"] & date_sets["test"]
        or date_sets["validation"] & date_sets["test"]
    ):
        raise AssertionError("A calendar-date group straddles split boundaries")
    if not (
        by_name["train"].max() < by_name["validation"].min()
        and by_name["validation"].max() < by_name["test"].min()
    ):
        raise AssertionError("Chronological split dates are not strictly ordered")


def _class_distribution(series: pd.Series) -> dict[str, dict[int, float | int]]:
    counts = series.value_counts().reindex(CLASS_LABELS, fill_value=0).astype(int)
    denominator = int(len(series))
    proportions = counts.astype(float) / denominator if denominator else counts.astype(float)
    return {
        "counts": {int(label): int(counts.loc[label]) for label in CLASS_LABELS},
        "proportions": {
            int(label): float(proportions.loc[label]) for label in CLASS_LABELS
        },
    }


def _date_range(frame: pd.DataFrame, indices: pd.Index, date_col: str) -> dict[str, str] | None:
    if date_col not in frame:
        return None
    dates = pd.to_datetime(frame.loc[indices, date_col], errors="coerce")
    if dates.notna().sum() == 0:
        return None
    return {
        "min": dates.min().isoformat(),
        "max": dates.max().isoformat(),
    }


def _overlap_with_train(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    *,
    user_col: str,
    item_col: str,
) -> dict[str, int | float | None]:
    result: dict[str, int | float | None] = {}
    for name, column in (("user", user_col), ("item", item_col)):
        if column not in train or column not in evaluation:
            result[f"{name}_overlap_unique_count"] = None
            result[f"{name}_overlap_unique_fraction"] = None
            result[f"{name}_seen_row_fraction"] = None
            continue
        train_values = set(train[column].dropna())
        evaluation_values = set(evaluation[column].dropna())
        overlap = train_values & evaluation_values
        result[f"{name}_overlap_unique_count"] = len(overlap)
        result[f"{name}_overlap_unique_fraction"] = (
            len(overlap) / len(evaluation_values) if evaluation_values else 0.0
        )
        result[f"{name}_seen_row_fraction"] = float(
            evaluation[column].isin(train_values).mean()
        )

    if all(column in train and column in evaluation for column in (user_col, item_col)):
        train_pairs = set(zip(train[user_col], train[item_col], strict=True))
        evaluation_pairs = set(
            zip(evaluation[user_col], evaluation[item_col], strict=True)
        )
        pair_overlap = train_pairs & evaluation_pairs
        result["pair_overlap_unique_count"] = len(pair_overlap)
        result["pair_overlap_unique_fraction"] = (
            len(pair_overlap) / len(evaluation_pairs) if evaluation_pairs else 0.0
        )
        result["pair_seen_row_fraction"] = float(
            pd.Series(
                list(zip(evaluation[user_col], evaluation[item_col], strict=True)),
                index=evaluation.index,
            )
            .isin(train_pairs)
            .mean()
        )
    else:
        result["pair_overlap_unique_count"] = None
        result["pair_overlap_unique_fraction"] = None
        result["pair_seen_row_fraction"] = None
    return result


def summarize_split(
    frame: pd.DataFrame,
    split: SplitResult,
    *,
    target_col: str = "target",
    date_col: str = "review_datetime",
    user_col: str = "user_id",
    item_col: str = "item_id",
) -> dict[str, Any]:
    """Summarize sizes, dates, labels, and held-out user/item overlap."""

    assert_split_integrity(frame.index, split)
    subsets = {
        "train": frame.loc[split.train_indices],
        "validation": frame.loc[split.validation_indices],
        "test": frame.loc[split.test_indices],
    }
    summary: dict[str, Any] = {
        "protocol": split.protocol,
        "total_rows": int(len(frame)),
        "sizes": {name: int(len(part)) for name, part in subsets.items()},
        "fractions": {
            name: float(len(part) / len(frame)) for name, part in subsets.items()
        },
        "date_ranges": {
            name: _date_range(frame, split.indices(name), date_col) for name in subsets
        },
    }
    if target_col in frame:
        summary["class_distribution"] = {
            name: _class_distribution(part[target_col]) for name, part in subsets.items()
        }
    train = subsets["train"]
    summary["overlap_with_train"] = {
        name: _overlap_with_train(
            train,
            subsets[name],
            user_col=user_col,
            item_col=item_col,
        )
        for name in ("validation", "test")
    }
    return summary


# Explicit alternate spelling for callers that use "validation" in function names.
stratified_random_train_validation_test_split = stratified_random_split
chronological_train_validation_test_split = chronological_split

