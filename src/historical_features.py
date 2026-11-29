"""Leakage-safe user, item, and user-category historical features.

Chronological training rows are processed in calendar-date batches: every row
on a date is featurized before any outcome from that date updates the state.
Random-protocol training features use stratified out-of-fold lookups.  In both
protocols, validation/test transforms are fixed lookups learned from training
and never consume or update from held-out labels.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .config import CLASS_LABELS, HISTORY_FEATURES, RANDOM_SEED

_PROBABILITY_SUFFIXES = ("small", "fit", "large")


@dataclass
class _HistoryState:
    """Sufficient statistics; intentionally private to prevent label mutation."""

    user_count: Counter[Any] = field(default_factory=Counter)
    item_count: Counter[Any] = field(default_factory=Counter)
    user_category_count: Counter[tuple[Any, Any]] = field(default_factory=Counter)
    user_label_count: dict[Any, np.ndarray] = field(default_factory=dict)
    item_label_count: dict[Any, np.ndarray] = field(default_factory=dict)
    user_size_sum: Counter[Any] = field(default_factory=Counter)
    user_size_count: Counter[Any] = field(default_factory=Counter)
    item_size_sum: Counter[Any] = field(default_factory=Counter)
    item_size_count: Counter[Any] = field(default_factory=Counter)
    user_category_size_sum: Counter[tuple[Any, Any]] = field(default_factory=Counter)
    user_category_size_count: Counter[tuple[Any, Any]] = field(default_factory=Counter)
    global_size_sum: float = 0.0
    global_size_count: int = 0
    row_count: int = 0


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(missing) if isinstance(missing, (bool, np.bool_)) else False


def _entity_key(value: Any) -> Any | None:
    """Return a hashable entity key, or ``None`` for missing identifiers."""

    if _is_missing(value):
        return None
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def _finite_float(value: Any) -> float | None:
    if _is_missing(value):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _normalized_dates(frame: pd.DataFrame, date_col: str) -> pd.Series:
    if date_col not in frame:
        raise KeyError(f"Missing date column: {date_col}")
    dates = pd.to_datetime(frame[date_col], errors="coerce")
    if dates.isna().any():
        raise ValueError(
            f"{date_col} contains {int(dates.isna().sum())} missing or invalid dates"
        )
    return dates.dt.normalize()


class HistoricalFeatureTransformer:
    """Build smoothed historical aggregates without current-target leakage.

    Parameters
    ----------
    alpha:
        Additive smoothing strength for user/item class probabilities.
    label_prior:
        Fixed three-class prior in ``small, fit, large`` order.  A fixed
        uniform prior is deliberately the default so even the earliest rows do
        not borrow future label prevalence.
    default_size_mean:
        Fixed selected-size fallback before any prior size is available.  Once
        the state has sizes, cold entities fall back to the training/prior
        global mean.  Missing indicators keep that fallback distinguishable.
    """

    def __init__(
        self,
        *,
        alpha: float = 10.0,
        label_prior: Sequence[float] | None = None,
        default_size_mean: float = 0.0,
        user_col: str = "user_id",
        item_col: str = "item_id",
        category_col: str = "category",
        size_col: str = "size_num",
        target_col: str = "target",
        date_col: str = "review_datetime",
    ) -> None:
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be a finite positive number")
        if not np.isfinite(default_size_mean):
            raise ValueError("default_size_mean must be finite")
        prior = (
            np.full(len(CLASS_LABELS), 1.0 / len(CLASS_LABELS), dtype=float)
            if label_prior is None
            else np.asarray(label_prior, dtype=float)
        )
        if prior.shape != (len(CLASS_LABELS),):
            raise ValueError("label_prior must contain exactly three values")
        if not np.isfinite(prior).all() or (prior < 0).any() or prior.sum() <= 0:
            raise ValueError("label_prior must be finite, non-negative, and non-zero")

        self.alpha = float(alpha)
        self.label_prior = prior / prior.sum()
        self.default_size_mean = float(default_size_mean)
        self.user_col = user_col
        self.item_col = item_col
        self.category_col = category_col
        self.size_col = size_col
        self.target_col = target_col
        self.date_col = date_col
        self._state = _HistoryState()
        self.is_fitted_ = False

    def _new_unfitted(self) -> HistoricalFeatureTransformer:
        return HistoricalFeatureTransformer(
            alpha=self.alpha,
            label_prior=self.label_prior,
            default_size_mean=self.default_size_mean,
            user_col=self.user_col,
            item_col=self.item_col,
            category_col=self.category_col,
            size_col=self.size_col,
            target_col=self.target_col,
            date_col=self.date_col,
        )

    def _reset(self) -> None:
        self._state = _HistoryState()
        self.is_fitted_ = False

    def _validate_frame(
        self,
        frame: pd.DataFrame,
        *,
        require_target: bool,
        require_date: bool = False,
    ) -> None:
        if not frame.index.is_unique:
            raise ValueError("History input must have a unique DataFrame index")
        required = {self.user_col, self.item_col, self.category_col, self.size_col}
        if require_target:
            required.add(self.target_col)
        if require_date:
            required.add(self.date_col)
        missing = sorted(required - set(frame.columns))
        if missing:
            raise KeyError(f"History input is missing required columns: {missing}")
        if require_target:
            target = pd.to_numeric(frame[self.target_col], errors="coerce")
            valid = target.isin(CLASS_LABELS)
            if not bool(valid.all()):
                raise ValueError(
                    f"{self.target_col} must be complete and in {CLASS_LABELS}"
                )

    def _global_size_mean(self, state: _HistoryState) -> float:
        if state.global_size_count:
            return state.global_size_sum / state.global_size_count
        return self.default_size_mean

    @staticmethod
    def _entity_mean(
        key: Any | None,
        sums: Counter[Any],
        counts: Counter[Any],
        fallback: float,
    ) -> float:
        if key is not None and counts[key] > 0:
            return float(sums[key] / counts[key])
        return float(fallback)

    def _smoothed_probabilities(
        self,
        label_counts: dict[Any, np.ndarray],
        key: Any | None,
        count: int,
    ) -> np.ndarray:
        observed = (
            label_counts.get(key, np.zeros(len(CLASS_LABELS), dtype=float))
            if key is not None
            else np.zeros(len(CLASS_LABELS), dtype=float)
        )
        return (observed + self.alpha * self.label_prior) / (count + self.alpha)

    def _feature_row(
        self,
        state: _HistoryState,
        user_value: Any,
        item_value: Any,
        category_value: Any,
        size_value: Any,
    ) -> list[float]:
        user = _entity_key(user_value)
        item = _entity_key(item_value)
        category = _entity_key(category_value)
        user_category = (user, category) if user is not None and category is not None else None

        user_count = int(state.user_count[user]) if user is not None else 0
        item_count = int(state.item_count[item]) if item is not None else 0
        user_category_count = (
            int(state.user_category_count[user_category])
            if user_category is not None
            else 0
        )
        user_probabilities = self._smoothed_probabilities(
            state.user_label_count, user, user_count
        )
        item_probabilities = self._smoothed_probabilities(
            state.item_label_count, item, item_count
        )

        global_size_mean = self._global_size_mean(state)
        user_mean_size = self._entity_mean(
            user,
            state.user_size_sum,
            state.user_size_count,
            global_size_mean,
        )
        item_mean_size = self._entity_mean(
            item,
            state.item_size_sum,
            state.item_size_count,
            global_size_mean,
        )
        user_category_mean_size = self._entity_mean(
            user_category,
            state.user_category_size_sum,
            state.user_category_size_count,
            global_size_mean,
        )
        current_size = _finite_float(size_value)
        if current_size is None:
            size_minus_user = 0.0
            size_minus_item = 0.0
            size_minus_user_category = 0.0
        else:
            size_minus_user = current_size - user_mean_size
            size_minus_item = current_size - item_mean_size
            size_minus_user_category = current_size - user_category_mean_size

        return [
            float(user_count),
            float(item_count),
            *user_probabilities.astype(float).tolist(),
            *item_probabilities.astype(float).tolist(),
            user_mean_size,
            item_mean_size,
            float(user_category_count),
            user_category_mean_size,
            float(size_minus_user),
            float(size_minus_item),
            float(size_minus_user_category),
            float(user_count == 0),
            float(item_count == 0),
            float(user_category_count == 0),
        ]

    def _transform_from_state(
        self,
        frame: pd.DataFrame,
        state: _HistoryState,
    ) -> pd.DataFrame:
        values = frame[
            [self.user_col, self.item_col, self.category_col, self.size_col]
        ].itertuples(index=False, name=None)
        rows = [self._feature_row(state, *row) for row in values]
        return pd.DataFrame(rows, index=frame.index, columns=HISTORY_FEATURES, dtype=float)

    @staticmethod
    def _increment_label(
        mapping: dict[Any, np.ndarray], key: Any | None, label: int
    ) -> None:
        if key is None:
            return
        if key not in mapping:
            mapping[key] = np.zeros(len(CLASS_LABELS), dtype=np.int64)
        mapping[key][label] += 1

    def _update_state(self, frame: pd.DataFrame, state: _HistoryState) -> None:
        columns = [
            self.user_col,
            self.item_col,
            self.category_col,
            self.size_col,
            self.target_col,
        ]
        for user_value, item_value, category_value, size_value, target_value in frame[
            columns
        ].itertuples(index=False, name=None):
            user = _entity_key(user_value)
            item = _entity_key(item_value)
            category = _entity_key(category_value)
            user_category = (
                (user, category) if user is not None and category is not None else None
            )
            label = int(target_value)

            if user is not None:
                state.user_count[user] += 1
                self._increment_label(state.user_label_count, user, label)
            if item is not None:
                state.item_count[item] += 1
                self._increment_label(state.item_label_count, item, label)
            if user_category is not None:
                state.user_category_count[user_category] += 1

            size = _finite_float(size_value)
            if size is not None:
                state.global_size_sum += size
                state.global_size_count += 1
                if user is not None:
                    state.user_size_sum[user] += size
                    state.user_size_count[user] += 1
                if item is not None:
                    state.item_size_sum[item] += size
                    state.item_size_count[item] += 1
                if user_category is not None:
                    state.user_category_size_sum[user_category] += size
                    state.user_category_size_count[user_category] += 1
            state.row_count += 1

    def fit(self, frame: pd.DataFrame) -> HistoricalFeatureTransformer:
        """Fit a fixed lookup on all provided training rows."""

        self._validate_frame(frame, require_target=True)
        self._reset()
        self._update_state(frame, self._state)
        self.is_fitted_ = True
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Read from the fitted lookup without consuming labels or updating it."""

        if not self.is_fitted_:
            raise RuntimeError("HistoricalFeatureTransformer must be fitted first")
        self._validate_frame(frame, require_target=False)
        return self._transform_from_state(frame, self._state)

    def fit_transform_chronological(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Build training history from strictly earlier calendar dates.

        All rows from one date are transformed from the same prior state.  Only
        after that entire date is transformed are its targets and sizes added.
        The final state contains all training rows for fixed held-out lookups.
        """

        self._validate_frame(frame, require_target=True, require_date=True)
        dates = _normalized_dates(frame, self.date_col)
        self._reset()
        result = pd.DataFrame(index=frame.index, columns=HISTORY_FEATURES, dtype=float)
        # Grouping once avoids rescanning every row for each of the thousands
        # of calendar dates in the full dataset. ``sort=True`` preserves the
        # strict historical order, while each complete date remains a batch.
        for _, batch in frame.groupby(dates, sort=True, group_keys=False):
            result.loc[batch.index, HISTORY_FEATURES] = self._transform_from_state(
                batch, self._state
            )
            self._update_state(batch, self._state)
        self.is_fitted_ = True
        return result.loc[frame.index, HISTORY_FEATURES].astype(float)

    def fit_transform_random_oof(
        self,
        frame: pd.DataFrame,
        *,
        n_splits: int = 5,
        seed: int = RANDOM_SEED,
    ) -> pd.DataFrame:
        """Build stratified out-of-fold training aggregates, then fit full train."""

        self._validate_frame(frame, require_target=True)
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2")
        target = frame[self.target_col].astype(int)
        minimum_class_count = int(target.value_counts().min())
        if minimum_class_count < n_splits:
            raise ValueError(
                f"n_splits={n_splits} exceeds the smallest class count "
                f"({minimum_class_count})"
            )

        result = pd.DataFrame(index=frame.index, columns=HISTORY_FEATURES, dtype=float)
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        positions = np.arange(len(frame), dtype=np.int64)
        for fit_positions, held_out_positions in splitter.split(positions, target):
            fold_transformer = self._new_unfitted().fit(frame.iloc[fit_positions])
            held_out = frame.iloc[held_out_positions]
            result.loc[held_out.index, HISTORY_FEATURES] = fold_transformer.transform(
                held_out
            )

        # Validation/test must see one immutable lookup fitted on every random
        # training row, not one of the fold-specific lookups.
        self.fit(frame)
        return result.loc[frame.index, HISTORY_FEATURES].astype(float)

    def fit_transform(
        self,
        frame: pd.DataFrame,
        *,
        protocol: Literal["chronological", "random"] = "chronological",
        n_splits: int = 5,
        seed: int = RANDOM_SEED,
    ) -> pd.DataFrame:
        """Dispatch to chronological or random out-of-fold training history."""

        if protocol == "chronological":
            return self.fit_transform_chronological(frame)
        if protocol == "random":
            return self.fit_transform_random_oof(
                frame, n_splits=n_splits, seed=seed
            )
        raise ValueError("protocol must be 'chronological' or 'random'")

    def get_feature_names_out(self) -> np.ndarray:
        """Return the fixed feature contract from :mod:`src.config`."""

        return np.asarray(HISTORY_FEATURES, dtype=object)

    @property
    def fitted_row_count(self) -> int:
        """Number of rows represented by the immutable fitted lookup."""

        return self._state.row_count if self.is_fitted_ else 0


def combine_history_probabilities(
    history: pd.DataFrame,
    *,
    alpha: float = 10.0,
    label_prior: Iterable[float] | None = None,
) -> pd.DataFrame:
    """Pool user/item historical evidence into useful three-class probabilities.

    Smoothed user and item probabilities are converted back to their observed
    pseudo-count evidence, pooled once, and re-smoothed with one prior.  This
    avoids overweighting a cold source: when both sources are cold, the result
    is exactly the supplied prior.
    """

    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be a finite positive number")
    prior = (
        np.full(len(CLASS_LABELS), 1.0 / len(CLASS_LABELS), dtype=float)
        if label_prior is None
        else np.asarray(list(label_prior), dtype=float)
    )
    if prior.shape != (len(CLASS_LABELS),):
        raise ValueError("label_prior must contain exactly three values")
    if not np.isfinite(prior).all() or (prior < 0).any() or prior.sum() <= 0:
        raise ValueError("label_prior must be finite, non-negative, and non-zero")
    prior = prior / prior.sum()

    user_probability_columns = [
        f"hist_user_prob_{suffix}" for suffix in _PROBABILITY_SUFFIXES
    ]
    item_probability_columns = [
        f"hist_item_prob_{suffix}" for suffix in _PROBABILITY_SUFFIXES
    ]
    required = {
        "hist_user_count",
        "hist_item_count",
        *user_probability_columns,
        *item_probability_columns,
    }
    missing = sorted(required - set(history.columns))
    if missing:
        raise KeyError(f"History features are missing required columns: {missing}")

    user_count = history["hist_user_count"].to_numpy(dtype=float)[:, None]
    item_count = history["hist_item_count"].to_numpy(dtype=float)[:, None]
    user_probabilities = history[user_probability_columns].to_numpy(dtype=float)
    item_probabilities = history[item_probability_columns].to_numpy(dtype=float)
    user_evidence = user_probabilities * (user_count + alpha) - alpha * prior
    item_evidence = item_probabilities * (item_count + alpha) - alpha * prior
    # Tiny negative values can arise only through floating-point cancellation.
    pooled_evidence = np.maximum(user_evidence, 0.0) + np.maximum(
        item_evidence, 0.0
    )
    probabilities = (pooled_evidence + alpha * prior) / (
        user_count + item_count + alpha
    )
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return pd.DataFrame(
        probabilities,
        index=history.index,
        columns=[f"hist_prior_prob_{suffix}" for suffix in _PROBABILITY_SUFFIXES],
    )


def chronological_history_features(
    train: pd.DataFrame,
    **transformer_kwargs: Any,
) -> tuple[pd.DataFrame, HistoricalFeatureTransformer]:
    """Convenience wrapper returning chronological features and fitted lookup."""

    transformer = HistoricalFeatureTransformer(**transformer_kwargs)
    return transformer.fit_transform_chronological(train), transformer


def random_oof_history_features(
    train: pd.DataFrame,
    *,
    n_splits: int = 5,
    seed: int = RANDOM_SEED,
    **transformer_kwargs: Any,
) -> tuple[pd.DataFrame, HistoricalFeatureTransformer]:
    """Convenience wrapper returning OOF features and full-train lookup."""

    transformer = HistoricalFeatureTransformer(**transformer_kwargs)
    return (
        transformer.fit_transform_random_oof(
            train, n_splits=n_splits, seed=seed
        ),
        transformer,
    )


# Short aliases keep notebook call sites readable without weakening the API.
HistoryFeatureTransformer = HistoricalFeatureTransformer
historical_prior_probabilities = combine_history_probabilities
