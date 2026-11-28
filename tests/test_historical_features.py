from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from src.config import HISTORY_FEATURES
from src.historical_features import (
    HistoricalFeatureTransformer,
    combine_history_probabilities,
)


def _temporal_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u1", "u1"],
            "item_id": ["i1", "i1", "i1", "i2"],
            "category": ["dress", "dress", "dress", "gown"],
            "size_num": [10.0, 14.0, 12.0, 16.0],
            "target": [0, 2, 1, 1],
            "review_datetime": pd.to_datetime(
                [
                    "2020-01-01 09:00",
                    "2020-01-01 18:00",
                    "2020-01-02 12:00",
                    "2020-01-03 12:00",
                ]
            ),
        },
        index=pd.Index([101, 205, 309, 412], name="source_row"),
    )


def test_chronological_history_is_strictly_prior_and_equal_date_batched() -> None:
    frame = _temporal_frame()
    transformer = HistoricalFeatureTransformer(alpha=3.0)
    history = transformer.fit_transform_chronological(frame)

    assert list(history.columns) == HISTORY_FEATURES
    assert history.index.equals(frame.index)
    assert transformer.fitted_row_count == len(frame)

    # Same-day rows cannot see one another.
    for row in (101, 205):
        assert history.loc[row, "hist_user_count"] == 0
        assert history.loc[row, "hist_item_count"] == 0
        assert history.loc[row, "user_history_missing"] == 1
        assert history.loc[row, "hist_user_prob_small"] == pytest.approx(1 / 3)

    # The next date sees both prior labels (small and large), both sizes, and no
    # current-date target.
    second_date = history.loc[309]
    assert second_date["hist_user_count"] == 2
    assert second_date["hist_item_count"] == 2
    assert second_date["hist_user_prob_small"] == pytest.approx(2 / 5)
    assert second_date["hist_user_prob_fit"] == pytest.approx(1 / 5)
    assert second_date["hist_user_prob_large"] == pytest.approx(2 / 5)
    assert second_date["hist_user_mean_size"] == pytest.approx(12.0)
    assert second_date["hist_user_category_count"] == 2
    assert second_date["hist_user_category_mean_size"] == pytest.approx(12.0)
    assert second_date["size_minus_user_mean"] == pytest.approx(0.0)


def test_future_and_same_date_labels_do_not_change_current_features() -> None:
    frame = _temporal_frame()
    original = HistoricalFeatureTransformer(alpha=2.0).fit_transform_chronological(frame)

    changed_future = frame.copy()
    changed_future.loc[412, "target"] = 2
    changed_future_history = HistoricalFeatureTransformer(
        alpha=2.0
    ).fit_transform_chronological(changed_future)
    pdt.assert_frame_equal(original, changed_future_history)

    changed_same_date = frame.copy()
    changed_same_date.loc[[101, 205], "target"] = [1, 1]
    changed_same_date_history = HistoricalFeatureTransformer(
        alpha=2.0
    ).fit_transform_chronological(changed_same_date)
    pdt.assert_frame_equal(
        original.loc[[101, 205]], changed_same_date_history.loc[[101, 205]]
    )


def test_eval_is_fixed_train_only_and_held_out_label_invariant() -> None:
    train = _temporal_frame()
    transformer = HistoricalFeatureTransformer(alpha=2.0)
    transformer.fit_transform_chronological(train)
    evaluation = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "new-user"],
            "item_id": ["i1", "i1", "new-item"],
            "category": ["dress", "dress", "new-category"],
            "size_num": [18.0, 20.0, 20.0],
            "target": [0, 2, 1],
        },
        index=[900, 901, 902],
    )

    first = transformer.transform(evaluation)
    labels_changed = evaluation.copy()
    labels_changed["target"] = [2, 0, 0]
    second = transformer.transform(labels_changed)
    without_labels = transformer.transform(evaluation.drop(columns="target"))
    pdt.assert_frame_equal(first, second)
    pdt.assert_frame_equal(first, without_labels)

    # Held-out rows never update one another: both known rows see the same full
    # train counts even though they occur sequentially in the input.
    assert first.loc[900, "hist_user_count"] == 4
    assert first.loc[901, "hist_user_count"] == 4
    assert first.loc[900, "hist_item_count"] == 3
    assert first.loc[901, "hist_item_count"] == 3
    assert transformer.fitted_row_count == 4

    # Cold entities receive uniform label probabilities and the training-only
    # global selected-size mean (13) plus explicit missing indicators.
    cold = first.loc[902]
    assert cold["hist_user_prob_small"] == pytest.approx(1 / 3)
    assert cold["hist_user_prob_fit"] == pytest.approx(1 / 3)
    assert cold["hist_user_prob_large"] == pytest.approx(1 / 3)
    assert cold["hist_user_mean_size"] == pytest.approx(13.0)
    assert cold["hist_item_mean_size"] == pytest.approx(13.0)
    assert cold["size_minus_user_mean"] == pytest.approx(7.0)
    assert cold["user_history_missing"] == 1
    assert cold["item_history_missing"] == 1
    assert cold["user_category_history_missing"] == 1


def test_smoothing_means_category_counts_and_size_differences() -> None:
    train = pd.DataFrame(
        {
            "user_id": ["u", "u", "u"],
            "item_id": ["a", "a", "b"],
            "category": ["dress", "dress", "gown"],
            "size_num": [10.0, 14.0, 20.0],
            "target": [0, 0, 1],
        }
    )
    transformer = HistoricalFeatureTransformer(alpha=3.0).fit(train)
    evaluation = pd.DataFrame(
        {
            "user_id": ["u"],
            "item_id": ["a"],
            "category": ["dress"],
            "size_num": [15.0],
        },
        index=[77],
    )
    row = transformer.transform(evaluation).loc[77]

    assert row["hist_user_count"] == 3
    assert row["hist_user_prob_small"] == pytest.approx(3 / 6)
    assert row["hist_user_prob_fit"] == pytest.approx(2 / 6)
    assert row["hist_user_prob_large"] == pytest.approx(1 / 6)
    assert row["hist_item_count"] == 2
    assert row["hist_item_prob_small"] == pytest.approx(3 / 5)
    assert row["hist_item_prob_fit"] == pytest.approx(1 / 5)
    assert row["hist_item_prob_large"] == pytest.approx(1 / 5)
    assert row["hist_user_mean_size"] == pytest.approx(44 / 3)
    assert row["hist_item_mean_size"] == pytest.approx(12.0)
    assert row["hist_user_category_count"] == 2
    assert row["hist_user_category_mean_size"] == pytest.approx(12.0)
    assert row["size_minus_user_mean"] == pytest.approx(15 - 44 / 3)
    assert row["size_minus_item_mean"] == pytest.approx(3.0)
    assert row["size_minus_user_category_mean"] == pytest.approx(3.0)


def test_random_training_history_is_stratified_oof_and_deterministic() -> None:
    frame = pd.DataFrame(
        {
            "user_id": ["u"] * 18,
            "item_id": ["i"] * 18,
            "category": ["dress"] * 18,
            "size_num": [10.0] * 18,
            "target": np.tile([0, 1, 2], 6),
        },
        index=pd.Index(np.arange(18) * 11 + 5, name="source_row"),
    )
    first_transformer = HistoricalFeatureTransformer(alpha=3.0)
    first = first_transformer.fit_transform_random_oof(frame, n_splits=3, seed=42)
    second = HistoricalFeatureTransformer(alpha=3.0).fit_transform_random_oof(
        frame, n_splits=3, seed=42
    )
    pdt.assert_frame_equal(first, second)
    assert first.index.equals(frame.index)
    assert (first["hist_user_count"] == 12).all()
    assert (first["hist_item_count"] == 12).all()
    assert np.allclose(
        first[
            [
                "hist_user_prob_small",
                "hist_user_prob_fit",
                "hist_user_prob_large",
            ]
        ],
        1 / 3,
    )

    # The immutable evaluation lookup is refitted on all 18 training rows.
    evaluation = frame.iloc[[0]].drop(columns="target").copy()
    evaluation.index = [999]
    eval_history = first_transformer.transform(evaluation)
    assert eval_history.loc[999, "hist_user_count"] == 18
    assert first_transformer.fitted_row_count == 18


def test_probability_combination_pools_evidence_and_cold_start_prior() -> None:
    train = pd.DataFrame(
        {
            "user_id": ["u", "u", "v"],
            "item_id": ["i", "j", "i"],
            "category": ["dress"] * 3,
            "size_num": [10.0, 12.0, 14.0],
            "target": [0, 0, 2],
        }
    )
    transformer = HistoricalFeatureTransformer(alpha=3.0).fit(train)
    evaluation = pd.DataFrame(
        {
            "user_id": ["u", "new"],
            "item_id": ["i", "new"],
            "category": ["dress", "dress"],
            "size_num": [12.0, 12.0],
        },
        index=[1, 2],
    )
    history = transformer.transform(evaluation)
    combined = combine_history_probabilities(history, alpha=3.0)

    assert combined.index.equals(evaluation.index)
    assert np.allclose(combined.sum(axis=1), 1.0)
    # User evidence [2,0,0] plus item evidence [1,0,1], smoothed by
    # alpha=3 with a uniform prior -> [4,1,2] / 7.
    assert combined.loc[1].to_numpy() == pytest.approx([4 / 7, 1 / 7, 2 / 7])
    assert combined.loc[2].to_numpy() == pytest.approx([1 / 3, 1 / 3, 1 / 3])


def test_history_validation_rejects_bad_targets_and_too_many_folds() -> None:
    frame = _temporal_frame()
    bad = frame.copy()
    bad.loc[101, "target"] = 9
    with pytest.raises(ValueError, match="must be complete"):
        HistoricalFeatureTransformer().fit(bad)

    with pytest.raises(ValueError, match="smallest class count"):
        HistoricalFeatureTransformer().fit_transform_random_oof(
            frame, n_splits=2
        )

