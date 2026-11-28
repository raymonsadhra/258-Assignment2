"""Tests for the fixed-label evaluation utilities."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    CLASS_NAMES,
    LABELS,
    confidence_abstention_curve,
    confusion_matrix_frame,
    evaluate_predictions,
    paired_user_cluster_bootstrap_macro_f1,
    user_cluster_bootstrap_macro_f1,
)


def test_evaluate_predictions_matches_hand_computed_metrics_and_is_json_safe() -> None:
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 2, 2, 0]

    result = evaluate_predictions(y_true, y_pred)

    assert result["n_samples"] == 6
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["macro_precision"] == pytest.approx(0.5)
    assert result["macro_recall"] == pytest.approx(0.5)
    assert result["macro_f1"] == pytest.approx(0.5)
    assert result["balanced_accuracy"] == pytest.approx(0.5)
    assert result["balanced_error_rate"] == pytest.approx(0.5)
    assert result["ordinal_mae"] == pytest.approx(4.0 / 6.0)
    assert result["severe_small_large_error_count"] == 1
    assert result["severe_small_large_error_rate"] == pytest.approx(1.0 / 6.0)

    for class_name in CLASS_NAMES:
        assert result[f"precision_{class_name}"] == pytest.approx(0.5)
        assert result[f"recall_{class_name}"] == pytest.approx(0.5)
        assert result[f"f1_{class_name}"] == pytest.approx(0.5)
        assert result[f"support_{class_name}"] == 2
        assert result[f"roc_auc_ovr_{class_name}"] is None
        assert result[f"average_precision_{class_name}"] is None

    assert result["roc_auc_ovr_macro"] is None
    assert result["log_loss"] is None
    assert result["score_source"] is None
    assert result["has_continuous_scores"] is False
    # This also rejects NumPy scalar leakage and non-finite JSON values.
    json.dumps(result, allow_nan=False)


def test_confusion_matrix_has_fixed_class_order_and_safe_normalization() -> None:
    frame = confusion_matrix_frame(
        [0, 0, 1, 1, 2, 2],
        [0, 1, 1, 2, 2, 0],
    )

    assert frame.index.name == "actual"
    assert frame.columns.name == "predicted"
    assert frame.index.tolist() == list(CLASS_NAMES)
    assert frame.columns.tolist() == list(CLASS_NAMES)
    np.testing.assert_array_equal(
        frame.to_numpy(),
        np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]]),
    )

    normalized = confusion_matrix_frame([0, 0, 1], [0, 1, 1], normalize="true")
    np.testing.assert_allclose(
        normalized.to_numpy(),
        np.array([[0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),
    )
    assert np.isfinite(normalized.to_numpy()).all()


def test_probabilities_enable_auc_average_precision_log_loss_and_timings() -> None:
    y_true = np.array([0, 1, 2, 0, 1, 2])
    probabilities = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ]
    )

    result = evaluate_predictions(
        y_true,
        y_true,
        probabilities=probabilities,
        fit_time_seconds=1.25,
        inference_time_seconds=0.25,
    )

    assert result["score_source"] == "probabilities"
    assert result["has_continuous_scores"] is True
    assert result["roc_auc_ovr_valid_classes"] == 3
    assert result["average_precision_valid_classes"] == 3
    assert result["roc_auc_ovr_macro"] == pytest.approx(1.0)
    assert result["log_loss"] == pytest.approx(-np.log(0.8))
    for class_name in CLASS_NAMES:
        assert result[f"roc_auc_ovr_{class_name}"] == pytest.approx(1.0)
        assert result[f"average_precision_{class_name}"] == pytest.approx(1.0)
    assert result["fit_time_seconds"] == pytest.approx(1.25)
    assert result["inference_time_seconds"] == pytest.approx(0.25)
    assert result["total_time_seconds"] == pytest.approx(1.5)
    json.dumps(result, allow_nan=False)


def test_raw_scores_enable_ranking_metrics_but_never_log_loss() -> None:
    y_true = [0, 1, 2, 0, 1, 2]
    scores = np.array(
        [
            [4.0, -2.0, 0.0],
            [-1.0, 5.0, 0.0],
            [0.0, -3.0, 6.0],
            [3.0, 0.0, -1.0],
            [-2.0, 4.0, -1.0],
            [0.0, -4.0, 5.0],
        ]
    )

    result = evaluate_predictions(y_true, y_true, scores=scores)

    assert result["score_source"] == "scores"
    assert result["roc_auc_ovr_macro"] == pytest.approx(1.0)
    assert result["log_loss"] is None


def test_absent_class_metrics_are_explicit_and_finite() -> None:
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    probabilities = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.4, 0.5, 0.1],
            [0.2, 0.7, 0.1],
            [0.1, 0.8, 0.1],
        ]
    )

    result = evaluate_predictions(y_true, y_pred, probabilities=probabilities)

    assert result["support_large"] == 0
    assert result["precision_large"] == 0.0
    assert result["recall_large"] == 0.0
    assert result["f1_large"] == 0.0
    assert result["macro_recall"] == pytest.approx(0.5)
    # Balanced accuracy conventionally averages only classes present in truth.
    assert result["balanced_accuracy"] == pytest.approx(0.75)
    assert result["roc_auc_ovr_large"] is None
    assert result["average_precision_large"] is None
    assert result["roc_auc_ovr_valid_classes"] == 2
    assert result["average_precision_valid_classes"] == 2
    assert np.isfinite(result["roc_auc_ovr_macro"])
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"scores": np.zeros((2, 2))}, "shape"),
        ({"scores": np.array([[0.0, np.nan, 1.0], [1.0, 0.0, 2.0]])}, "finite"),
        ({"probabilities": np.array([[0.6, 0.3, 0.2], [0.2, 0.3, 0.5]])}, "sum"),
        ({"probabilities": np.array([[1.1, -0.1, 0.0], [0.2, 0.3, 0.5]])}, r"\[0, 1\]"),
        (
            {
                "scores": np.zeros((2, 3)),
                "probabilities": np.full((2, 3), 1.0 / 3.0),
            },
            "either scores or probabilities",
        ),
        ({"fit_time_seconds": -1.0}, "non-negative"),
        ({"inference_time_seconds": np.inf}, "finite"),
    ],
)
def test_evaluate_predictions_rejects_invalid_optional_inputs(
    kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        evaluate_predictions([0, 1], [0, 1], **kwargs)


@pytest.mark.parametrize(
    ("y_true", "y_pred", "match"),
    [
        ([0, 1], [0], "same number"),
        ([[0, 1]], [0, 1], "one-dimensional"),
        ([], [], "at least one"),
        ([0, 3], [0, 1], "outside"),
        ([0, 1.5], [0, 1], "integer labels"),
        ([0, np.nan], [0, 1], "non-finite"),
        ([False, True], [0, 1], "booleans"),
    ],
)
def test_evaluate_predictions_rejects_invalid_label_vectors(
    y_true: object, y_pred: object, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        evaluate_predictions(y_true, y_pred)


def test_user_cluster_bootstrap_is_reproducible_and_json_safe() -> None:
    y_true = np.tile(np.array(LABELS), 4)
    y_pred = np.array([0, 1, 1, 0, 1, 2, 1, 1, 2, 0, 0, 2])
    users = np.repeat(["u1", "u2", "u3", "u4"], 3)

    first = user_cluster_bootstrap_macro_f1(
        y_true,
        y_pred,
        users,
        n_bootstrap=120,
        confidence_level=0.9,
        random_state=17,
    )
    second = user_cluster_bootstrap_macro_f1(
        y_true,
        y_pred,
        users,
        n_bootstrap=120,
        confidence_level=0.9,
        random_state=17,
    )

    assert first == second
    assert first["n_user_clusters"] == 4
    assert first["n_bootstrap"] == 120
    assert first["macro_f1"] == pytest.approx(
        evaluate_predictions(y_true, y_pred)["macro_f1"]
    )
    assert first["macro_f1_ci_lower"] <= first["macro_f1_ci_upper"]
    json.dumps(first, allow_nan=False)


def test_paired_cluster_bootstrap_uses_shared_resamples_and_is_reproducible() -> None:
    y_true = np.tile(np.array(LABELS), 4)
    baseline = np.array([0, 1, 1, 0, 1, 2, 1, 1, 2, 0, 0, 2])
    candidate = y_true.copy()
    users = np.repeat(["u1", "u2", "u3", "u4"], 3)

    first = paired_user_cluster_bootstrap_macro_f1(
        y_true,
        baseline,
        candidate,
        users,
        n_bootstrap=100,
        random_state=9,
    )
    second = paired_user_cluster_bootstrap_macro_f1(
        y_true,
        baseline,
        candidate,
        users,
        n_bootstrap=100,
        random_state=9,
    )

    assert first == second
    assert first["candidate_macro_f1"] == pytest.approx(1.0)
    assert first["macro_f1_delta"] > 0.0
    assert first["macro_f1_delta_ci_lower"] <= first["macro_f1_delta_ci_upper"]
    assert 0.0 <= first["probability_delta_positive"] <= 1.0
    json.dumps(first, allow_nan=False)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"user_ids": ["u1"]}, "align"),
        ({"user_ids": ["u1", None]}, "missing"),
        ({"user_ids": ["u1", "u2"], "n_bootstrap": 0}, "positive integer"),
        ({"user_ids": ["u1", "u2"], "confidence_level": 1.0}, "strictly"),
    ],
)
def test_cluster_bootstrap_rejects_invalid_inputs(
    kwargs: dict[str, object], match: str
) -> None:
    user_ids = kwargs.pop("user_ids")
    with pytest.raises(ValueError, match=match):
        user_cluster_bootstrap_macro_f1([0, 1], [0, 1], user_ids, **kwargs)


def test_confidence_abstention_curve_matches_hand_computed_coverage() -> None:
    curve = confidence_abstention_curve(
        [0, 1, 2, 0, 2],
        [0, 1, 2, 1, 0],
        [0.95, 0.8, 0.7, 0.4, 0.2],
        thresholds=[1.0, 0.0, 0.75, 0.75],
    )

    assert curve["threshold"].tolist() == [0.0, 0.75, 1.0]
    at_zero = curve.iloc[0]
    assert at_zero["n_retained"] == 5
    assert at_zero["coverage"] == pytest.approx(1.0)
    assert at_zero["accuracy"] == pytest.approx(3.0 / 5.0)
    assert at_zero["minority_coverage"] == pytest.approx(1.0)

    at_point_seven_five = curve.iloc[1]
    assert at_point_seven_five["n_retained"] == 2
    assert at_point_seven_five["coverage"] == pytest.approx(2.0 / 5.0)
    assert at_point_seven_five["accuracy"] == pytest.approx(1.0)
    assert at_point_seven_five["macro_f1"] == pytest.approx(2.0 / 3.0)
    assert at_point_seven_five["minority_coverage"] == pytest.approx(1.0 / 4.0)

    at_one = curve.iloc[2]
    assert at_one["n_retained"] == 0
    assert at_one["accuracy"] == 0.0
    assert at_one["macro_f1"] == 0.0
    assert np.isfinite(curve.select_dtypes(include=np.number).to_numpy()).all()


def test_abstention_accepts_probability_matrix_and_handles_no_minorities() -> None:
    probabilities = np.array([[0.1, 0.8, 0.1], [0.6, 0.3, 0.1]])
    curve = confidence_abstention_curve(
        [1, 1],
        [1, 0],
        probabilities,
        thresholds=[0.0, 1.0],
    )

    assert curve["minority_n_total"].tolist() == [0, 0]
    assert curve["minority_coverage"].tolist() == [0.0, 0.0]
    assert np.isfinite(curve.select_dtypes(include=np.number).to_numpy()).all()


@pytest.mark.parametrize(
    ("confidence", "kwargs", "match"),
    [
        ([0.9], {}, "align"),
        ([0.9, np.nan], {}, "finite"),
        ([0.9, 1.1], {}, r"\[0, 1\]"),
        (np.ones((2, 2)), {}, "shape"),
        (np.array([[0.2, 0.2, 0.2], [0.1, 0.8, 0.1]]), {}, "sum"),
        ([0.9, 0.8], {"thresholds": []}, "non-empty"),
        ([0.9, 0.8], {"thresholds": [0.5, np.inf]}, "finite"),
        ([0.9, 0.8], {"minority_labels": [0, 0]}, "duplicates"),
        ([0.9, 0.8], {"minority_labels": [3]}, "outside"),
    ],
)
def test_confidence_abstention_rejects_invalid_inputs(
    confidence: object, kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        confidence_abstention_curve([0, 1], [0, 1], confidence, **kwargs)


def test_confusion_matrix_rejects_unknown_normalization() -> None:
    with pytest.raises(ValueError, match="normalize"):
        confusion_matrix_frame([0], [0], normalize="rows")


def test_public_class_contract_is_fixed() -> None:
    assert LABELS == (0, 1, 2)
    assert CLASS_NAMES == ("small", "fit", "large")

