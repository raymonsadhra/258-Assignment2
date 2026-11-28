"""Evaluation utilities for the three-class clothing-fit task.

The public functions in this module deliberately use the fixed ordinal label
contract ``small=0, fit=1, large=2``.  Metric dictionaries are flat and contain
only JSON-safe scalar values so that experiment runners can write them directly
to CSV/JSON artifacts.
"""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)


LABELS: tuple[int, int, int] = (0, 1, 2)
CLASS_NAMES: tuple[str, str, str] = ("small", "fit", "large")
LABEL_TO_NAME: dict[int, str] = dict(zip(LABELS, CLASS_NAMES, strict=True))
MINORITY_LABELS: tuple[int, int] = (0, 2)

_N_CLASSES = len(LABELS)
# Float32 sparse pipelines can accumulate ~1e-7 row-sum drift even though the
# estimator emits valid probabilities.  This tolerance accepts that numerical
# noise, then normalizes exactly; it remains far below any meaningful metric
# resolution and still rejects malformed probability matrices.
_PROBABILITY_TOLERANCE = 1e-6


def _as_label_vector(values: Any, *, name: str) -> np.ndarray:
    """Validate and return a one-dimensional integer label array."""

    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {array.shape}.")
    if array.size == 0:
        raise ValueError(f"{name} must contain at least one observation.")
    if array.dtype.kind == "b":
        raise ValueError(f"{name} must use integer labels {list(LABELS)}, not booleans.")

    try:
        numeric = np.asarray(array, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain only labels {list(LABELS)}.") from exc

    if not np.all(np.isfinite(numeric)):
        raise ValueError(f"{name} contains missing or non-finite labels.")
    if not np.all(numeric == np.floor(numeric)):
        raise ValueError(f"{name} must contain integer labels {list(LABELS)}.")

    integer = numeric.astype(np.int64)
    valid = np.isin(integer, LABELS)
    if not np.all(valid):
        invalid = sorted(np.unique(integer[~valid]).tolist())
        raise ValueError(
            f"{name} contains labels outside the fixed class order "
            f"{list(LABELS)}: {invalid}."
        )
    return integer


def _validate_prediction_vectors(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    truth = _as_label_vector(y_true, name="y_true")
    prediction = _as_label_vector(y_pred, name="y_pred")
    if truth.shape[0] != prediction.shape[0]:
        raise ValueError(
            "y_true and y_pred must contain the same number of observations; "
            f"got {truth.shape[0]} and {prediction.shape[0]}."
        )
    return truth, prediction


def _as_score_matrix(
    values: Any,
    *,
    n_samples: int,
    name: str,
    probabilities: bool,
) -> np.ndarray:
    """Validate score/probability columns in fixed ``LABELS`` order."""

    try:
        matrix = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric matrix.") from exc

    expected_shape = (n_samples, _N_CLASSES)
    if matrix.ndim != 2 or matrix.shape != expected_shape:
        raise ValueError(
            f"{name} must have shape {expected_shape} with columns ordered as "
            f"{list(CLASS_NAMES)}; got {matrix.shape}."
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values.")

    if probabilities:
        if np.any(matrix < -_PROBABILITY_TOLERANCE) or np.any(
            matrix > 1.0 + _PROBABILITY_TOLERANCE
        ):
            raise ValueError(f"{name} values must lie in [0, 1].")
        row_sums = matrix.sum(axis=1)
        if not np.allclose(
            row_sums,
            1.0,
            atol=_PROBABILITY_TOLERANCE,
            rtol=_PROBABILITY_TOLERANCE,
        ):
            raise ValueError(f"Each row of {name} must sum to 1.")

        # Tolerate harmless floating-point drift at the interval endpoints and
        # return exact probability rows for downstream log loss.
        matrix = np.clip(matrix, 0.0, 1.0)
        matrix = matrix / matrix.sum(axis=1, keepdims=True)

    return matrix


def _optional_duration(value: Any, *, name: str) -> float | None:
    if value is None:
        return None
    try:
        duration = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite, non-negative number or None.") from exc
    if not np.isfinite(duration) or duration < 0.0:
        raise ValueError(f"{name} must be a finite, non-negative number or None.")
    return duration


def evaluate_predictions(
    y_true: Any,
    y_pred: Any,
    *,
    scores: Any | None = None,
    probabilities: Any | None = None,
    fit_time_seconds: float | None = None,
    inference_time_seconds: float | None = None,
) -> dict[str, int | float | str | bool | None]:
    """Evaluate hard predictions and optional continuous class outputs.

    Parameters
    ----------
    y_true, y_pred:
        One-dimensional labels using the fixed order ``0=small, 1=fit,
        2=large``.
    scores:
        Optional finite decision-score matrix with one column per fixed class.
        Raw scores support one-vs-rest ROC-AUC and average precision but not log
        loss.
    probabilities:
        Optional probability matrix in fixed class order.  Rows must be finite,
        lie in ``[0, 1]``, and sum to one.  Probabilities support the score
        metrics and multiclass log loss.
    fit_time_seconds, inference_time_seconds:
        Optional measured model runtimes.  They are validated and copied into
        the returned flat record.

    Notes
    -----
    Macro precision/recall/F1 always average all three fixed classes, assigning
    zero to an unsupported class.  Balanced accuracy follows its conventional
    definition and averages recall over classes present in ``y_true``.  For an
    absent one-vs-rest class, AUC/AP is returned as ``None``; macro AUC averages
    only the valid class AUCs, and ``roc_auc_ovr_valid_classes`` makes that
    denominator explicit.
    """

    truth, prediction = _validate_prediction_vectors(y_true, y_pred)
    if scores is not None and probabilities is not None:
        raise ValueError("Provide either scores or probabilities, not both.")

    fit_time = _optional_duration(fit_time_seconds, name="fit_time_seconds")
    inference_time = _optional_duration(
        inference_time_seconds, name="inference_time_seconds"
    )
    total_time = (
        None
        if fit_time is None and inference_time is None
        else float((fit_time or 0.0) + (inference_time or 0.0))
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        truth,
        prediction,
        labels=LABELS,
        average=None,
        zero_division=0,
    )
    supported = support > 0
    balanced_accuracy = float(np.mean(recall[supported]))
    absolute_error = np.abs(truth - prediction)
    severe_mask = absolute_error == 2

    result: dict[str, int | float | str | bool | None] = {
        "n_samples": int(truth.size),
        "accuracy": float(accuracy_score(truth, prediction)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "balanced_accuracy": balanced_accuracy,
        "balanced_error_rate": float(1.0 - balanced_accuracy),
        "ordinal_mae": float(np.mean(absolute_error)),
        "severe_small_large_error_count": int(np.sum(severe_mask)),
        "severe_small_large_error_rate": float(np.mean(severe_mask)),
        "fit_time_seconds": fit_time,
        "inference_time_seconds": inference_time,
        "total_time_seconds": total_time,
        "has_continuous_scores": bool(scores is not None or probabilities is not None),
        "score_source": (
            "probabilities"
            if probabilities is not None
            else "scores" if scores is not None else None
        ),
    }

    for index, class_name in enumerate(CLASS_NAMES):
        result[f"precision_{class_name}"] = float(precision[index])
        result[f"recall_{class_name}"] = float(recall[index])
        result[f"f1_{class_name}"] = float(f1[index])
        result[f"support_{class_name}"] = int(support[index])
        result[f"roc_auc_ovr_{class_name}"] = None
        result[f"average_precision_{class_name}"] = None

    result["roc_auc_ovr_macro"] = None
    result["roc_auc_ovr_valid_classes"] = 0
    result["average_precision_valid_classes"] = 0
    result["log_loss"] = None

    continuous: np.ndarray | None = None
    if scores is not None:
        continuous = _as_score_matrix(
            scores,
            n_samples=truth.size,
            name="scores",
            probabilities=False,
        )
    elif probabilities is not None:
        continuous = _as_score_matrix(
            probabilities,
            n_samples=truth.size,
            name="probabilities",
            probabilities=True,
        )

    if continuous is not None:
        valid_aucs: list[float] = []
        valid_average_precision = 0
        for index, (label, class_name) in enumerate(zip(LABELS, CLASS_NAMES, strict=True)):
            binary_truth = (truth == label).astype(np.int8)
            # Both a positive and a negative example are required for a
            # meaningful one-vs-rest discrimination metric.
            if np.unique(binary_truth).size < 2:
                continue
            auc = float(roc_auc_score(binary_truth, continuous[:, index]))
            average_precision = float(
                average_precision_score(binary_truth, continuous[:, index])
            )
            result[f"roc_auc_ovr_{class_name}"] = auc
            result[f"average_precision_{class_name}"] = average_precision
            valid_aucs.append(auc)
            valid_average_precision += 1

        result["roc_auc_ovr_valid_classes"] = int(len(valid_aucs))
        result["average_precision_valid_classes"] = int(valid_average_precision)
        if valid_aucs:
            result["roc_auc_ovr_macro"] = float(np.mean(valid_aucs))

    if probabilities is not None:
        # ``continuous`` is the validated/normalized probability matrix here.
        assert continuous is not None
        result["log_loss"] = float(log_loss(truth, continuous, labels=LABELS))

    return result


def confusion_matrix_frame(
    y_true: Any,
    y_pred: Any,
    *,
    normalize: str | None = None,
) -> pd.DataFrame:
    """Return a labeled confusion matrix in fixed small/fit/large order.

    ``normalize`` accepts the scikit-learn values ``None``, ``"true"``,
    ``"pred"``, or ``"all"``.  Empty rows/columns are represented by finite
    zeros rather than NaNs.
    """

    truth, prediction = _validate_prediction_vectors(y_true, y_pred)
    if normalize not in (None, "true", "pred", "all"):
        raise ValueError("normalize must be one of None, 'true', 'pred', or 'all'.")
    matrix = confusion_matrix(
        truth,
        prediction,
        labels=LABELS,
        normalize=normalize,
    )
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    return pd.DataFrame(
        matrix,
        index=pd.Index(CLASS_NAMES, name="actual"),
        columns=pd.Index(CLASS_NAMES, name="predicted"),
    )


def _validate_bootstrap_parameters(
    *, n_bootstrap: int, confidence_level: float
) -> tuple[int, float]:
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, Integral):
        raise ValueError("n_bootstrap must be a positive integer.")
    n_bootstrap = int(n_bootstrap)
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be a positive integer.")

    try:
        confidence_level = float(confidence_level)
    except (TypeError, ValueError) as exc:
        raise ValueError("confidence_level must lie strictly between 0 and 1.") from exc
    if not np.isfinite(confidence_level) or not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between 0 and 1.")
    return n_bootstrap, confidence_level


def _cluster_codes(user_ids: Any, *, n_samples: int) -> tuple[np.ndarray, int]:
    users = np.asarray(user_ids, dtype=object)
    if users.ndim != 1:
        raise ValueError(f"user_ids must be one-dimensional; got shape {users.shape}.")
    if users.shape[0] != n_samples:
        raise ValueError(
            "user_ids must align one-to-one with predictions; "
            f"got {users.shape[0]} IDs for {n_samples} rows."
        )
    if pd.isna(users).any():
        raise ValueError("user_ids must not contain missing cluster identifiers.")
    for user in users:
        try:
            hash(user)
        except TypeError as exc:
            raise ValueError("Every user_ids value must be hashable.") from exc

    codes, uniques = pd.factorize(users, sort=False)
    if np.any(codes < 0):  # Defensive; missing values were already rejected.
        raise ValueError("user_ids must not contain missing cluster identifiers.")
    return codes.astype(np.int64, copy=False), int(len(uniques))


def _confusion_by_cluster(
    truth: np.ndarray,
    prediction: np.ndarray,
    cluster_codes: np.ndarray,
    n_clusters: int,
) -> np.ndarray:
    flat = np.zeros((n_clusters, _N_CLASSES * _N_CLASSES), dtype=np.int64)
    cells = truth * _N_CLASSES + prediction
    np.add.at(flat, (cluster_codes, cells), 1)
    return flat


def _macro_f1_from_flat_confusion(flat_confusion: np.ndarray) -> float:
    matrix = np.asarray(flat_confusion, dtype=float).reshape(_N_CLASSES, _N_CLASSES)
    true_positive = np.diag(matrix)
    actual = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros(_N_CLASSES, dtype=float),
        where=predicted != 0,
    )
    recall = np.divide(
        true_positive,
        actual,
        out=np.zeros(_N_CLASSES, dtype=float),
        where=actual != 0,
    )
    denominator = precision + recall
    f1 = np.divide(
        2.0 * precision * recall,
        denominator,
        out=np.zeros(_N_CLASSES, dtype=float),
        where=denominator != 0,
    )
    return float(np.mean(f1))


def _bootstrap_interval(
    values: np.ndarray, *, confidence_level: float
) -> tuple[float, float]:
    tail = (1.0 - confidence_level) / 2.0
    lower, upper = np.quantile(values, [tail, 1.0 - tail])
    return float(lower), float(upper)


def user_cluster_bootstrap_macro_f1(
    y_true: Any,
    y_pred: Any,
    user_ids: Any,
    *,
    n_bootstrap: int = 500,
    confidence_level: float = 0.95,
    random_state: int | np.random.Generator | None = 42,
) -> dict[str, int | float | str]:
    """Estimate a percentile CI for macro-F1 by resampling whole users.

    Each replicate samples ``n_users`` user clusters with replacement and
    carries all rows belonging to each selected user.  Per-user confusion
    matrices are aggregated before resampling, avoiding repeated transaction
    materialization on the full dataset.
    """

    truth, prediction = _validate_prediction_vectors(y_true, y_pred)
    n_bootstrap, confidence_level = _validate_bootstrap_parameters(
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
    )
    codes, n_clusters = _cluster_codes(user_ids, n_samples=truth.size)
    clustered = _confusion_by_cluster(truth, prediction, codes, n_clusters)
    rng = np.random.default_rng(random_state)
    replicates = np.empty(n_bootstrap, dtype=float)

    for replicate in range(n_bootstrap):
        sampled = rng.integers(0, n_clusters, size=n_clusters)
        weights = np.bincount(sampled, minlength=n_clusters)
        replicate_confusion = weights @ clustered
        replicates[replicate] = _macro_f1_from_flat_confusion(replicate_confusion)

    lower, upper = _bootstrap_interval(replicates, confidence_level=confidence_level)
    point = _macro_f1_from_flat_confusion(clustered.sum(axis=0))
    return {
        "n_samples": int(truth.size),
        "n_user_clusters": int(n_clusters),
        "n_bootstrap": int(n_bootstrap),
        "confidence_level": float(confidence_level),
        "ci_method": "user_cluster_percentile",
        "macro_f1": point,
        "bootstrap_macro_f1_mean": float(np.mean(replicates)),
        "bootstrap_macro_f1_std": float(
            np.std(replicates, ddof=1) if n_bootstrap > 1 else 0.0
        ),
        "macro_f1_ci_lower": lower,
        "macro_f1_ci_upper": upper,
    }


def paired_user_cluster_bootstrap_macro_f1(
    y_true: Any,
    y_pred_baseline: Any,
    y_pred_candidate: Any,
    user_ids: Any,
    *,
    n_bootstrap: int = 500,
    confidence_level: float = 0.95,
    random_state: int | np.random.Generator | None = 42,
) -> dict[str, int | float | str]:
    """Return a paired user-cluster bootstrap CI for candidate-minus-baseline F1."""

    truth, baseline = _validate_prediction_vectors(y_true, y_pred_baseline)
    candidate = _as_label_vector(y_pred_candidate, name="y_pred_candidate")
    if candidate.shape[0] != truth.shape[0]:
        raise ValueError(
            "y_true and y_pred_candidate must contain the same number of "
            f"observations; got {truth.shape[0]} and {candidate.shape[0]}."
        )
    n_bootstrap, confidence_level = _validate_bootstrap_parameters(
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
    )
    codes, n_clusters = _cluster_codes(user_ids, n_samples=truth.size)
    baseline_clustered = _confusion_by_cluster(truth, baseline, codes, n_clusters)
    candidate_clustered = _confusion_by_cluster(truth, candidate, codes, n_clusters)

    rng = np.random.default_rng(random_state)
    deltas = np.empty(n_bootstrap, dtype=float)
    for replicate in range(n_bootstrap):
        sampled = rng.integers(0, n_clusters, size=n_clusters)
        weights = np.bincount(sampled, minlength=n_clusters)
        baseline_f1 = _macro_f1_from_flat_confusion(weights @ baseline_clustered)
        candidate_f1 = _macro_f1_from_flat_confusion(weights @ candidate_clustered)
        deltas[replicate] = candidate_f1 - baseline_f1

    baseline_point = _macro_f1_from_flat_confusion(baseline_clustered.sum(axis=0))
    candidate_point = _macro_f1_from_flat_confusion(candidate_clustered.sum(axis=0))
    lower, upper = _bootstrap_interval(deltas, confidence_level=confidence_level)
    return {
        "n_samples": int(truth.size),
        "n_user_clusters": int(n_clusters),
        "n_bootstrap": int(n_bootstrap),
        "confidence_level": float(confidence_level),
        "ci_method": "paired_user_cluster_percentile",
        "baseline_macro_f1": baseline_point,
        "candidate_macro_f1": candidate_point,
        "macro_f1_delta": float(candidate_point - baseline_point),
        "bootstrap_delta_mean": float(np.mean(deltas)),
        "bootstrap_delta_std": float(
            np.std(deltas, ddof=1) if n_bootstrap > 1 else 0.0
        ),
        "macro_f1_delta_ci_lower": lower,
        "macro_f1_delta_ci_upper": upper,
        "probability_delta_positive": float(np.mean(deltas > 0.0)),
    }


# Short aliases retain the important cluster semantics while making the
# functions convenient to discover from experiment scripts.
cluster_bootstrap_macro_f1 = user_cluster_bootstrap_macro_f1
paired_cluster_bootstrap_macro_f1 = paired_user_cluster_bootstrap_macro_f1


def confidence_abstention_curve(
    y_true: Any,
    y_pred: Any,
    confidence: Any,
    *,
    thresholds: Sequence[float] | np.ndarray | None = None,
    minority_labels: Sequence[int] = MINORITY_LABELS,
) -> pd.DataFrame:
    """Evaluate performance when retaining predictions above a confidence cutoff.

    ``confidence`` may be either a one-dimensional confidence vector or a valid
    ``(n_samples, 3)`` probability matrix, in which case row maxima are used.
    ``minority_coverage`` is the fraction of all true small/large observations
    retained at a threshold.  Empty retained sets and datasets with no minority
    observations produce finite zeros rather than NaN/inf.
    """

    truth, prediction = _validate_prediction_vectors(y_true, y_pred)
    confidence_array = np.asarray(confidence)
    if confidence_array.ndim == 2:
        probability_matrix = _as_score_matrix(
            confidence_array,
            n_samples=truth.size,
            name="confidence probability matrix",
            probabilities=True,
        )
        confidence_values = probability_matrix.max(axis=1)
    elif confidence_array.ndim == 1:
        if confidence_array.shape[0] != truth.shape[0]:
            raise ValueError(
                "confidence must align one-to-one with predictions; "
                f"got {confidence_array.shape[0]} values for {truth.shape[0]} rows."
            )
        try:
            confidence_values = np.asarray(confidence_array, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("confidence must contain numeric values in [0, 1].") from exc
        if not np.all(np.isfinite(confidence_values)):
            raise ValueError("confidence must contain only finite values.")
        if np.any(confidence_values < 0.0) or np.any(confidence_values > 1.0):
            raise ValueError("confidence values must lie in [0, 1].")
    else:
        raise ValueError(
            "confidence must be a one-dimensional vector or an (n_samples, 3) "
            f"probability matrix; got shape {confidence_array.shape}."
        )

    minority_array = np.asarray(tuple(minority_labels))
    if minority_array.ndim != 1 or minority_array.size == 0:
        raise ValueError("minority_labels must be a non-empty subset of fixed labels.")
    minority_array = _as_label_vector(minority_array, name="minority_labels")
    if np.unique(minority_array).size != minority_array.size:
        raise ValueError("minority_labels must not contain duplicates.")

    if thresholds is None:
        threshold_values = np.linspace(0.0, 1.0, 21, dtype=float)
    else:
        try:
            threshold_values = np.asarray(thresholds, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("thresholds must be a finite one-dimensional sequence.") from exc
        if threshold_values.ndim != 1 or threshold_values.size == 0:
            raise ValueError("thresholds must be a non-empty one-dimensional sequence.")
        if not np.all(np.isfinite(threshold_values)):
            raise ValueError("thresholds must contain only finite values.")
        if np.any(threshold_values < 0.0) or np.any(threshold_values > 1.0):
            raise ValueError("thresholds must lie in [0, 1].")
        threshold_values = np.unique(threshold_values)

    minority_mask = np.isin(truth, minority_array)
    minority_total = int(np.sum(minority_mask))
    rows: list[dict[str, int | float]] = []
    for threshold in threshold_values:
        retained_mask = confidence_values >= threshold
        retained = int(np.sum(retained_mask))
        minority_retained = int(np.sum(retained_mask & minority_mask))
        if retained:
            retained_truth = truth[retained_mask]
            retained_prediction = prediction[retained_mask]
            retained_accuracy = float(accuracy_score(retained_truth, retained_prediction))
            _, _, retained_f1, _ = precision_recall_fscore_support(
                retained_truth,
                retained_prediction,
                labels=LABELS,
                average=None,
                zero_division=0,
            )
            retained_macro_f1 = float(np.mean(retained_f1))
        else:
            retained_accuracy = 0.0
            retained_macro_f1 = 0.0

        rows.append(
            {
                "threshold": float(threshold),
                "n_retained": retained,
                "n_abstained": int(truth.size - retained),
                "coverage": float(retained / truth.size),
                "accuracy": retained_accuracy,
                "macro_f1": retained_macro_f1,
                "minority_n_total": minority_total,
                "minority_n_retained": minority_retained,
                "minority_coverage": float(
                    minority_retained / minority_total if minority_total else 0.0
                ),
            }
        )

    return pd.DataFrame.from_records(rows)


__all__ = [
    "CLASS_NAMES",
    "LABELS",
    "LABEL_TO_NAME",
    "MINORITY_LABELS",
    "cluster_bootstrap_macro_f1",
    "confidence_abstention_curve",
    "confusion_matrix_frame",
    "evaluate_predictions",
    "paired_cluster_bootstrap_macro_f1",
    "paired_user_cluster_bootstrap_macro_f1",
    "user_cluster_bootstrap_macro_f1",
]
