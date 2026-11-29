"""Non-interactive, reusable plots for experiment reporting.

All public helpers save a PNG, close the Matplotlib figure, and return the
resulting :class:`~pathlib.Path`.  DataFrame inputs are copied before sorting or
numeric coercion so callers can safely reuse their experiment tables.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any

import matplotlib

# Experiment scripts and CI may run without a display server.
matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score, precision_recall_curve


CLASS_NAMES: tuple[str, str, str] = ("small", "fit", "large")
LABELS: tuple[int, int, int] = (0, 1, 2)
_COLORS: tuple[str, ...] = (
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#E45756",
    "#72B7B2",
    "#B279A2",
)


def _png_path(output_path: str | PathLike[str]) -> Path:
    path = Path(output_path)
    if not path.name:
        raise ValueError("output_path must name a PNG file.")
    if not path.suffix:
        path = path.with_suffix(".png")
    elif path.suffix.lower() != ".png":
        raise ValueError("output_path must have a .png extension.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _save_and_close(fig: Figure, output_path: str | PathLike[str]) -> Path:
    path = _png_path(output_path)
    try:
        if not fig.get_constrained_layout():
            fig.tight_layout()
        fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)
    return path


def _tidy_frame(
    data: pd.DataFrame,
    *,
    required: Sequence[str],
    numeric: Sequence[str] = (),
    name: str = "data",
) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")
    if data.empty:
        raise ValueError(f"{name} must contain at least one row.")
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}.")

    frame = data.copy(deep=True)
    for column in numeric:
        try:
            values = pd.to_numeric(frame[column], errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Column {column!r} must be numeric.") from exc
        if not np.isfinite(values.to_numpy()).all():
            raise ValueError(f"Column {column!r} must contain only finite values.")
        frame[column] = values
    return frame


def _ordered_values(series: pd.Series) -> list[Any]:
    values = series.drop_duplicates().tolist()
    if any(pd.isna(value) for value in values):
        raise ValueError(f"Column {series.name!r} must not contain missing values.")
    return values


def _metric_ylim(ax: Axes, values: np.ndarray) -> None:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        ax.set_ylim(0.0, 1.0)
        return
    lower = min(0.0, float(finite.min()) * 1.1)
    upper = max(1.0, float(finite.max()) * 1.12)
    if lower == upper:
        upper = lower + 1.0
    ax.set_ylim(lower, upper)


def _label_bars(ax: Axes, bars: Any, *, decimals: int = 3) -> None:
    for bar in bars:
        height = float(bar.get_height())
        if np.isfinite(height):
            ax.annotate(
                f"{height:.{decimals}f}",
                (bar.get_x() + bar.get_width() / 2.0, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )


def _grouped_metric_bars(
    ax: Axes,
    frame: pd.DataFrame,
    *,
    category_column: str,
    series_column: str,
    value_column: str,
    annotate: bool = False,
) -> tuple[list[Any], list[Any]]:
    if frame.duplicated([category_column, series_column]).any():
        raise ValueError(
            f"Rows must be unique by {category_column!r} and {series_column!r}."
        )
    categories = _ordered_values(frame[category_column])
    series_values = _ordered_values(frame[series_column])
    positions = np.arange(len(categories), dtype=float)
    width = 0.8 / max(1, len(series_values))
    lookup = frame.set_index([category_column, series_column])[value_column]

    for index, series_value in enumerate(series_values):
        heights = np.array(
            [lookup.get((category, series_value), np.nan) for category in categories],
            dtype=float,
        )
        offsets = positions - 0.4 + width / 2.0 + index * width
        bars = ax.bar(
            offsets,
            heights,
            width=width,
            label=str(series_value),
            color=_COLORS[index % len(_COLORS)],
        )
        if annotate:
            _label_bars(ax, bars)

    ax.set_xticks(positions, [str(value) for value in categories])
    ax.tick_params(axis="x", rotation=25)
    ax.set_ylabel(value_column.replace("_", " ").title())
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title=series_column.replace("_", " ").title(), frameon=False)
    _metric_ylim(ax, frame[value_column].to_numpy())
    return categories, series_values


def plot_normalized_confusion_matrices(
    matrices: Mapping[str, Any],
    output_path: str | PathLike[str],
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    title: str = "Normalized confusion matrices",
) -> Path:
    """Plot row-normalized confusion matrices for one or more models.

    ``matrices`` maps a display name to a square count matrix (NumPy-like or a
    DataFrame).  Rows are actual classes and columns are predicted classes.
    Zero-support rows remain finite zeros.
    """

    if not isinstance(matrices, Mapping) or not matrices:
        raise ValueError("matrices must be a non-empty model-to-matrix mapping.")
    names = tuple(str(name) for name in class_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("class_names must be non-empty and unique.")

    normalized: list[tuple[str, np.ndarray]] = []
    expected_shape = (len(names), len(names))
    for model, value in matrices.items():
        try:
            matrix = np.array(value, dtype=float, copy=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Confusion matrix for {model!r} must be numeric.") from exc
        if matrix.shape != expected_shape:
            raise ValueError(
                f"Confusion matrix for {model!r} must have shape {expected_shape}; "
                f"got {matrix.shape}."
            )
        if not np.isfinite(matrix).all() or np.any(matrix < 0.0):
            raise ValueError("Confusion matrices must contain finite non-negative values.")
        row_totals = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(
            matrix,
            row_totals,
            out=np.zeros_like(matrix, dtype=float),
            where=row_totals != 0.0,
        )
        normalized.append((str(model), matrix))

    n_models = len(normalized)
    n_columns = min(3, n_models)
    n_rows = int(np.ceil(n_models / n_columns))
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(4.2 * n_columns, 3.8 * n_rows),
        squeeze=False,
        layout="constrained",
    )
    images = []
    for axis, (model, matrix) in zip(axes.flat, normalized, strict=False):
        image = axis.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0)
        images.append(image)
        axis.set_title(model)
        axis.set_xlabel("Predicted label")
        axis.set_ylabel("Actual label")
        axis.set_xticks(range(len(names)), names, rotation=30, ha="right")
        axis.set_yticks(range(len(names)), names)
        for row in range(len(names)):
            for column in range(len(names)):
                value = matrix[row, column]
                axis.text(
                    column,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="white" if value >= 0.5 else "#222222",
                    fontsize=9,
                )
    for axis in list(axes.flat)[n_models:]:
        axis.set_visible(False)
    fig.suptitle(title, fontsize=14)
    fig.colorbar(images[0], ax=list(axes.flat)[:n_models], fraction=0.025, pad=0.03)
    return _save_and_close(fig, output_path)


def plot_accuracy_macro_f1(
    metrics: pd.DataFrame,
    output_path: str | PathLike[str],
    *,
    model_column: str = "model",
    accuracy_column: str = "accuracy",
    macro_f1_column: str = "macro_f1",
    title: str = "Accuracy and macro-F1 by model",
) -> Path:
    """Save a grouped accuracy-versus-macro-F1 model comparison."""

    frame = _tidy_frame(
        metrics,
        required=[model_column, accuracy_column, macro_f1_column],
        numeric=[accuracy_column, macro_f1_column],
        name="metrics",
    )
    models = _ordered_values(frame[model_column])
    if len(models) != len(frame):
        raise ValueError(f"{model_column!r} must identify one row per model.")
    positions = np.arange(len(frame), dtype=float)
    width = 0.36
    fig, axis = plt.subplots(figsize=(max(6.5, len(frame) * 1.2), 4.6))
    accuracy_bars = axis.bar(
        positions - width / 2.0,
        frame[accuracy_column],
        width,
        label="Accuracy",
        color=_COLORS[0],
    )
    f1_bars = axis.bar(
        positions + width / 2.0,
        frame[macro_f1_column],
        width,
        label="Macro-F1",
        color=_COLORS[1],
    )
    _label_bars(axis, accuracy_bars)
    _label_bars(axis, f1_bars)
    axis.set_xticks(positions, [str(model) for model in models], rotation=25, ha="right")
    axis.set_ylabel("Score")
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    _metric_ylim(
        axis,
        frame[[accuracy_column, macro_f1_column]].to_numpy().ravel(),
    )
    return _save_and_close(fig, output_path)


def plot_small_large_precision_recall(
    y_true: Sequence[int] | np.ndarray,
    model_scores: Mapping[str, Any],
    output_path: str | PathLike[str],
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    title: str = "Small/large one-vs-rest precision-recall curves",
) -> Path:
    """Plot one-vs-rest PR curves for the small and large classes.

    Every mapping value must be an ``(n_samples, 3)`` score or probability
    matrix in the fixed ``small, fit, large`` column order.
    """

    truth = np.array(y_true, copy=True)
    if truth.ndim != 1 or truth.size == 0:
        raise ValueError("y_true must be a non-empty one-dimensional array.")
    try:
        truth_numeric = np.asarray(truth, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("y_true must contain fixed integer labels 0, 1, and 2.") from exc
    if not np.isfinite(truth_numeric).all() or not np.all(truth_numeric == np.floor(truth_numeric)):
        raise ValueError("y_true must contain fixed integer labels 0, 1, and 2.")
    truth_integer = truth_numeric.astype(int)
    if not np.isin(truth_integer, LABELS).all():
        raise ValueError("y_true must contain only fixed labels 0, 1, and 2.")
    if not isinstance(model_scores, Mapping) or not model_scores:
        raise ValueError("model_scores must be a non-empty model-to-score mapping.")
    names = tuple(str(name) for name in class_names)
    if len(names) != len(LABELS):
        raise ValueError("class_names must contain exactly three names.")

    validated_scores: list[tuple[str, np.ndarray]] = []
    expected_shape = (truth_integer.size, len(LABELS))
    for model, values in model_scores.items():
        try:
            scores = np.array(values, dtype=float, copy=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Scores for {model!r} must be numeric.") from exc
        if scores.shape != expected_shape:
            raise ValueError(
                f"Scores for {model!r} must have shape {expected_shape}; got {scores.shape}."
            )
        if not np.isfinite(scores).all():
            raise ValueError(f"Scores for {model!r} must be finite.")
        validated_scores.append((str(model), scores))

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), sharex=True, sharey=True)
    for axis, class_index in zip(axes, (0, 2), strict=True):
        binary_truth = (truth_integer == class_index).astype(int)
        for model_index, (model, scores) in enumerate(validated_scores):
            if binary_truth.sum() == 0:
                recall = np.array([1.0, 0.0])
                precision = np.array([0.0, 0.0])
                average_precision = 0.0
            else:
                precision, recall, _ = precision_recall_curve(
                    binary_truth,
                    scores[:, class_index],
                )
                average_precision = float(
                    average_precision_score(binary_truth, scores[:, class_index])
                )
            axis.step(
                recall,
                precision,
                where="post",
                linewidth=2,
                color=_COLORS[model_index % len(_COLORS)],
                label=f"{model} (AP={average_precision:.3f})",
            )
        prevalence = float(np.mean(binary_truth))
        axis.axhline(prevalence, color="#777777", linestyle=":", linewidth=1)
        axis.set_title(f"{names[class_index].title()} vs rest")
        axis.set_xlabel("Recall")
        axis.set_xlim(0.0, 1.02)
        axis.set_ylim(0.0, 1.02)
        axis.grid(alpha=0.2)
        axis.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Precision")
    fig.suptitle(title, fontsize=14)
    return _save_and_close(fig, output_path)


def plot_feature_ablation(
    ablations: pd.DataFrame,
    output_path: str | PathLike[str],
    *,
    feature_column: str = "feature_set",
    macro_f1_column: str = "macro_f1",
    recall_column: str = "macro_recall",
    title: str = "Feature ablation performance",
) -> Path:
    """Plot macro-F1 and macro recall for ordered feature ablations."""

    frame = _tidy_frame(
        ablations,
        required=[feature_column, macro_f1_column, recall_column],
        numeric=[macro_f1_column, recall_column],
        name="ablations",
    )
    features = _ordered_values(frame[feature_column])
    if len(features) != len(frame):
        raise ValueError(f"{feature_column!r} must identify one row per feature set.")
    positions = np.arange(len(frame), dtype=float)
    width = 0.36
    fig, axis = plt.subplots(figsize=(max(7.0, len(frame) * 1.25), 4.8))
    f1_bars = axis.bar(
        positions - width / 2.0,
        frame[macro_f1_column],
        width,
        label="Macro-F1",
        color=_COLORS[0],
    )
    recall_bars = axis.bar(
        positions + width / 2.0,
        frame[recall_column],
        width,
        label="Macro recall",
        color=_COLORS[2],
    )
    _label_bars(axis, f1_bars)
    _label_bars(axis, recall_bars)
    axis.set_xticks(positions, [str(value) for value in features], rotation=25, ha="right")
    axis.set_ylabel("Score")
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    _metric_ylim(axis, frame[[macro_f1_column, recall_column]].to_numpy().ravel())
    return _save_and_close(fig, output_path)


def plot_regularization_curves(
    results: pd.DataFrame,
    output_path: str | PathLike[str],
    *,
    parameter_column: str = "regularization",
    train_column: str = "train_macro_f1",
    validation_column: str = "validation_macro_f1",
    selected_value: float | None = None,
    log_x: bool = True,
    title: str = "Regularization selection",
) -> Path:
    """Plot train/validation curves and mark the selected hyperparameter.

    If ``selected_value`` is omitted, a single truthy ``selected`` row is used
    when present; otherwise the best validation row is marked.
    """

    frame = _tidy_frame(
        results,
        required=[parameter_column, train_column, validation_column],
        numeric=[parameter_column, train_column, validation_column],
        name="results",
    ).sort_values(parameter_column, kind="stable")
    if frame[parameter_column].duplicated().any():
        raise ValueError(f"{parameter_column!r} values must be unique.")

    if selected_value is None and "selected" in frame.columns:
        selected_mask = frame["selected"].astype(bool).to_numpy()
        if int(selected_mask.sum()) > 1:
            raise ValueError("At most one row may be marked selected.")
        if selected_mask.any():
            selected_value = float(frame.loc[selected_mask, parameter_column].iloc[0])
    if selected_value is None:
        selected_index = frame[validation_column].idxmax()
        selected_value = float(frame.loc[selected_index, parameter_column])
    selected_value = float(selected_value)
    if not np.isfinite(selected_value):
        raise ValueError("selected_value must be finite.")
    matches = np.isclose(frame[parameter_column].to_numpy(), selected_value)
    if not matches.any():
        raise ValueError("selected_value must match a plotted regularization value.")
    selected_row = frame.iloc[int(np.flatnonzero(matches)[0])]

    fig, axis = plt.subplots(figsize=(7.2, 4.6))
    axis.plot(
        frame[parameter_column],
        frame[train_column],
        marker="o",
        linewidth=2,
        color=_COLORS[0],
        label="Train macro-F1",
    )
    axis.plot(
        frame[parameter_column],
        frame[validation_column],
        marker="o",
        linewidth=2,
        color=_COLORS[1],
        label="Validation macro-F1",
    )
    axis.scatter(
        [selected_value],
        [float(selected_row[validation_column])],
        marker="*",
        s=180,
        color=_COLORS[3],
        edgecolor="white",
        linewidth=0.8,
        zorder=5,
        label=f"Selected: {selected_value:g}",
    )
    axis.axvline(selected_value, color=_COLORS[3], linestyle=":", alpha=0.65)
    if log_x:
        if np.any(frame[parameter_column].to_numpy() <= 0.0):
            raise ValueError("log_x=True requires positive regularization values.")
        axis.set_xscale("log")
    axis.set_xlabel(parameter_column.replace("_", " ").title())
    axis.set_ylabel("Macro-F1")
    axis.set_title(title)
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    _metric_ylim(axis, frame[[train_column, validation_column]].to_numpy().ravel())
    return _save_and_close(fig, output_path)


def plot_cold_start_comparison(
    results: pd.DataFrame,
    output_path: str | PathLike[str],
    *,
    group_column: str = "group",
    model_column: str = "model",
    metric_column: str = "macro_f1",
    sample_column: str = "n_samples",
    title: str = "Cold-start group performance",
) -> Path:
    """Compare models across cold-start groups and label each bar with ``n``."""

    frame = _tidy_frame(
        results,
        required=[group_column, model_column, metric_column, sample_column],
        numeric=[metric_column, sample_column],
        name="results",
    )
    if np.any(frame[sample_column].to_numpy() < 0.0):
        raise ValueError(f"{sample_column!r} must be non-negative.")
    if frame.duplicated([group_column, model_column]).any():
        raise ValueError("Cold-start rows must be unique by group and model.")

    groups = _ordered_values(frame[group_column])
    models = _ordered_values(frame[model_column])
    lookup = frame.set_index([group_column, model_column])
    positions = np.arange(len(groups), dtype=float)
    width = 0.8 / max(1, len(models))
    fig, axis = plt.subplots(figsize=(max(7.0, len(groups) * 1.5), 4.8))
    for model_index, model in enumerate(models):
        heights: list[float] = []
        samples: list[float] = []
        adequate_support: list[bool] = []
        for group in groups:
            key = (group, model)
            if key in lookup.index:
                row = lookup.loc[key]
                heights.append(float(row[metric_column]))
                samples.append(float(row[sample_column]))
                adequate_support.append(bool(row.get("adequate_support", True)))
            else:
                heights.append(float("nan"))
                samples.append(float("nan"))
                adequate_support.append(False)
        offsets = positions - 0.4 + width / 2.0 + model_index * width
        bars = axis.bar(
            offsets,
            heights,
            width,
            label=str(model),
            color=_COLORS[model_index % len(_COLORS)],
        )
        for bar, sample_count, is_adequate in zip(
            bars, samples, adequate_support, strict=True
        ):
            if not is_adequate:
                bar.set_hatch("///")
                bar.set_alpha(0.45)
            if np.isfinite(sample_count) and np.isfinite(bar.get_height()):
                axis.annotate(
                    f"n={int(sample_count):,}{'' if is_adequate else '*'}",
                    (bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )
    axis.set_xticks(positions, [str(group) for group in groups], rotation=25, ha="right")
    axis.set_ylabel(metric_column.replace("_", " ").title())
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(title="Model", frameon=False)
    if "adequate_support" in frame.columns and not bool(frame["adequate_support"].all()):
        axis.text(
            1.0,
            -0.28,
            "* hatched: insufficient support for inference",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=8,
        )
    _metric_ylim(axis, frame[metric_column].to_numpy())
    return _save_and_close(fig, output_path)


def plot_temporal_random_comparison(
    results: pd.DataFrame,
    output_path: str | PathLike[str],
    *,
    model_column: str = "model",
    protocol_column: str = "split",
    metric_columns: Sequence[str] = ("accuracy", "macro_f1"),
    title: str = "Temporal versus random evaluation",
) -> Path:
    """Compare evaluation protocols for each model across one or more metrics."""

    metrics = tuple(metric_columns)
    if not metrics:
        raise ValueError("metric_columns must contain at least one metric.")
    frame = _tidy_frame(
        results,
        required=[model_column, protocol_column, *metrics],
        numeric=list(metrics),
        name="results",
    )
    fig, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(max(6.5, 5.5 * len(metrics)), 4.7),
        squeeze=False,
    )
    for axis, metric in zip(axes.flat, metrics, strict=True):
        _grouped_metric_bars(
            axis,
            frame,
            category_column=model_column,
            series_column=protocol_column,
            value_column=metric,
            annotate=True,
        )
        axis.set_title(metric.replace("_", " ").title())
    fig.suptitle(title, fontsize=14)
    return _save_and_close(fig, output_path)


def plot_bootstrap_ci_comparison(
    intervals: pd.DataFrame,
    output_path: str | PathLike[str],
    *,
    model_column: str = "model",
    estimate_column: str = "macro_f1",
    lower_column: str = "macro_f1_ci_lower",
    upper_column: str = "macro_f1_ci_upper",
    title: str = "Bootstrap macro-F1 intervals",
) -> Path:
    """Plot point estimates with asymmetric percentile confidence intervals."""

    frame = _tidy_frame(
        intervals,
        required=[model_column, estimate_column, lower_column, upper_column],
        numeric=[estimate_column, lower_column, upper_column],
        name="intervals",
    )
    models = _ordered_values(frame[model_column])
    if len(models) != len(frame):
        raise ValueError(f"{model_column!r} must identify one interval per model.")
    estimate = frame[estimate_column].to_numpy()
    lower = frame[lower_column].to_numpy()
    upper = frame[upper_column].to_numpy()
    if np.any(lower > estimate) or np.any(estimate > upper):
        raise ValueError("Each confidence interval must contain its point estimate.")
    errors = np.vstack([estimate - lower, upper - estimate])
    positions = np.arange(len(frame), dtype=float)

    fig, axis = plt.subplots(figsize=(7.0, max(3.6, len(frame) * 0.65 + 1.8)))
    axis.errorbar(
        estimate,
        positions,
        xerr=errors,
        fmt="o",
        markersize=7,
        capsize=4,
        linewidth=2,
        color=_COLORS[0],
        ecolor=_COLORS[0],
    )
    axis.set_yticks(positions, [str(model) for model in models])
    axis.invert_yaxis()
    axis.set_xlabel(estimate_column.replace("_", " ").title())
    axis.set_title(title)
    axis.grid(axis="x", alpha=0.25)
    padding = max(0.02, float((upper.max() - lower.min()) * 0.12))
    axis.set_xlim(float(lower.min() - padding), float(upper.max() + padding))
    return _save_and_close(fig, output_path)


def plot_abstention_coverage_performance(
    curve: pd.DataFrame,
    output_path: str | PathLike[str],
    *,
    coverage_column: str = "coverage",
    accuracy_column: str = "accuracy",
    macro_f1_column: str = "macro_f1",
    minority_coverage_column: str = "minority_coverage",
    title: str = "Confidence abstention trade-off",
) -> Path:
    """Plot retained coverage against accuracy, macro-F1, and minority coverage."""

    required = [coverage_column, accuracy_column, macro_f1_column]
    optional_minority = minority_coverage_column in curve.columns
    if optional_minority:
        required.append(minority_coverage_column)
    frame = _tidy_frame(
        curve,
        required=required,
        numeric=required,
        name="curve",
    ).sort_values(coverage_column, kind="stable")

    fig, axis = plt.subplots(figsize=(7.2, 4.7))
    axis.plot(
        frame[coverage_column],
        frame[accuracy_column],
        marker="o",
        linewidth=2,
        color=_COLORS[0],
        label="Accuracy",
    )
    axis.plot(
        frame[coverage_column],
        frame[macro_f1_column],
        marker="o",
        linewidth=2,
        color=_COLORS[1],
        label="Macro-F1",
    )
    if optional_minority:
        axis.plot(
            frame[coverage_column],
            frame[minority_coverage_column],
            linestyle="--",
            linewidth=2,
            color=_COLORS[2],
            label="Minority coverage",
        )
    axis.set_xlabel("Overall coverage")
    axis.set_ylabel("Score / coverage")
    axis.set_xlim(0.0, 1.02)
    axis.set_ylim(0.0, 1.02)
    axis.set_title(title)
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    return _save_and_close(fig, output_path)


def plot_confidence_bin_accuracy(
    bins: pd.DataFrame,
    output_path: str | PathLike[str],
    *,
    bin_column: str = "confidence_bin",
    accuracy_column: str = "accuracy",
    sample_column: str = "n_samples",
    mean_confidence_column: str = "mean_confidence",
    title: str = "Accuracy by confidence bin",
) -> Path:
    """Plot binned accuracy, sample labels, and optional mean confidence."""

    required = [bin_column, accuracy_column, sample_column]
    numeric = [accuracy_column, sample_column]
    has_mean_confidence = mean_confidence_column in bins.columns
    if has_mean_confidence:
        required.append(mean_confidence_column)
        numeric.append(mean_confidence_column)
    frame = _tidy_frame(
        bins,
        required=required,
        numeric=numeric,
        name="bins",
    )
    labels = _ordered_values(frame[bin_column])
    if len(labels) != len(frame):
        raise ValueError(f"{bin_column!r} must identify one row per bin.")
    if np.any(frame[sample_column].to_numpy() < 0.0):
        raise ValueError(f"{sample_column!r} must be non-negative.")

    positions = np.arange(len(frame), dtype=float)
    fig, axis = plt.subplots(figsize=(max(7.0, len(frame) * 1.15), 4.7))
    bars = axis.bar(
        positions,
        frame[accuracy_column],
        width=0.68,
        color=_COLORS[0],
        label="Accuracy",
    )
    for bar, sample_count in zip(bars, frame[sample_column], strict=True):
        axis.annotate(
            f"n={int(sample_count):,}",
            (bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    if has_mean_confidence:
        axis.plot(
            positions,
            frame[mean_confidence_column],
            marker="D",
            linewidth=2,
            color=_COLORS[1],
            label="Mean confidence",
        )
    axis.set_xticks(positions, [str(label) for label in labels], rotation=25, ha="right")
    axis.set_xlabel("Confidence bin")
    axis.set_ylabel("Accuracy")
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    values = frame[accuracy_column].to_numpy()
    if has_mean_confidence:
        values = np.concatenate([values, frame[mean_confidence_column].to_numpy()])
    _metric_ylim(axis, values)
    return _save_and_close(fig, output_path)


# Discoverable aliases for common report terminology.
plot_confusion_matrices = plot_normalized_confusion_matrices
plot_precision_recall_curves = plot_small_large_precision_recall
plot_abstention_curve = plot_abstention_coverage_performance


__all__ = [
    "CLASS_NAMES",
    "LABELS",
    "plot_abstention_coverage_performance",
    "plot_abstention_curve",
    "plot_accuracy_macro_f1",
    "plot_bootstrap_ci_comparison",
    "plot_cold_start_comparison",
    "plot_confidence_bin_accuracy",
    "plot_confusion_matrices",
    "plot_feature_ablation",
    "plot_normalized_confusion_matrices",
    "plot_precision_recall_curves",
    "plot_regularization_curves",
    "plot_small_large_precision_recall",
    "plot_temporal_random_comparison",
]
