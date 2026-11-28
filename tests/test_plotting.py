"""Smoke tests for non-interactive experiment-report plots."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Matplotlib reads this during import; keep its cache inside writable temp space.
_MPL_CONFIG = tempfile.TemporaryDirectory(prefix="cse258-mpl-")
os.environ["MPLCONFIGDIR"] = _MPL_CONFIG.name

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.plotting import (
    plot_abstention_coverage_performance,
    plot_accuracy_macro_f1,
    plot_bootstrap_ci_comparison,
    plot_cold_start_comparison,
    plot_confidence_bin_accuracy,
    plot_feature_ablation,
    plot_normalized_confusion_matrices,
    plot_regularization_curves,
    plot_small_large_precision_recall,
    plot_temporal_random_comparison,
)


def _assert_png(result: Path, expected: Path) -> None:
    assert result == expected
    assert result.is_file()
    assert result.stat().st_size > 1_000
    assert result.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert plt.get_fignums() == []


def test_plot_normalized_confusion_matrices_saves_without_mutation(tmp_path: Path) -> None:
    matrices = {
        "majority": np.array([[8, 0, 0], [5, 0, 0], [3, 0, 0]]),
        "logistic": np.array([[6, 2, 0], [1, 3, 1], [0, 1, 2]]),
    }
    before = {name: matrix.copy() for name, matrix in matrices.items()}
    output = tmp_path / "confusion.png"

    result = plot_normalized_confusion_matrices(matrices, output)

    _assert_png(result, output)
    for name in matrices:
        np.testing.assert_array_equal(matrices[name], before[name])


def test_plot_accuracy_macro_f1_saves_without_mutation(tmp_path: Path) -> None:
    metrics = pd.DataFrame(
        {
            "model": ["majority", "logistic", "history"],
            "accuracy": [0.71, 0.73, 0.75],
            "macro_f1": [0.28, 0.51, 0.56],
        }
    )
    before = metrics.copy(deep=True)
    output = tmp_path / "accuracy_f1.png"

    result = plot_accuracy_macro_f1(metrics, output)

    _assert_png(result, output)
    pd.testing.assert_frame_equal(metrics, before)


def test_plot_small_large_pr_curves_saves_without_mutation(tmp_path: Path) -> None:
    y_true = np.array([0, 1, 2, 0, 1, 2, 1, 0])
    scores = {
        "linear": np.array(
            [
                [0.8, 0.1, 0.1],
                [0.2, 0.7, 0.1],
                [0.1, 0.2, 0.7],
                [0.6, 0.3, 0.1],
                [0.2, 0.6, 0.2],
                [0.1, 0.3, 0.6],
                [0.3, 0.5, 0.2],
                [0.7, 0.2, 0.1],
            ]
        ),
        "tree": np.array(
            [
                [0.6, 0.3, 0.1],
                [0.3, 0.5, 0.2],
                [0.2, 0.2, 0.6],
                [0.5, 0.4, 0.1],
                [0.3, 0.5, 0.2],
                [0.2, 0.3, 0.5],
                [0.2, 0.6, 0.2],
                [0.5, 0.3, 0.2],
            ]
        ),
    }
    y_before = y_true.copy()
    scores_before = {name: value.copy() for name, value in scores.items()}
    output = tmp_path / "precision_recall.png"

    result = plot_small_large_precision_recall(y_true, scores, output)

    _assert_png(result, output)
    np.testing.assert_array_equal(y_true, y_before)
    for name in scores:
        np.testing.assert_array_equal(scores[name], scores_before[name])


def test_plot_feature_ablation_saves_without_mutation(tmp_path: Path) -> None:
    ablations = pd.DataFrame(
        {
            "feature_set": ["bias", "+ item", "+ user", "+ history"],
            "macro_f1": [0.30, 0.43, 0.48, 0.56],
            "macro_recall": [0.33, 0.45, 0.50, 0.58],
        }
    )
    before = ablations.copy(deep=True)
    output = tmp_path / "ablation.png"

    result = plot_feature_ablation(ablations, output)

    _assert_png(result, output)
    pd.testing.assert_frame_equal(ablations, before)


def test_plot_regularization_curves_saves_without_mutation(tmp_path: Path) -> None:
    results = pd.DataFrame(
        {
            "regularization": [10.0, 0.1, 1.0],
            "train_macro_f1": [0.61, 0.52, 0.58],
            "validation_macro_f1": [0.54, 0.50, 0.57],
            "selected": [False, False, True],
        }
    )
    before = results.copy(deep=True)
    output = tmp_path / "regularization.png"

    result = plot_regularization_curves(results, output)

    _assert_png(result, output)
    pd.testing.assert_frame_equal(results, before)


def test_plot_cold_start_comparison_saves_without_mutation(tmp_path: Path) -> None:
    results = pd.DataFrame(
        {
            "group": ["seen", "seen", "new user", "new user", "new item", "new item"],
            "model": ["basic", "history", "basic", "history", "basic", "history"],
            "macro_f1": [0.55, 0.61, 0.43, 0.46, 0.39, 0.42],
            "n_samples": [850, 850, 120, 120, 90, 90],
        }
    )
    before = results.copy(deep=True)
    output = tmp_path / "cold_start.png"

    result = plot_cold_start_comparison(results, output)

    _assert_png(result, output)
    pd.testing.assert_frame_equal(results, before)


def test_plot_temporal_random_comparison_saves_without_mutation(tmp_path: Path) -> None:
    results = pd.DataFrame(
        {
            "model": ["basic", "basic", "history", "history"],
            "split": ["random", "temporal", "random", "temporal"],
            "accuracy": [0.72, 0.69, 0.75, 0.71],
            "macro_f1": [0.50, 0.46, 0.57, 0.51],
        }
    )
    before = results.copy(deep=True)
    output = tmp_path / "split_comparison.png"

    result = plot_temporal_random_comparison(results, output)

    _assert_png(result, output)
    pd.testing.assert_frame_equal(results, before)


def test_plot_bootstrap_ci_comparison_saves_without_mutation(tmp_path: Path) -> None:
    intervals = pd.DataFrame(
        {
            "model": ["basic", "history", "weighted"],
            "macro_f1": [0.48, 0.56, 0.59],
            "macro_f1_ci_lower": [0.45, 0.53, 0.56],
            "macro_f1_ci_upper": [0.51, 0.59, 0.62],
        }
    )
    before = intervals.copy(deep=True)
    output = tmp_path / "bootstrap_ci.png"

    result = plot_bootstrap_ci_comparison(intervals, output)

    _assert_png(result, output)
    pd.testing.assert_frame_equal(intervals, before)


def test_plot_abstention_coverage_performance_saves_without_mutation(
    tmp_path: Path,
) -> None:
    curve = pd.DataFrame(
        {
            "threshold": [0.0, 0.5, 0.7, 0.9],
            "coverage": [1.0, 0.82, 0.55, 0.18],
            "accuracy": [0.72, 0.77, 0.83, 0.91],
            "macro_f1": [0.56, 0.59, 0.62, 0.58],
            "minority_coverage": [1.0, 0.75, 0.43, 0.10],
        }
    )
    before = curve.copy(deep=True)
    output = tmp_path / "abstention.png"

    result = plot_abstention_coverage_performance(curve, output)

    _assert_png(result, output)
    pd.testing.assert_frame_equal(curve, before)


def test_plot_confidence_bin_accuracy_saves_without_mutation(tmp_path: Path) -> None:
    bins = pd.DataFrame(
        {
            "confidence_bin": ["0.4-0.5", "0.5-0.6", "0.6-0.7", "0.7-0.8", "0.8-1.0"],
            "accuracy": [0.48, 0.57, 0.68, 0.79, 0.91],
            "mean_confidence": [0.45, 0.55, 0.65, 0.75, 0.88],
            "n_samples": [75, 130, 210, 180, 95],
        }
    )
    before = bins.copy(deep=True)
    output = tmp_path / "confidence_bins.png"

    result = plot_confidence_bin_accuracy(bins, output)

    _assert_png(result, output)
    pd.testing.assert_frame_equal(bins, before)

