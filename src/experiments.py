"""End-to-end experiment orchestration on the real Rent the Runway data.

This module intentionally keeps the validation lock explicit: every model
family is selected on validation macro-F1, and only the selected fitted object
is evaluated on the held-out test partition.  Test results never flow back
into hyperparameters or thresholds.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
import re
import subprocess
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline

from .config import (
    ARTIFACT_DIR,
    CATEGORICAL_BASE_FEATURES,
    CLASS_LABELS,
    CUSTOMER_CATEGORICAL_FEATURES,
    CUSTOMER_NUMERIC_FEATURES,
    DATA_PATH,
    EXPECTED_DATA_SHA256,
    FIGURES_DIR,
    HISTORY_FEATURES,
    LABEL_NAMES,
    METRICS_DIR,
    NUMERIC_BASE_FEATURES,
    PROJECT_ROOT,
    RANDOM_SEED,
    RunConfig,
)
from .data import file_sha256, load_jsonl_gzip, remove_exact_duplicates, validate_gzip
from .eda import generate_eda_artifacts, summarize_dataset
from .evaluation import (
    confidence_abstention_curve,
    confusion_matrix_frame,
    evaluate_predictions,
    paired_user_cluster_bootstrap_macro_f1,
    user_cluster_bootstrap_macro_f1,
)
from .historical_features import HistoricalFeatureTransformer
from .modeling import (
    CategoryPriorClassifier,
    FeatureSet,
    HistoricalPriorClassifier,
    MajorityClassifier,
    StratifiedRandomClassifier,
    count_logistic_pipeline,
    count_nb_pipeline,
    hgb_pipeline,
    hybrid_logistic_pipeline,
    logistic_pipeline,
    ordinal_predictions,
    ridge_pipeline,
    sparse_structured_preprocessor,
    svm_pipeline,
    tfidf_logistic_pipeline,
)
from .preprocessing import clean_dataframe, eligible_modeling_rows
from .plotting import (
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
from .splitting import SplitResult, chronological_split, stratified_random_split


@dataclass
class FittedOutcome:
    """A fitted estimator plus validation outputs used after model selection."""

    estimator: BaseEstimator
    predictions: np.ndarray
    probabilities: np.ndarray | None
    scores: np.ndarray | None
    metrics: dict[str, Any]
    parameters: dict[str, Any]
    fit_time: float


@dataclass
class LockedModel:
    """Validation-selected model and its held-out outputs."""

    model_id: str
    model_name: str
    outcome: FittedOutcome
    validation_record: dict[str, Any]
    test_predictions: np.ndarray | None = None
    test_probabilities: np.ndarray | None = None
    test_scores: np.ndarray | None = None
    test_record: dict[str, Any] | None = None


ALL_STRUCTURED = FeatureSet(
    "all_structured",
    numeric=tuple(NUMERIC_BASE_FEATURES),
    categorical=tuple(CATEGORICAL_BASE_FEATURES),
)
CLOTHING_ONLY = FeatureSet(
    "clothing_size_category",
    numeric=("size_num",),
    categorical=("category",),
)
MEASUREMENTS_ONLY = FeatureSet(
    "customer_measurements",
    numeric=(
        "age_num",
        "height_inches",
        "weight_lbs",
        "bust_band",
        "bust_cup_index",
        "bmi",
    ),
    categorical=(),
)
MEASUREMENTS_CLOTHING = FeatureSet(
    "measurements_plus_clothing",
    numeric=MEASUREMENTS_ONLY.numeric + ("size_num",),
    categorical=("category",),
)

USER_HISTORY_FEATURES = tuple(
    name
    for name in HISTORY_FEATURES
    if name.startswith("hist_user_")
    or name.startswith("size_minus_user")
    or name in {"user_history_missing", "user_category_history_missing"}
)
ITEM_HISTORY_FEATURES = tuple(
    name
    for name in HISTORY_FEATURES
    if name.startswith("hist_item_")
    or name == "size_minus_item_mean"
    or name == "item_history_missing"
)
USER_HISTORY_SET = FeatureSet(
    "structured_plus_user_history",
    numeric=tuple(NUMERIC_BASE_FEATURES) + USER_HISTORY_FEATURES,
    categorical=tuple(CATEGORICAL_BASE_FEATURES),
)
ITEM_HISTORY_SET = FeatureSet(
    "structured_plus_item_history",
    numeric=tuple(NUMERIC_BASE_FEATURES) + ITEM_HISTORY_FEATURES,
    categorical=tuple(CATEGORICAL_BASE_FEATURES),
)
FULL_HISTORY_SET = FeatureSet(
    "full_structured_history",
    numeric=tuple(NUMERIC_BASE_FEATURES) + tuple(HISTORY_FEATURES),
    categorical=tuple(CATEGORICAL_BASE_FEATURES),
)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default),
        encoding="utf-8",
    )


def _parameter_text(parameters: dict[str, Any]) -> str:
    return json.dumps(parameters, sort_keys=True, default=_json_default)


def _continuous_output(
    estimator: BaseEstimator, X: Any
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return fixed-order probabilities or decision scores, never fabricated."""

    classes = np.asarray(getattr(estimator, "classes_", CLASS_LABELS), dtype=int)
    if hasattr(estimator, "predict_proba"):
        raw = np.asarray(estimator.predict_proba(X), dtype=float)
        if raw.ndim != 2:
            raise ValueError("predict_proba must return a matrix")
        order = [int(np.flatnonzero(classes == label)[0]) for label in CLASS_LABELS]
        return raw[:, order], None
    if hasattr(estimator, "decision_function"):
        raw = np.asarray(estimator.decision_function(X), dtype=float)
        if raw.ndim == 2:
            order = [int(np.flatnonzero(classes == label)[0]) for label in CLASS_LABELS]
            return None, raw[:, order]
    return None, None


def _fit_and_validate(
    estimator: BaseEstimator,
    X_train: Any,
    y_train: Sequence[int],
    X_validation: Any,
    y_validation: Sequence[int],
    parameters: dict[str, Any],
) -> FittedOutcome:
    fit_start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(X_train, y_train)
    convergence_messages = [
        str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)
    ]
    if convergence_messages:
        raise RuntimeError(
            f"{type(estimator).__name__} did not converge for {parameters}: "
            f"{convergence_messages[0].splitlines()[0]}"
        )
    fit_time = time.perf_counter() - fit_start
    inference_start = time.perf_counter()
    predictions = np.asarray(estimator.predict(X_validation), dtype=int)
    probabilities, scores = _continuous_output(estimator, X_validation)
    inference_time = time.perf_counter() - inference_start
    metrics = evaluate_predictions(
        y_validation,
        predictions,
        probabilities=probabilities,
        scores=scores,
        fit_time_seconds=fit_time,
        inference_time_seconds=inference_time,
    )
    return FittedOutcome(
        estimator=estimator,
        predictions=predictions,
        probabilities=probabilities,
        scores=scores,
        metrics=metrics,
        parameters=parameters,
        fit_time=fit_time,
    )


def _record(
    model_id: str,
    model_name: str,
    split_protocol: str,
    stage: str,
    feature_set: str,
    outcome: FittedOutcome,
    run_id: str,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "model_id": model_id,
        "model_name": model_name,
        "split_protocol": split_protocol,
        "stage": stage,
        "feature_set": feature_set,
        "parameters": _parameter_text(outcome.parameters),
        **outcome.metrics,
    }


def _select_best(
    model_id: str,
    model_name: str,
    candidates: list[tuple[dict[str, Any], FittedOutcome]],
) -> LockedModel:
    if not candidates:
        raise ValueError(f"No validation candidates for {model_id}")
    validation_record, outcome = max(
        candidates,
        key=lambda pair: (
            pair[0]["macro_f1"],
            pair[0]["balanced_accuracy"],
            -pair[0]["total_time_seconds"],
        ),
    )
    return LockedModel(model_id, model_name, outcome, validation_record)


def _evaluate_locked(
    locked: LockedModel,
    X_test: Any,
    y_test: Sequence[int],
    *,
    protocol: str,
    feature_set: str,
    run_id: str,
) -> dict[str, Any]:
    start = time.perf_counter()
    predictions = np.asarray(locked.outcome.estimator.predict(X_test), dtype=int)
    probabilities, scores = _continuous_output(locked.outcome.estimator, X_test)
    inference_time = time.perf_counter() - start
    metrics = evaluate_predictions(
        y_test,
        predictions,
        probabilities=probabilities,
        scores=scores,
        fit_time_seconds=locked.outcome.fit_time,
        inference_time_seconds=inference_time,
    )
    test_record = {
        "run_id": run_id,
        "model_id": locked.model_id,
        "model_name": locked.model_name,
        "split_protocol": protocol,
        "stage": "test",
        "feature_set": feature_set,
        "parameters": _parameter_text(locked.outcome.parameters),
        **metrics,
    }
    locked.test_predictions = predictions
    locked.test_probabilities = probabilities
    locked.test_scores = scores
    locked.test_record = test_record
    return test_record


def _history_frames(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    *,
    alpha: float,
    protocol: str,
    seed: int,
    oof_folds: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, HistoricalFeatureTransformer]:
    transformer = HistoricalFeatureTransformer(alpha=alpha)
    if protocol == "chronological":
        train_history = transformer.fit_transform_chronological(train)
    elif protocol == "stratified_random":
        train_history = transformer.fit_transform_random_oof(
            train, n_splits=oof_folds, seed=seed
        )
    else:
        raise ValueError(f"Unsupported history protocol {protocol}")
    validation_history = transformer.transform(validation)
    test_history = transformer.transform(test)

    def attach(frame: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
        overlap = set(frame.columns) & set(history.columns)
        if overlap:
            frame = frame.drop(columns=sorted(overlap))
        return frame.join(history)

    return (
        attach(train, train_history),
        attach(validation, validation_history),
        attach(test, test_history),
        transformer,
    )


def _smoke_population(frame: pd.DataFrame, n_rows: int, seed: int) -> pd.DataFrame:
    """Deterministically sample labels across the full date range for debugging."""

    if len(frame) <= n_rows:
        return frame.copy()
    # Stratify by target and calendar-year so a smoke split still exercises
    # temporal boundaries and each class throughout the period.
    groups = frame["target"].astype(str) + "_" + frame["review_datetime"].dt.year.astype(str)
    rng = np.random.default_rng(seed)
    selected: list[Any] = []
    for _, index in frame.groupby(groups, sort=True).groups.items():
        group_index = np.asarray(list(index))
        take = max(1, int(round(n_rows * len(group_index) / len(frame))))
        take = min(take, len(group_index))
        selected.extend(rng.choice(group_index, size=take, replace=False).tolist())
    if len(selected) > n_rows:
        selected = rng.choice(np.asarray(selected), size=n_rows, replace=False).tolist()
    elif len(selected) < n_rows:
        remaining = frame.index.difference(pd.Index(selected)).to_numpy()
        selected.extend(
            rng.choice(remaining, size=n_rows - len(selected), replace=False).tolist()
        )
    return frame.loc[sorted(selected)].copy()


def _grid(config: RunConfig, values: Sequence[Any]) -> Sequence[Any]:
    return values[:1] if config.is_smoke else values


class _FittedOrdinalPredictor(BaseEstimator):
    """Expose a fitted ridge regressor as a hard ordinal classifier."""

    def __init__(self, regressor: Pipeline, cutoffs: tuple[float, float]):
        self.regressor = regressor
        self.cutoffs = cutoffs
        self.classes_ = np.asarray(CLASS_LABELS)

    def predict(self, X: Any) -> np.ndarray:
        return ordinal_predictions(self.regressor.predict(X), self.cutoffs)


def _training_metrics(
    estimator: BaseEstimator,
    X_train: Any,
    y_train: Sequence[int],
) -> dict[str, Any]:
    start = time.perf_counter()
    predictions = np.asarray(estimator.predict(X_train), dtype=int)
    probabilities, scores = _continuous_output(estimator, X_train)
    inference = time.perf_counter() - start
    return evaluate_predictions(
        y_train,
        predictions,
        probabilities=probabilities,
        scores=scores,
        inference_time_seconds=inference,
    )


def _run_primary_models(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    *,
    config: RunConfig,
    run_id: str,
) -> tuple[
    dict[str, LockedModel],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    float,
]:
    """Run Models 0-9 with validation-only family/hyperparameter selection."""

    y_train = train["target"].to_numpy(dtype=int)
    y_validation = validation["target"].to_numpy(dtype=int)
    y_test = test["target"].to_numpy(dtype=int)
    protocol = "chronological"
    validation_records: list[dict[str, Any]] = []
    test_records: list[dict[str, Any]] = []
    sensitivity_records: list[dict[str, Any]] = []
    locked_models: dict[str, LockedModel] = {}

    def single_candidate(
        model_id: str,
        model_name: str,
        estimator: BaseEstimator,
        X_train: Any,
        X_validation: Any,
        parameters: dict[str, Any],
        feature_set: str,
    ) -> LockedModel:
        outcome = _fit_and_validate(
            estimator, X_train, y_train, X_validation, y_validation, parameters
        )
        record = _record(
            model_id, model_name, protocol, "validation", feature_set, outcome, run_id
        )
        validation_records.append(record)
        return LockedModel(model_id, model_name, outcome, record)

    # M0/M1: reference baselines.
    locked_models["M0"] = single_candidate(
        "M0",
        "Majority class",
        MajorityClassifier(),
        train,
        validation,
        {},
        "training_class_prior",
    )
    locked_models["M1"] = single_candidate(
        "M1",
        "Stratified random",
        StratifiedRandomClassifier(config.seed),
        train,
        validation,
        {"seed": config.seed},
        "training_class_prior",
    )

    # M2: category prior smoothing selected on validation.
    candidates: list[tuple[dict[str, Any], FittedOutcome]] = []
    for alpha in _grid(config, config.history_alpha_grid):
        outcome = _fit_and_validate(
            CategoryPriorClassifier(alpha=float(alpha)),
            train,
            y_train,
            validation,
            y_validation,
            {"alpha": float(alpha)},
        )
        record = _record(
            "M2", "Smoothed category prior", protocol, "validation", "category", outcome, run_id
        )
        validation_records.append(record)
        candidates.append((record, outcome))
    locked_models["M2"] = _select_best("M2", "Smoothed category prior", candidates)

    # Build leakage-safe history for each smoothing candidate and select M3.
    history_cache: dict[float, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
    history_candidates: list[tuple[dict[str, Any], FittedOutcome]] = []
    oof_folds = 3 if config.is_smoke else 5
    for alpha in _grid(config, config.history_alpha_grid):
        alpha = float(alpha)
        train_h, validation_h, test_h, _ = _history_frames(
            train,
            validation,
            test,
            alpha=alpha,
            protocol="chronological",
            seed=config.seed,
            oof_folds=oof_folds,
        )
        history_cache[alpha] = (train_h, validation_h, test_h)
        outcome = _fit_and_validate(
            HistoricalPriorClassifier(support_scale=alpha),
            train_h,
            y_train,
            validation_h,
            y_validation,
            {"history_alpha": alpha, "support_scale": alpha},
        )
        record = _record(
            "M3",
            "Historical user/item prior",
            protocol,
            "validation",
            "historical_priors",
            outcome,
            run_id,
        )
        validation_records.append(record)
        history_candidates.append((record, outcome))
    locked_models["M3"] = _select_best(
        "M3", "Historical user/item prior", history_candidates
    )
    selected_history_alpha = float(locked_models["M3"].outcome.parameters["history_alpha"])
    train_history, validation_history, test_history = history_cache[selected_history_alpha]

    # M4: ordinal ridge. Each alpha is fit once; cutoffs are validation-only.
    ridge_candidates: list[tuple[dict[str, Any], FittedOutcome]] = []
    cutoff_grid = [(0.5, 1.5)] if config.is_smoke else [(0.4, 1.6), (0.5, 1.5), (0.6, 1.4)]
    for alpha in _grid(config, config.ridge_alpha_grid):
        regressor = ridge_pipeline(ALL_STRUCTURED, alpha=float(alpha))
        fit_start = time.perf_counter()
        regressor.fit(train, y_train)
        fit_time = time.perf_counter() - fit_start
        validation_values = np.asarray(regressor.predict(validation), dtype=float)
        train_values = np.asarray(regressor.predict(train), dtype=float)
        for cutoffs in cutoff_grid:
            adapter = _FittedOrdinalPredictor(regressor, cutoffs)
            validation_predictions = ordinal_predictions(validation_values, cutoffs)
            metrics = evaluate_predictions(
                y_validation,
                validation_predictions,
                fit_time_seconds=fit_time,
                inference_time_seconds=0.0,
            )
            parameters = {"alpha": float(alpha), "cutoffs": list(cutoffs)}
            outcome = FittedOutcome(
                adapter,
                validation_predictions,
                None,
                None,
                metrics,
                parameters,
                fit_time,
            )
            record = _record(
                "M4",
                "Ordinal ridge regression",
                protocol,
                "validation",
                ALL_STRUCTURED.name,
                outcome,
                run_id,
            )
            validation_records.append(record)
            ridge_candidates.append((record, outcome))
            train_metrics = evaluate_predictions(
                y_train, ordinal_predictions(train_values, cutoffs)
            )
            sensitivity_records.append(
                {
                    "model_id": "M4",
                    "parameter_name": "alpha",
                    "parameter_value": float(alpha),
                    "cutoffs": str(cutoffs),
                    "stage": "train",
                    **train_metrics,
                }
            )
            sensitivity_records.append(
                {
                    "model_id": "M4",
                    "parameter_name": "alpha",
                    "parameter_value": float(alpha),
                    "cutoffs": str(cutoffs),
                    "stage": "validation",
                    **metrics,
                }
            )
    locked_models["M4"] = _select_best("M4", "Ordinal ridge regression", ridge_candidates)

    def tune_pipeline_family(
        model_id: str,
        model_name: str,
        estimator_factory: Callable[[float], BaseEstimator],
        parameter_values: Sequence[float],
        X_train: pd.DataFrame,
        X_validation: pd.DataFrame,
        feature_set: str,
        parameter_name: str = "C",
    ) -> LockedModel:
        family_candidates: list[tuple[dict[str, Any], FittedOutcome]] = []
        for value in _grid(config, parameter_values):
            parameters = {parameter_name: float(value)}
            if model_id in {"M8", "M9"}:
                parameters["history_alpha"] = selected_history_alpha
            outcome = _fit_and_validate(
                estimator_factory(float(value)),
                X_train,
                y_train,
                X_validation,
                y_validation,
                parameters,
            )
            record = _record(
                model_id,
                model_name,
                protocol,
                "validation",
                feature_set,
                outcome,
                run_id,
            )
            validation_records.append(record)
            family_candidates.append((record, outcome))
            if model_id in {"M5", "M6"}:
                train_metrics = _training_metrics(outcome.estimator, X_train, y_train)
                for stage, stage_metrics in (("train", train_metrics), ("validation", outcome.metrics)):
                    sensitivity_records.append(
                        {
                            "model_id": model_id,
                            "parameter_name": parameter_name,
                            "parameter_value": float(value),
                            "cutoffs": None,
                            "stage": stage,
                            **stage_metrics,
                        }
                    )
        return _select_best(model_id, model_name, family_candidates)

    locked_models["M5"] = tune_pipeline_family(
        "M5",
        "Multiclass logistic regression",
        lambda c: logistic_pipeline(ALL_STRUCTURED, c=c),
        config.logistic_c_grid,
        train,
        validation,
        ALL_STRUCTURED.name,
    )
    locked_models["M6"] = tune_pipeline_family(
        "M6",
        "Class-weighted logistic regression",
        lambda c: logistic_pipeline(ALL_STRUCTURED, c=c, class_weight="balanced"),
        config.logistic_c_grid,
        train,
        validation,
        ALL_STRUCTURED.name,
    )
    locked_models["M7"] = tune_pipeline_family(
        "M7",
        "Linear support vector machine",
        lambda c: svm_pipeline(ALL_STRUCTURED, c=c, class_weight="balanced"),
        config.svm_c_grid,
        train,
        validation,
        ALL_STRUCTURED.name,
    )
    locked_models["M8"] = tune_pipeline_family(
        "M8",
        "Enhanced personalized logistic regression",
        lambda c: logistic_pipeline(FULL_HISTORY_SET, c=c, class_weight="balanced"),
        config.logistic_c_grid,
        train_history,
        validation_history,
        FULL_HISTORY_SET.name,
    )

    # M9 two-dimensional bounded validation grid.
    hgb_candidates: list[tuple[dict[str, Any], FittedOutcome]] = []
    learning_rates = _grid(config, config.hgb_learning_rate_grid)
    leaves_grid = _grid(config, config.hgb_max_leaf_nodes_grid)
    for learning_rate in learning_rates:
        for max_leaf_nodes in leaves_grid:
            parameters = {
                "learning_rate": float(learning_rate),
                "max_leaf_nodes": int(max_leaf_nodes),
                "max_iter": int(40 if config.is_smoke else config.hgb_max_iter),
                "history_alpha": selected_history_alpha,
                "class_weight": "balanced",
            }
            outcome = _fit_and_validate(
                hgb_pipeline(
                    FULL_HISTORY_SET,
                    learning_rate=float(learning_rate),
                    max_leaf_nodes=int(max_leaf_nodes),
                    max_iter=parameters["max_iter"],
                    class_weight="balanced",
                ),
                train_history,
                y_train,
                validation_history,
                y_validation,
                parameters,
            )
            record = _record(
                "M9",
                "Histogram gradient boosting",
                protocol,
                "validation",
                FULL_HISTORY_SET.name,
                outcome,
                run_id,
            )
            validation_records.append(record)
            hgb_candidates.append((record, outcome))
    locked_models["M9"] = _select_best(
        "M9", "Histogram gradient boosting", hgb_candidates
    )

    test_inputs: dict[str, pd.DataFrame] = {
        "M0": test,
        "M1": test,
        "M2": test,
        "M3": test_history,
        "M4": test,
        "M5": test,
        "M6": test,
        "M7": test,
        "M8": test_history,
        "M9": test_history,
    }
    feature_names = {
        "M0": "training_class_prior",
        "M1": "training_class_prior",
        "M2": "category",
        "M3": "historical_priors",
        "M4": ALL_STRUCTURED.name,
        "M5": ALL_STRUCTURED.name,
        "M6": ALL_STRUCTURED.name,
        "M7": ALL_STRUCTURED.name,
        "M8": FULL_HISTORY_SET.name,
        "M9": FULL_HISTORY_SET.name,
    }
    for model_id, locked in locked_models.items():
        test_records.append(
            _evaluate_locked(
                locked,
                test_inputs[model_id],
                y_test,
                protocol=protocol,
                feature_set=feature_names[model_id],
                run_id=run_id,
            )
        )

    return (
        locked_models,
        pd.DataFrame(validation_records),
        pd.DataFrame(test_records),
        pd.DataFrame(sensitivity_records),
        (train_history, validation_history, test_history),
        selected_history_alpha,
    )


def _run_feature_ablation(
    train_history: pd.DataFrame,
    validation_history: pd.DataFrame,
    test_history: pd.DataFrame,
    *,
    primary_models: dict[str, LockedModel],
    config: RunConfig,
    run_id: str,
) -> pd.DataFrame:
    """Experiment C: controlled weighted-logistic feature availability."""

    y_train = train_history["target"].to_numpy(dtype=int)
    y_validation = validation_history["target"].to_numpy(dtype=int)
    y_test = test_history["target"].to_numpy(dtype=int)
    groups = [
        CLOTHING_ONLY,
        MEASUREMENTS_ONLY,
        MEASUREMENTS_CLOTHING,
        ALL_STRUCTURED,
        USER_HISTORY_SET,
        ITEM_HISTORY_SET,
        FULL_HISTORY_SET,
    ]
    rows: list[dict[str, Any]] = []

    for feature_set in groups:
        # These are exactly the same controlled family/configuration already
        # selected in Experiment A, so reuse avoids redundant full-data fits.
        if feature_set.name == ALL_STRUCTURED.name:
            locked = primary_models["M6"]
        elif feature_set.name == FULL_HISTORY_SET.name:
            locked = primary_models["M8"]
        else:
            candidates: list[tuple[dict[str, Any], FittedOutcome]] = []
            for c in _grid(config, config.logistic_c_grid):
                outcome = _fit_and_validate(
                    logistic_pipeline(feature_set, c=float(c), class_weight="balanced"),
                    train_history,
                    y_train,
                    validation_history,
                    y_validation,
                    {"C": float(c), "class_weight": "balanced"},
                )
                record = {
                    "feature_group": feature_set.name,
                    "stage": "validation",
                    "parameters": _parameter_text(outcome.parameters),
                    **outcome.metrics,
                }
                candidates.append((record, outcome))
            validation_record, outcome = max(
                candidates,
                key=lambda pair: (
                    pair[0]["macro_f1"],
                    pair[0]["balanced_accuracy"],
                    -pair[0]["total_time_seconds"],
                ),
            )
            locked = LockedModel(
                f"C_{feature_set.name}", feature_set.name, outcome, validation_record
            )

        validation_metrics = locked.outcome.metrics
        rows.append(
            {
                "run_id": run_id,
                "feature_group": feature_set.name,
                "stage": "validation",
                "parameters": _parameter_text(locked.outcome.parameters),
                **validation_metrics,
            }
        )
        start = time.perf_counter()
        predictions = np.asarray(locked.outcome.estimator.predict(test_history), dtype=int)
        probabilities, scores = _continuous_output(locked.outcome.estimator, test_history)
        inference = time.perf_counter() - start
        metrics = evaluate_predictions(
            y_test,
            predictions,
            probabilities=probabilities,
            scores=scores,
            fit_time_seconds=locked.outcome.fit_time,
            inference_time_seconds=inference,
        )
        rows.append(
            {
                "run_id": run_id,
                "feature_group": feature_set.name,
                "stage": "test",
                "parameters": _parameter_text(locked.outcome.parameters),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def _run_random_diagnostic(
    frame: pd.DataFrame,
    split: SplitResult,
    *,
    config: RunConfig,
    run_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, LockedModel], float]:
    """Experiment E secondary random protocol with comparable tuning budgets."""

    train = split.subset(frame, "train")
    validation = split.subset(frame, "validation")
    test = split.subset(frame, "test")
    y_train = train["target"].to_numpy(dtype=int)
    y_validation = validation["target"].to_numpy(dtype=int)
    y_test = test["target"].to_numpy(dtype=int)
    validation_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    locked: dict[str, LockedModel] = {}

    def tune(
        model_id: str,
        model_name: str,
        factory: Callable[[float], BaseEstimator],
        values: Sequence[float],
        X_train: pd.DataFrame,
        X_validation: pd.DataFrame,
        feature_name: str,
        extra: dict[str, Any] | None = None,
    ) -> LockedModel:
        candidates: list[tuple[dict[str, Any], FittedOutcome]] = []
        for c in _grid(config, values):
            parameters = {"C": float(c), **(extra or {})}
            outcome = _fit_and_validate(
                factory(float(c)), X_train, y_train, X_validation, y_validation, parameters
            )
            record = _record(
                model_id,
                model_name,
                "stratified_random",
                "validation",
                feature_name,
                outcome,
                run_id,
            )
            validation_rows.append(record)
            candidates.append((record, outcome))
        return _select_best(model_id, model_name, candidates)

    majority_outcome = _fit_and_validate(
        MajorityClassifier(), train, y_train, validation, y_validation, {}
    )
    majority_record = _record(
        "M0",
        "Majority class",
        "stratified_random",
        "validation",
        "training_class_prior",
        majority_outcome,
        run_id,
    )
    validation_rows.append(majority_record)
    locked["M0"] = LockedModel("M0", "Majority class", majority_outcome, majority_record)

    locked["M5"] = tune(
        "M5",
        "Multiclass logistic regression",
        lambda c: logistic_pipeline(ALL_STRUCTURED, c=c),
        config.logistic_c_grid,
        train,
        validation,
        ALL_STRUCTURED.name,
    )
    locked["M6"] = tune(
        "M6",
        "Class-weighted logistic regression",
        lambda c: logistic_pipeline(ALL_STRUCTURED, c=c, class_weight="balanced"),
        config.logistic_c_grid,
        train,
        validation,
        ALL_STRUCTURED.name,
    )

    history_cache: dict[float, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
    history_candidates: list[tuple[dict[str, Any], FittedOutcome]] = []
    for alpha in _grid(config, config.history_alpha_grid):
        alpha = float(alpha)
        train_h, validation_h, test_h, _ = _history_frames(
            train,
            validation,
            test,
            alpha=alpha,
            protocol="stratified_random",
            seed=config.seed,
            oof_folds=3 if config.is_smoke else 5,
        )
        history_cache[alpha] = (train_h, validation_h, test_h)
        outcome = _fit_and_validate(
            HistoricalPriorClassifier(support_scale=alpha),
            train_h,
            y_train,
            validation_h,
            y_validation,
            {"history_alpha": alpha},
        )
        record = _record(
            "M3",
            "Historical user/item prior",
            "stratified_random",
            "validation",
            "historical_priors",
            outcome,
            run_id,
        )
        validation_rows.append(record)
        history_candidates.append((record, outcome))
    locked["M3"] = _select_best(
        "M3", "Historical user/item prior", history_candidates
    )
    selected_alpha = float(locked["M3"].outcome.parameters["history_alpha"])
    train_h, validation_h, test_h = history_cache[selected_alpha]
    locked["M8"] = tune(
        "M8",
        "Enhanced personalized logistic regression",
        lambda c: logistic_pipeline(FULL_HISTORY_SET, c=c, class_weight="balanced"),
        config.logistic_c_grid,
        train_h,
        validation_h,
        FULL_HISTORY_SET.name,
        {"history_alpha": selected_alpha},
    )

    test_inputs = {"M0": test, "M5": test, "M6": test, "M3": test_h, "M8": test_h}
    feature_names = {
        "M0": "training_class_prior",
        "M5": ALL_STRUCTURED.name,
        "M6": ALL_STRUCTURED.name,
        "M3": "historical_priors",
        "M8": FULL_HISTORY_SET.name,
    }
    for model_id, model in locked.items():
        test_rows.append(
            _evaluate_locked(
                model,
                test_inputs[model_id],
                y_test,
                protocol="stratified_random",
                feature_set=feature_names[model_id],
                run_id=run_id,
            )
        )
    return pd.DataFrame(validation_rows), pd.DataFrame(test_rows), locked, selected_alpha


def _retrospective_structured_pipeline(
    *, c: float, include_rating: bool, class_weight: str | None = "balanced"
) -> Pipeline:
    numeric = list(NUMERIC_BASE_FEATURES) + (["rating_num"] if include_rating else [])
    return Pipeline(
        [
            (
                "preprocess",
                sparse_structured_preprocessor(numeric, CATEGORICAL_BASE_FEATURES),
            ),
            (
                "model",
                LogisticRegression(
                    C=c,
                    l1_ratio=0.0,
                    class_weight=class_weight,
                    solver="lbfgs",
                    max_iter=1_200,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


_FIT_PHRASE_PATTERN = re.compile(
    r"\b(?:too\s+small|too\s+large|runs?\s+small|runs?\s+large|tight|loose|"
    r"true\s+to\s+size)\b",
    flags=re.IGNORECASE,
)


def mask_explicit_fit_phrases(text: pd.Series) -> pd.Series:
    """Predefined, conservative target-phrase mask for Experiment F."""

    return text.fillna("").astype(str).str.replace(
        _FIT_PHRASE_PATTERN, " [MASKED_FIT_PHRASE] ", regex=True
    )


def _run_text_experiments(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    *,
    primary_models: dict[str, LockedModel],
    config: RunConfig,
    run_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, LockedModel]]:
    """Experiment F: common-row post-rental text/rating comparisons."""

    y_train = train["target"].to_numpy(dtype=int)
    y_validation = validation["target"].to_numpy(dtype=int)
    y_test = test["target"].to_numpy(dtype=int)
    train_text = train["combined_review_text"].fillna("")
    validation_text = validation["combined_review_text"].fillna("")
    test_text = test["combined_review_text"].fillna("")
    validation_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    locked: dict[str, LockedModel] = {}
    max_features = min(config.text_max_features, 8_000) if config.is_smoke else config.text_max_features
    min_df = 2 if config.is_smoke else config.text_min_df

    def tune_text(
        model_id: str,
        model_name: str,
        candidates_spec: Iterable[tuple[dict[str, Any], BaseEstimator]],
        X_train: Any,
        X_validation: Any,
        feature_name: str,
    ) -> LockedModel:
        candidates: list[tuple[dict[str, Any], FittedOutcome]] = []
        for parameters, estimator in candidates_spec:
            outcome = _fit_and_validate(
                estimator, X_train, y_train, X_validation, y_validation, parameters
            )
            record = _record(
                model_id,
                model_name,
                "chronological",
                "validation",
                feature_name,
                outcome,
                run_id,
            )
            validation_rows.append(record)
            candidates.append((record, outcome))
        return _select_best(model_id, model_name, candidates)

    locked["M10"] = tune_text(
        "M10",
        "Count Naive Bayes (retrospective)",
        [
            (
                {"alpha": 1.0, "max_features": max_features, "min_df": min_df},
                count_nb_pipeline(max_features=max_features, min_df=min_df),
            )
        ],
        train_text,
        validation_text,
        "current_review_count",
    )
    text_c_grid = (0.1,) if config.is_smoke else (0.1, 1.0)
    locked["M11"] = tune_text(
        "M11",
        "Count logistic regression (retrospective)",
        [
            (
                {"C": c, "max_features": max_features, "min_df": min_df},
                count_logistic_pipeline(max_features=max_features, min_df=min_df, c=c),
            )
            for c in text_c_grid
        ],
        train_text,
        validation_text,
        "current_review_count",
    )
    ngram_grid = [(1, 1)] if config.is_smoke else [(1, 1), (1, 2)]
    locked["M12"] = tune_text(
        "M12",
        "TF-IDF logistic regression (retrospective)",
        [
            (
                {
                    "C": c,
                    "ngram_range": list(ngram),
                    "max_features": max_features,
                    "min_df": min_df,
                },
                tfidf_logistic_pipeline(
                    max_features=max_features, min_df=min_df, ngram_range=ngram, c=c
                ),
            )
            for ngram in ngram_grid
            for c in text_c_grid
        ],
        train_text,
        validation_text,
        "current_review_tfidf",
    )

    locked["RATING"] = tune_text(
        "RATING",
        "Structured plus current rating (retrospective)",
        [
            (
                {"C": c, "include_rating": True, "class_weight": "balanced"},
                _retrospective_structured_pipeline(c=c, include_rating=True),
            )
            for c in text_c_grid
        ],
        train,
        validation,
        "structured_plus_current_rating",
    )
    hybrid_c_grid = text_c_grid
    locked["M13"] = tune_text(
        "M13",
        "Structured plus TF-IDF (retrospective)",
        [
            (
                {"C": c, "include_rating": False, "max_features": max_features},
                hybrid_logistic_pipeline(
                    ALL_STRUCTURED,
                    include_rating=False,
                    max_features=max_features,
                    min_df=min_df,
                    c=c,
                ),
            )
            for c in hybrid_c_grid
        ],
        train,
        validation,
        "structured_plus_current_review",
    )
    locked["M13R"] = tune_text(
        "M13R",
        "Structured plus TF-IDF and rating (retrospective)",
        [
            (
                {"C": c, "include_rating": True, "max_features": max_features},
                hybrid_logistic_pipeline(
                    ALL_STRUCTURED,
                    include_rating=True,
                    max_features=max_features,
                    min_df=min_df,
                    c=c,
                ),
            )
            for c in hybrid_c_grid
        ],
        train,
        validation,
        "structured_plus_current_review_rating",
    )

    # Predefined explicit phrase masking is diagnostic, not claimed to remove
    # every linguistic fit cue.
    selected_tfidf_params = locked["M12"].outcome.parameters
    masked_train = mask_explicit_fit_phrases(train_text)
    masked_validation = mask_explicit_fit_phrases(validation_text)
    masked_test = mask_explicit_fit_phrases(test_text)
    ngram = tuple(selected_tfidf_params["ngram_range"])
    locked["M12_MASKED"] = tune_text(
        "M12_MASKED",
        "TF-IDF with explicit fit phrases masked",
        [
            (
                {
                    "C": float(selected_tfidf_params["C"]),
                    "ngram_range": list(ngram),
                    "mask": "predefined_fit_phrases",
                },
                tfidf_logistic_pipeline(
                    max_features=max_features,
                    min_df=min_df,
                    ngram_range=ngram,
                    c=float(selected_tfidf_params["C"]),
                ),
            )
        ],
        masked_train,
        masked_validation,
        "masked_current_review_tfidf",
    )

    test_inputs: dict[str, Any] = {
        "M10": test_text,
        "M11": test_text,
        "M12": test_text,
        "RATING": test,
        "M13": test,
        "M13R": test,
        "M12_MASKED": masked_test,
    }
    feature_names = {
        "M10": "current_review_count",
        "M11": "current_review_count",
        "M12": "current_review_tfidf",
        "RATING": "structured_plus_current_rating",
        "M13": "structured_plus_current_review",
        "M13R": "structured_plus_current_review_rating",
        "M12_MASKED": "masked_current_review_tfidf",
    }
    for model_id, model in locked.items():
        test_rows.append(
            _evaluate_locked(
                model,
                test_inputs[model_id],
                y_test,
                protocol="chronological",
                feature_set=feature_names[model_id],
                run_id=run_id,
            )
        )

    # Add the deployable structured comparator evaluated on these identical
    # rows; every temporal test row has a text string (possibly empty).
    comparator = primary_models["M6"]
    validation_rows.append(
        {
            **comparator.validation_record,
            "model_id": "PRE_RENTAL_COMPARATOR",
            "model_name": "Weighted structured pre-rental comparator",
        }
    )
    test_rows.append(
        {
            **(comparator.test_record or {}),
            "model_id": "PRE_RENTAL_COMPARATOR",
            "model_name": "Weighted structured pre-rental comparator",
        }
    )
    return pd.DataFrame(validation_rows), pd.DataFrame(test_rows), locked


def _cold_start_analysis(
    train: pd.DataFrame,
    test: pd.DataFrame,
    primary_models: dict[str, LockedModel],
    *,
    run_id: str,
) -> pd.DataFrame:
    """Experiment D metrics by fixed training-support and joint cold-start bins."""

    user_counts = train["user_id"].value_counts()
    item_counts = train["item_id"].value_counts()
    user_support = test["user_id"].map(user_counts).fillna(0).astype(int)
    item_support = test["item_id"].map(item_counts).fillna(0).astype(int)
    user_groups = pd.cut(
        user_support,
        bins=[-1, 0, 2, 5, np.inf],
        labels=["unseen", "seen_1_2", "seen_3_5", "seen_6_plus"],
    ).astype(str)
    item_groups = pd.cut(
        item_support,
        bins=[-1, 0, 2, 5, np.inf],
        labels=["unseen", "seen_1_2", "seen_3_5", "seen_6_plus"],
    ).astype(str)
    joint_groups = np.select(
        [
            (user_support > 0) & (item_support > 0),
            (user_support == 0) & (item_support > 0),
            (user_support > 0) & (item_support == 0),
        ],
        ["seen_user_seen_item", "unseen_user_seen_item", "seen_user_unseen_item"],
        default="unseen_user_unseen_item",
    )
    y_test = test["target"].to_numpy(dtype=int)
    rows: list[dict[str, Any]] = []
    group_sets = {
        "user_history": np.asarray(user_groups),
        "item_history": np.asarray(item_groups),
        "joint_history": np.asarray(joint_groups),
    }
    for group_type, group_values in group_sets.items():
        ordered = pd.Series(group_values).drop_duplicates().tolist()
        for group in ordered:
            mask = group_values == group
            if not np.any(mask):
                continue
            class_counts = np.bincount(y_test[mask], minlength=3)
            for model_id in ("M6", "M8"):
                model = primary_models[model_id]
                probabilities = (
                    model.test_probabilities[mask]
                    if model.test_probabilities is not None
                    else None
                )
                scores = model.test_scores[mask] if model.test_scores is not None else None
                metrics = evaluate_predictions(
                    y_test[mask],
                    model.test_predictions[mask],
                    probabilities=probabilities,
                    scores=scores,
                )
                rows.append(
                    {
                        "run_id": run_id,
                        "group_type": group_type,
                        "group": str(group),
                        "model_id": model_id,
                        "model_name": model.model_name,
                        "small_count": int(class_counts[0]),
                        "fit_count": int(class_counts[1]),
                        "large_count": int(class_counts[2]),
                        "all_classes_present": bool(np.all(class_counts > 0)),
                        "adequate_support": bool(mask.sum() >= 100 and np.all(class_counts > 0)),
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)


def _confidence_bins(
    y_true: np.ndarray, y_pred: np.ndarray, probabilities: np.ndarray, bins: int = 5
) -> pd.DataFrame:
    confidence = probabilities.max(axis=1)
    quantile_bins = pd.qcut(confidence, q=bins, duplicates="drop")
    frame = pd.DataFrame(
        {"target": y_true, "prediction": y_pred, "confidence": confidence, "bin": quantile_bins}
    )
    rows: list[dict[str, Any]] = []
    for interval, group in frame.groupby("bin", observed=True, sort=True):
        rows.append(
            {
                "confidence_bin": str(interval),
                "n_samples": int(len(group)),
                "mean_confidence": float(group["confidence"].mean()),
                "accuracy": float((group["target"] == group["prediction"]).mean()),
                "macro_f1": evaluate_predictions(
                    group["target"].to_numpy(), group["prediction"].to_numpy()
                )["macro_f1"],
            }
        )
    return pd.DataFrame(rows)


def _error_and_interpretability_analysis(
    train: pd.DataFrame,
    test_history: pd.DataFrame,
    primary_models: dict[str, LockedModel],
    text_models: dict[str, LockedModel],
    *,
    metrics_dir: Path,
) -> tuple[dict[str, str], str, str, pd.DataFrame]:
    """Experiment H subgroup errors, coefficients, confidence, examples."""

    best_model_id = max(
        primary_models,
        key=lambda key: primary_models[key].validation_record["macro_f1"],
    )
    probabilistic_ids = [
        key for key, model in primary_models.items() if model.outcome.probabilities is not None
    ]
    best_probability_id = max(
        probabilistic_ids,
        key=lambda key: primary_models[key].validation_record["macro_f1"],
    )
    best = primary_models[best_model_id]
    best_probability = primary_models[best_probability_id]
    y_test = test_history["target"].to_numpy(dtype=int)
    artifacts: dict[str, str] = {}

    category_rows: list[dict[str, Any]] = []
    category_values = test_history["category"].fillna("__missing__").astype(str)
    for category, index in category_values.groupby(category_values).groups.items():
        positions = test_history.index.get_indexer(index)
        if len(positions) < 100:
            continue
        metrics = evaluate_predictions(y_test[positions], best.test_predictions[positions])
        category_rows.append({"category": category, **metrics})
    category_frame = pd.DataFrame(category_rows).sort_values("macro_f1")
    category_path = metrics_dir / "error_by_category.csv"
    category_frame.to_csv(category_path, index=False)
    artifacts["error_by_category"] = str(category_path)

    missing_count = test_history[
        ["height_missing", "weight_missing", "bust_missing", "age_missing"]
    ].sum(axis=1)
    availability_group = pd.cut(
        missing_count,
        bins=[-1, 0, 1, 3, np.inf],
        labels=["complete_measurements", "one_missing", "two_or_three_missing", "all_missing"],
    ).astype(str)
    availability_rows: list[dict[str, Any]] = []
    for group in pd.Series(availability_group).drop_duplicates():
        mask = np.asarray(availability_group == group)
        if not np.any(mask):
            continue
        availability_rows.append(
            {
                "measurement_availability": group,
                **evaluate_predictions(y_test[mask], best.test_predictions[mask]),
            }
        )
    availability_frame = pd.DataFrame(availability_rows)
    availability_path = metrics_dir / "error_by_measurement_availability.csv"
    availability_frame.to_csv(availability_path, index=False)
    artifacts["error_by_measurement_availability"] = str(availability_path)

    confidence_frame = _confidence_bins(
        y_test,
        best_probability.test_predictions,
        best_probability.test_probabilities,
    )
    confidence_path = metrics_dir / "confidence_bins.csv"
    confidence_frame.to_csv(confidence_path, index=False)
    artifacts["confidence_bins"] = str(confidence_path)

    # Interpretable personalized structured coefficients (not causal effects).
    structured_estimator = primary_models["M8"].outcome.estimator
    preprocessor = structured_estimator.named_steps["preprocess"]
    feature_names = np.asarray(preprocessor.get_feature_names_out(), dtype=str)
    coefficients = structured_estimator.named_steps["model"].coef_
    structured_rows: list[dict[str, Any]] = []
    for class_index, class_name in enumerate(LABEL_NAMES):
        order = np.argsort(coefficients[class_index])
        for direction, selected in (
            ("negative", order[:15]),
            ("positive", order[-15:][::-1]),
        ):
            for rank, feature_index in enumerate(selected, start=1):
                structured_rows.append(
                    {
                        "class": class_name,
                        "direction": direction,
                        "rank": rank,
                        "feature": feature_names[feature_index],
                        "coefficient": float(coefficients[class_index, feature_index]),
                    }
                )
    structured_coefficients = pd.DataFrame(structured_rows)
    structured_path = metrics_dir / "top_structured_coefficients.csv"
    structured_coefficients.to_csv(structured_path, index=False)
    artifacts["top_structured_coefficients"] = str(structured_path)

    text_estimator = text_models["M12"].outcome.estimator
    text_features = np.asarray(
        text_estimator.named_steps["vectorize"].get_feature_names_out(), dtype=str
    )
    text_coefficients = text_estimator.named_steps["model"].coef_
    text_rows: list[dict[str, Any]] = []
    for class_index, class_name in enumerate(LABEL_NAMES):
        order = np.argsort(text_coefficients[class_index])
        for direction, selected in (
            ("negative", order[:15]),
            ("positive", order[-15:][::-1]),
        ):
            for rank, feature_index in enumerate(selected, start=1):
                text_rows.append(
                    {
                        "class": class_name,
                        "direction": direction,
                        "rank": rank,
                        "feature": text_features[feature_index],
                        "coefficient": float(text_coefficients[class_index, feature_index]),
                    }
                )
    text_coefficients_frame = pd.DataFrame(text_rows)
    text_path = metrics_dir / "top_text_coefficients.csv"
    text_coefficients_frame.to_csv(text_path, index=False)
    artifacts["top_text_coefficients"] = str(text_path)

    confidence = (
        best_probability.test_probabilities.max(axis=1)
        if best_model_id == best_probability_id
        else np.full(len(test_history), np.nan)
    )
    examples = test_history[
        [
            "category",
            "size_num",
            "height_inches",
            "weight_lbs",
            "bust_band",
            "bust_cup_index",
            "hist_user_count",
            "hist_item_count",
        ]
    ].copy()
    examples["actual"] = [LABEL_NAMES[value] for value in y_test]
    examples["predicted"] = [LABEL_NAMES[value] for value in best.test_predictions]
    examples["ordinal_error"] = np.abs(y_test - best.test_predictions)
    examples["confidence"] = confidence
    severe = examples.loc[examples["ordinal_error"] == 2].head(6)
    ordinary = examples.loc[examples["ordinal_error"] == 1].head(6)
    example_frame = pd.concat([severe, ordinary]).reset_index(drop=True)
    examples_path = metrics_dir / "anonymized_error_examples.csv"
    example_frame.to_csv(examples_path, index=False)
    artifacts["anonymized_error_examples"] = str(examples_path)
    return artifacts, best_model_id, best_probability_id, confidence_frame


def _add_minority_abstention_metrics(
    curve: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
) -> pd.DataFrame:
    result = curve.copy()
    confidence = probabilities.max(axis=1)
    values: list[dict[str, float]] = []
    for threshold in result["threshold"]:
        covered = confidence >= threshold
        minority = np.isin(y_true, [0, 2])
        covered_minority = covered & minority
        if covered_minority.any():
            minority_accuracy = float(
                np.mean(y_true[covered_minority] == y_pred[covered_minority])
            )
        else:
            minority_accuracy = 0.0
        recalls = []
        for label in (0, 2):
            denominator = np.sum((y_true == label) & covered)
            numerator = np.sum((y_true == label) & covered & (y_pred == label))
            recalls.append(float(numerator / denominator) if denominator else 0.0)
        values.append(
            {
                "minority_accuracy": minority_accuracy,
                "covered_recall_small": recalls[0],
                "covered_recall_large": recalls[1],
            }
        )
    return pd.concat([result.reset_index(drop=True), pd.DataFrame(values)], axis=1)


def _uncertainty_and_abstention(
    validation: pd.DataFrame,
    test: pd.DataFrame,
    primary_models: dict[str, LockedModel],
    *,
    config: RunConfig,
    metrics_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Experiments I/J with user clusters and validation-selected threshold."""

    best_id = max(
        primary_models,
        key=lambda key: primary_models[key].validation_record["macro_f1"],
    )
    y_test = test["target"].to_numpy(dtype=int)
    bootstrap_rows: list[dict[str, Any]] = []
    for model_id in dict.fromkeys([best_id, "M6", "M8"]):
        model = primary_models[model_id]
        interval = user_cluster_bootstrap_macro_f1(
            y_test,
            model.test_predictions,
            test["user_id"].to_numpy(),
            n_bootstrap=(100 if config.is_smoke else config.bootstrap_replicates),
            random_state=config.seed,
        )
        bootstrap_rows.append(
            {"model_id": model_id, "model": model.model_name, **interval}
        )
    bootstrap_frame = pd.DataFrame(bootstrap_rows)
    bootstrap_frame.to_csv(metrics_dir / "bootstrap_intervals.csv", index=False)
    paired = paired_user_cluster_bootstrap_macro_f1(
        y_test,
        primary_models["M6"].test_predictions,
        primary_models["M8"].test_predictions,
        test["user_id"].to_numpy(),
        n_bootstrap=(100 if config.is_smoke else config.bootstrap_replicates),
        random_state=config.seed,
    )
    paired.update(
        {
            "baseline_model_id": "M6",
            "candidate_model_id": "M8",
            "interpretation": "candidate minus baseline",
        }
    )
    _write_json(metrics_dir / "paired_bootstrap.json", paired)

    probabilistic_ids = [
        key for key, model in primary_models.items() if model.outcome.probabilities is not None
    ]
    probability_id = max(
        probabilistic_ids,
        key=lambda key: primary_models[key].validation_record["macro_f1"],
    )
    model = primary_models[probability_id]
    thresholds = np.round(np.linspace(0.30, 0.95, 14), 3)
    y_validation = validation["target"].to_numpy(dtype=int)
    validation_curve = confidence_abstention_curve(
        y_validation,
        model.outcome.predictions,
        model.outcome.probabilities,
        thresholds=thresholds,
    )
    validation_curve = _add_minority_abstention_metrics(
        validation_curve,
        y_validation,
        model.outcome.predictions,
        model.outcome.probabilities,
    )
    eligible = validation_curve.loc[
        (validation_curve["coverage"] >= 0.50)
        & (validation_curve["minority_coverage"] >= 0.40)
    ]
    if eligible.empty:
        eligible = validation_curve
    selected_row = eligible.sort_values(
        ["accuracy", "macro_f1", "threshold"], ascending=[False, False, False]
    ).iloc[0]
    selected_threshold = float(selected_row["threshold"])
    test_curve = confidence_abstention_curve(
        y_test,
        model.test_predictions,
        model.test_probabilities,
        thresholds=thresholds,
    )
    test_curve = _add_minority_abstention_metrics(
        test_curve,
        y_test,
        model.test_predictions,
        model.test_probabilities,
    )
    validation_curve["stage"] = "validation"
    test_curve["stage"] = "test"
    combined_curve = pd.concat([validation_curve, test_curve], ignore_index=True)
    combined_curve["selected_threshold"] = np.isclose(
        combined_curve["threshold"], selected_threshold
    )
    combined_curve["model_id"] = probability_id
    combined_curve.to_csv(metrics_dir / "abstention_curve.csv", index=False)
    test_selected = test_curve.loc[
        np.isclose(test_curve["threshold"], selected_threshold)
    ].iloc[0]
    abstention_summary = {
        "model_id": probability_id,
        "model_name": model.model_name,
        "selected_on": "validation",
        "selection_rule": (
            "highest validation accuracy with overall coverage >= 0.50 and "
            "minority coverage >= 0.40; ties macro-F1 then threshold"
        ),
        "selected_threshold": selected_threshold,
        "validation": selected_row.to_dict(),
        "test": test_selected.to_dict(),
        "calibration_claim": False,
        "note": "Raw confidence is diagnostic; class-weighted probabilities are not assumed calibrated.",
    }
    _write_json(metrics_dir / "abstention_summary.json", abstention_summary)
    return bootstrap_frame, paired, combined_curve, abstention_summary


def _generate_research_figures(
    *,
    temporal_test: pd.DataFrame,
    text_test: pd.DataFrame,
    random_test: pd.DataFrame,
    sensitivity: pd.DataFrame,
    ablation: pd.DataFrame,
    cold_start: pd.DataFrame,
    bootstrap: pd.DataFrame,
    abstention: pd.DataFrame,
    confidence_bins: pd.DataFrame,
    primary_models: dict[str, LockedModel],
    y_test: np.ndarray,
    figures_dir: Path,
    metrics_dir: Path,
) -> list[str]:
    """Create Experiments A-J figures from saved tidy result objects."""

    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    main_plot = temporal_test[["model_name", "accuracy", "macro_f1"]].rename(
        columns={"model_name": "model"}
    )
    paths.append(
        plot_accuracy_macro_f1(
            main_plot,
            figures_dir / "11_main_model_comparison.png",
            title="Held-out pre-rental model comparison",
        )
    )

    imbalance_plot = temporal_test.loc[
        temporal_test["model_id"].isin(["M0", "M5", "M6"]),
        ["model_name", "accuracy", "macro_f1"],
    ].rename(columns={"model_name": "model"})
    paths.append(
        plot_accuracy_macro_f1(
            imbalance_plot,
            figures_dir / "12_accuracy_vs_macro_f1.png",
            title="Class imbalance: accuracy can conceal minority failure",
        )
    )

    confusion_models = ["M0", "M6", "M8"]
    best_id = max(
        primary_models,
        key=lambda key: primary_models[key].validation_record["macro_f1"],
    )
    if best_id not in confusion_models:
        confusion_models.append(best_id)
    matrices: dict[str, np.ndarray] = {}
    for model_id in confusion_models:
        model = primary_models[model_id]
        frame = confusion_matrix_frame(y_test, model.test_predictions)
        frame.to_csv(metrics_dir / f"confusion_{model_id}.csv")
        matrices[f"{model_id}: {model.model_name}"] = frame.to_numpy()
    paths.append(
        plot_normalized_confusion_matrices(
            matrices,
            figures_dir / "13_confusion_matrices.png",
            title="Normalized held-out confusion matrices",
        )
    )

    score_models: dict[str, np.ndarray] = {}
    for model_id in ("M5", "M6", "M8"):
        model = primary_models[model_id]
        continuous = model.test_probabilities if model.test_probabilities is not None else model.test_scores
        if continuous is not None:
            score_models[model_id] = continuous
    paths.append(
        plot_small_large_precision_recall(
            y_test,
            score_models,
            figures_dir / "14_minority_precision_recall.png",
        )
    )

    ablation_test = ablation.loc[ablation["stage"] == "test"].rename(
        columns={"feature_group": "feature_set"}
    )
    paths.append(
        plot_feature_ablation(
            ablation_test,
            figures_dir / "15_feature_ablation.png",
            title="Controlled weighted-logistic feature ablation",
        )
    )

    for model_id, filename, title in (
        ("M5", "16_logistic_regularization.png", "Unweighted logistic regularization"),
        ("M6", "17_weighted_logistic_regularization.png", "Weighted logistic regularization"),
    ):
        subset = sensitivity.loc[sensitivity["model_id"] == model_id]
        pivot = subset.pivot(index="parameter_value", columns="stage", values="macro_f1").reset_index()
        pivot = pivot.rename(
            columns={
                "parameter_value": "regularization",
                "train": "train_macro_f1",
                "validation": "validation_macro_f1",
            }
        )
        selected = float(primary_models[model_id].outcome.parameters["C"])
        paths.append(
            plot_regularization_curves(
                pivot,
                figures_dir / filename,
                selected_value=selected,
                title=title,
            )
        )

    cold_user = cold_start.loc[cold_start["group_type"] == "user_history"].rename(
        columns={"model_id": "model"}
    )
    paths.append(
        plot_cold_start_comparison(
            cold_user,
            figures_dir / "18_user_cold_start.png",
            title="Personalization across user-history support",
        )
    )
    cold_item = cold_start.loc[cold_start["group_type"] == "item_history"].rename(
        columns={"model_id": "model"}
    )
    paths.append(
        plot_cold_start_comparison(
            cold_item,
            figures_dir / "19_item_cold_start.png",
            title="Personalization across item-history support",
        )
    )

    common_ids = sorted(set(temporal_test["model_id"]) & set(random_test["model_id"]))
    temporal_comparison = temporal_test.loc[
        temporal_test["model_id"].isin(common_ids),
        ["model_id", "accuracy", "macro_f1"],
    ].assign(split="chronological")
    random_comparison = random_test.loc[
        random_test["model_id"].isin(common_ids),
        ["model_id", "accuracy", "macro_f1"],
    ].assign(split="random")
    protocol_comparison = pd.concat([temporal_comparison, random_comparison]).rename(
        columns={"model_id": "model"}
    )
    paths.append(
        plot_temporal_random_comparison(
            protocol_comparison,
            figures_dir / "20_temporal_vs_random.png",
        )
    )

    paths.append(
        plot_bootstrap_ci_comparison(
            bootstrap,
            figures_dir / "21_bootstrap_intervals.png",
        )
    )
    test_abstention = abstention.loc[abstention["stage"] == "test"]
    paths.append(
        plot_abstention_coverage_performance(
            test_abstention,
            figures_dir / "22_abstention_tradeoff.png",
        )
    )
    paths.append(
        plot_confidence_bin_accuracy(
            confidence_bins,
            figures_dir / "23_confidence_bins.png",
        )
    )
    retrospective_plot = text_test[["model_name", "accuracy", "macro_f1"]].rename(
        columns={"model_name": "model"}
    )
    paths.append(
        plot_accuracy_macro_f1(
            retrospective_plot,
            figures_dir / "24_retrospective_text_comparison.png",
            title="Retrospective review/rating models (not deployable pre-rental)",
        )
    )
    return [str(path) for path in paths]


def _hypothesis_findings(
    temporal_test: pd.DataFrame,
    text_test: pd.DataFrame,
    cold_start: pd.DataFrame,
    paired_bootstrap: dict[str, Any],
    primary_models: dict[str, LockedModel],
    text_models: dict[str, LockedModel],
) -> dict[str, Any]:
    """Create numeric, non-fabricated hypothesis summaries from result objects."""

    temporal = temporal_test.set_index("model_id")
    majority = temporal.loc["M0"]
    weighted = temporal.loc["M6"]
    personalized = temporal.loc["M8"]
    pre_comparator = text_test.set_index("model_id").loc["PRE_RENTAL_COMPARATOR"]
    retrospective_ids = [key for key in text_models]
    retrospective_rows = text_test.loc[text_test["model_id"].isin(retrospective_ids)]
    best_retrospective = retrospective_rows.loc[retrospective_rows["macro_f1"].idxmax()]

    user_cold = cold_start.loc[
        (cold_start["group_type"] == "user_history") & (cold_start["model_id"] == "M8")
    ].set_index("group")
    sparse_user_f1 = float(user_cold.loc["unseen", "macro_f1"])
    rich_user_f1 = float(user_cold.loc["seen_6_plus", "macro_f1"])
    if rich_user_f1 > sparse_user_f1:
        h3_status = "supported_by_observed_strata"
    elif rich_user_f1 < sparse_user_f1:
        h3_status = "contradicted_by_observed_strata"
    else:
        h3_status = "inconclusive"

    paired_low = float(paired_bootstrap["macro_f1_delta_ci_lower"])
    paired_high = float(paired_bootstrap["macro_f1_delta_ci_upper"])
    if paired_low > 0:
        h2_status = "supported"
    elif paired_high < 0:
        h2_status = "contradicted"
    else:
        h2_status = "inconclusive"

    best_primary_id = max(
        primary_models,
        key=lambda key: primary_models[key].validation_record["macro_f1"],
    )
    nonlinear_or_ordinal_best = max(
        ["M4", "M9"], key=lambda key: temporal.loc[key, "macro_f1"]
    )
    h5_delta = float(
        temporal.loc[nonlinear_or_ordinal_best, "macro_f1"] - temporal.loc["M5", "macro_f1"]
    )
    return {
        "best_pre_rental_model": {
            "selection_basis": "highest chronological validation macro_f1",
            "model_id": best_primary_id,
            "model_name": primary_models[best_primary_id].model_name,
            "validation_macro_f1": float(
                primary_models[best_primary_id].validation_record["macro_f1"]
            ),
            "test_macro_f1": float(temporal.loc[best_primary_id, "macro_f1"]),
            "test_accuracy": float(temporal.loc[best_primary_id, "accuracy"]),
        },
        "best_retrospective_model": {
            "selection_note": "test summary shown after validation-selected configurations; retrospective only",
            "model_id": str(best_retrospective["model_id"]),
            "model_name": str(best_retrospective["model_name"]),
            "test_macro_f1": float(best_retrospective["macro_f1"]),
            "test_accuracy": float(best_retrospective["accuracy"]),
        },
        "H1": {
            "status": (
                "supported"
                if majority["accuracy"] > majority["macro_f1"]
                and weighted["macro_f1"] > majority["macro_f1"]
                else "not_supported"
            ),
            "majority_accuracy": float(majority["accuracy"]),
            "majority_macro_f1": float(majority["macro_f1"]),
            "weighted_accuracy": float(weighted["accuracy"]),
            "weighted_macro_f1": float(weighted["macro_f1"]),
            "weighted_small_recall": float(weighted["recall_small"]),
            "weighted_large_recall": float(weighted["recall_large"]),
        },
        "H2": {
            "status": h2_status,
            "personalized_minus_nonpersonalized_test_macro_f1": float(
                personalized["macro_f1"] - weighted["macro_f1"]
            ),
            "paired_user_cluster_ci": [paired_low, paired_high],
        },
        "H3": {
            "status": h3_status,
            "personalized_unseen_user_macro_f1": sparse_user_f1,
            "personalized_6_plus_user_macro_f1": rich_user_f1,
            "note": "descriptive supported strata; no causal interpretation",
        },
        "H4": {
            "status": (
                "supported"
                if best_retrospective["macro_f1"] > pre_comparator["macro_f1"]
                else "not_supported"
            ),
            "best_retrospective_minus_pre_rental_macro_f1": float(
                best_retrospective["macro_f1"] - pre_comparator["macro_f1"]
            ),
            "availability": "review text and current rating are post-rental only",
        },
        "H5": {
            "status": "supported" if h5_delta > 0 else "not_supported",
            "best_ordinal_or_nonlinear_model": nonlinear_or_ordinal_best,
            "macro_f1_delta_vs_unweighted_logistic": h5_delta,
        },
    }


def _git_revision() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _dependency_versions() -> dict[str, str | None]:
    packages = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "seaborn",
        "nbformat",
        "nbclient",
        "nbconvert",
        "pytest",
    ]
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def run_experiments(config: RunConfig | None = None) -> dict[str, Any]:
    """Execute EDA and Experiments A-J, save artifacts, and return the manifest."""

    config = config or RunConfig()
    run_started = datetime.now(timezone.utc)
    wall_start = time.perf_counter()
    validate_gzip(DATA_PATH)
    checksum = file_sha256(DATA_PATH)
    if checksum != EXPECTED_DATA_SHA256:
        raise ValueError(
            f"Dataset checksum {checksum} differs from verified {EXPECTED_DATA_SHA256}"
        )
    run_id = f"{config.mode}-{run_started.strftime('%Y%m%dT%H%M%SZ')}-{checksum[:8]}"
    base_dir = ARTIFACT_DIR if not config.is_smoke else ARTIFACT_DIR / "smoke"
    metrics_dir = METRICS_DIR if not config.is_smoke else base_dir / "metrics"
    figures_dir = FIGURES_DIR if not config.is_smoke else base_dir / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw, load_report = load_jsonl_gzip(DATA_PATH)
    deduplicated, duplicate_report = remove_exact_duplicates(raw)
    clean, cleaning_report = clean_dataframe(deduplicated)
    eligible_full = eligible_modeling_rows(clean, require_date=True)
    full_dataset_summary = summarize_dataset(raw, eligible_full)
    frame = (
        _smoke_population(eligible_full, config.smoke_rows, config.seed)
        if config.is_smoke
        else eligible_full
    )

    eda_outputs = generate_eda_artifacts(
        raw if not config.is_smoke else raw.loc[raw.index.intersection(frame.index)],
        frame,
        metrics_dir,
        figures_dir,
        minimum_category_support=100 if config.is_smoke else 500,
    )

    temporal_split = chronological_split(
        frame,
        train_fraction=config.temporal_train_fraction,
        validation_fraction=config.temporal_validation_fraction,
    )
    random_split = stratified_random_split(
        frame,
        train_fraction=config.random_train_fraction,
        validation_fraction=config.random_validation_fraction,
        seed=config.seed,
    )
    split_payload = {
        "chronological": temporal_split.summary,
        "stratified_random": random_split.summary,
    }
    _write_json(metrics_dir / "split_summary.json", split_payload)
    temporal_train = temporal_split.subset(frame, "train")
    temporal_validation = temporal_split.subset(frame, "validation")
    temporal_test = temporal_split.subset(frame, "test")

    (
        primary_models,
        temporal_validation_metrics,
        temporal_test_metrics,
        sensitivity,
        history_frames,
        temporal_history_alpha,
    ) = _run_primary_models(
        temporal_train,
        temporal_validation,
        temporal_test,
        config=config,
        run_id=run_id,
    )
    train_history, validation_history, test_history = history_frames
    feature_ablation = _run_feature_ablation(
        train_history,
        validation_history,
        test_history,
        primary_models=primary_models,
        config=config,
        run_id=run_id,
    )
    (
        random_validation_metrics,
        random_test_metrics,
        random_models,
        random_history_alpha,
    ) = _run_random_diagnostic(frame, random_split, config=config, run_id=run_id)
    text_validation_metrics, text_test_metrics, text_models = _run_text_experiments(
        temporal_train,
        temporal_validation,
        temporal_test,
        primary_models=primary_models,
        config=config,
        run_id=run_id,
    )
    cold_start = _cold_start_analysis(
        temporal_train, temporal_test, primary_models, run_id=run_id
    )
    error_artifacts, best_id, best_probability_id, confidence_bins = (
        _error_and_interpretability_analysis(
            temporal_train,
            test_history,
            primary_models,
            text_models,
            metrics_dir=metrics_dir,
        )
    )
    bootstrap, paired_bootstrap, abstention, abstention_summary = (
        _uncertainty_and_abstention(
            temporal_validation,
            temporal_test,
            primary_models,
            config=config,
            metrics_dir=metrics_dir,
        )
    )

    tables = {
        "temporal_validation_metrics": temporal_validation_metrics,
        "temporal_test_metrics": temporal_test_metrics,
        "random_validation_metrics": random_validation_metrics,
        "random_test_metrics": random_test_metrics,
        "feature_ablation": feature_ablation,
        "cold_start": cold_start,
        "text_validation_metrics": text_validation_metrics,
        "text_test_metrics": text_test_metrics,
        "regularization_sensitivity": sensitivity,
    }
    table_paths: dict[str, str] = {}
    for name, table in tables.items():
        path = metrics_dir / f"{name}.csv"
        table.to_csv(path, index=False)
        table_paths[name] = str(path)

    findings = _hypothesis_findings(
        temporal_test_metrics,
        text_test_metrics,
        cold_start,
        paired_bootstrap,
        primary_models,
        text_models,
    )
    findings["run_id"] = run_id
    findings["selected_history_alpha"] = {
        "chronological": temporal_history_alpha,
        "random": random_history_alpha,
    }
    findings["best_probability_model_for_abstention"] = best_probability_id
    findings["abstention"] = abstention_summary
    findings_path = metrics_dir / "findings.json"
    _write_json(findings_path, findings)

    research_figures = _generate_research_figures(
        temporal_test=temporal_test_metrics,
        text_test=text_test_metrics,
        random_test=random_test_metrics,
        sensitivity=sensitivity,
        ablation=feature_ablation,
        cold_start=cold_start,
        bootstrap=bootstrap,
        abstention=abstention,
        confidence_bins=confidence_bins,
        primary_models=primary_models,
        y_test=temporal_test["target"].to_numpy(dtype=int),
        figures_dir=figures_dir,
        metrics_dir=metrics_dir,
    )

    selected_hyperparameters = {
        "chronological": {
            model_id: model.outcome.parameters for model_id, model in primary_models.items()
        },
        "random": {
            model_id: model.outcome.parameters for model_id, model in random_models.items()
        },
        "retrospective": {
            model_id: model.outcome.parameters for model_id, model in text_models.items()
        },
    }
    selected_path = metrics_dir / "selected_hyperparameters.json"
    _write_json(selected_path, selected_hyperparameters)

    total_runtime = time.perf_counter() - wall_start
    status = "SMOKE_TEST_PASSED" if config.is_smoke else "FULL_RUN_PASSED"
    artifact_paths = sorted(
        {
            *table_paths.values(),
            *eda_outputs["tables"],
            *eda_outputs["figures"],
            *research_figures,
            *error_artifacts.values(),
            str(findings_path),
            str(selected_path),
            str(metrics_dir / "split_summary.json"),
            str(metrics_dir / "bootstrap_intervals.csv"),
            str(metrics_dir / "paired_bootstrap.json"),
            str(metrics_dir / "abstention_curve.csv"),
            str(metrics_dir / "abstention_summary.json"),
        }
    )
    manifest = {
        "run_id": run_id,
        "timestamp_started_utc": run_started.isoformat(),
        "timestamp_completed_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "mode": config.mode,
        "dataset": {
            "path": str(DATA_PATH.relative_to(PROJECT_ROOT)),
            "bytes": DATA_PATH.stat().st_size,
            "sha256": checksum,
            "dimensions_raw": [int(len(raw)), 15],
            "dimensions_after_exact_deduplication": [int(len(eligible_full)), 15],
            "active_run_rows": int(len(frame)),
            "load_report": load_report,
            "duplicate_report": duplicate_report,
            "cleaning_report": cleaning_report,
            "summary": full_dataset_summary,
        },
        "random_seed": config.seed,
        "configuration": config.to_dict(),
        "splits": split_payload,
        "selected_hyperparameters": selected_hyperparameters,
        "best_pre_rental_model_id": best_id,
        "best_probability_model_id": best_probability_id,
        "experiments": {
            letter: status for letter in list("ABCDEFGHIJ")
        },
        "execution_times": {"total_experiment_seconds": total_runtime},
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
        },
        "dependencies": _dependency_versions(),
        "git_revision": _git_revision(),
        "artifacts": [
            str(Path(path).relative_to(PROJECT_ROOT))
            if Path(path).is_absolute()
            else path
            for path in artifact_paths
        ],
        "notebook": {
            "execution_status": "NOT_STARTED",
            "html_export_status": "NOT_STARTED",
        },
        "known_warnings": [
            "review_date is a proxy for feedback availability, not transaction time",
            "profile measurements may have been recorded retrospectively",
            "class-weighted model probabilities are not assumed calibrated",
            "text/rating models are retrospective and unavailable pre-rental",
        ]
        + (["smoke run uses a deterministic real-data sample; not final results"] if config.is_smoke else []),
    }
    manifest_path = base_dir / "run_manifest.json"
    _write_json(manifest_path, manifest)
    return manifest
