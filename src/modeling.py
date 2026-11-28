"""Course-aligned baselines, preprocessing pipelines, and estimators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import LinearSVC

from .config import CLASS_LABELS, RANDOM_SEED
from .preprocessing import assert_pre_rental_features


def _class_prior(y: Sequence[int]) -> np.ndarray:
    raw = np.asarray(y)
    if raw.ndim != 1 or len(raw) == 0:
        raise ValueError("y must be a non-empty one-dimensional class vector")
    if not np.isin(raw, CLASS_LABELS).all():
        raise ValueError(f"y contains labels outside the fixed class order {CLASS_LABELS}")
    counts = np.bincount(raw.astype(int), minlength=len(CLASS_LABELS)).astype(float)
    return counts / counts.sum()


class MajorityClassifier(BaseEstimator, ClassifierMixin):
    """Always predict the most common training label and its empirical prior."""

    def fit(self, X: Any, y: Sequence[int]) -> "MajorityClassifier":
        self.classes_ = np.asarray(CLASS_LABELS)
        self.class_prior_ = _class_prior(y)
        self.majority_class_ = int(np.argmax(self.class_prior_))
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.full(len(X), self.majority_class_, dtype=int)

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.tile(self.class_prior_, (len(X), 1))


class StratifiedRandomClassifier(BaseEstimator, ClassifierMixin):
    """Seeded chance baseline sampled from the empirical training prior."""

    def __init__(self, random_state: int = RANDOM_SEED):
        self.random_state = random_state

    def fit(self, X: Any, y: Sequence[int]) -> "StratifiedRandomClassifier":
        self.classes_ = np.asarray(CLASS_LABELS)
        self.class_prior_ = _class_prior(y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        rng = np.random.default_rng(self.random_state)
        return rng.choice(self.classes_, size=len(X), p=self.class_prior_)

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.tile(self.class_prior_, (len(X), 1))


class CategoryPriorClassifier(BaseEstimator, ClassifierMixin):
    """Smoothed per-category class frequencies with a global fallback."""

    def __init__(self, alpha: float = 10.0, category_column: str = "category"):
        self.alpha = alpha
        self.category_column = category_column

    def fit(self, X: pd.DataFrame, y: Sequence[int]) -> "CategoryPriorClassifier":
        if self.alpha < 0:
            raise ValueError("alpha must be non-negative")
        self.classes_ = np.asarray(CLASS_LABELS)
        y_array = np.asarray(y, dtype=int)
        self.global_prior_ = _class_prior(y_array)
        categories = X[self.category_column].fillna("__MISSING__").astype(str)
        table = pd.crosstab(categories, y_array).reindex(columns=CLASS_LABELS, fill_value=0)
        counts = table.to_numpy(dtype=float)
        totals = counts.sum(axis=1, keepdims=True)
        probabilities = (counts + self.alpha * self.global_prior_) / (totals + self.alpha)
        self.category_probabilities_ = dict(zip(table.index, probabilities, strict=True))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        categories = X[self.category_column].fillna("__MISSING__").astype(str)
        return np.vstack(
            [self.category_probabilities_.get(category, self.global_prior_) for category in categories]
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class HistoricalPriorClassifier(BaseEstimator, ClassifierMixin):
    """Combine user/item smoothed historical probabilities by support."""

    def __init__(self, support_scale: float = 10.0):
        self.support_scale = support_scale

    def fit(self, X: pd.DataFrame, y: Sequence[int]) -> "HistoricalPriorClassifier":
        self.classes_ = np.asarray(CLASS_LABELS)
        self.global_prior_ = _class_prior(y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        user_prob = X[
            ["hist_user_prob_small", "hist_user_prob_fit", "hist_user_prob_large"]
        ].to_numpy(dtype=float)
        item_prob = X[
            ["hist_item_prob_small", "hist_item_prob_fit", "hist_item_prob_large"]
        ].to_numpy(dtype=float)
        user_count = X["hist_user_count"].to_numpy(dtype=float)
        item_count = X["hist_item_count"].to_numpy(dtype=float)
        user_weight = user_count / (user_count + self.support_scale)
        item_weight = item_count / (item_count + self.support_scale)
        global_weight = np.ones(len(X), dtype=float)
        denominator = (user_weight + item_weight + global_weight)[:, None]
        probabilities = (
            user_weight[:, None] * user_prob
            + item_weight[:, None] * item_prob
            + global_weight[:, None] * self.global_prior_
        ) / denominator
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


@dataclass(frozen=True)
class FeatureSet:
    """Named structured feature set for controlled ablations."""

    name: str
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]

    @property
    def all_columns(self) -> list[str]:
        return list(self.numeric + self.categorical)

    def validate_pre_rental(self) -> None:
        assert_pre_rental_features(self.all_columns)


def _as_float32_csr(matrix: Any) -> sparse.csr_matrix:
    """Return a memory-bounded CSR matrix without changing feature order."""

    return sparse.csr_matrix(matrix, dtype=np.float32)


def _pandas_na_to_numpy_nan(values: Any) -> np.ndarray:
    """Normalize pandas nullable scalars before scikit-learn imputers.

    ``pd.NA != pd.NA`` yields another nullable scalar rather than a boolean,
    which makes sklearn's object missing-mask ambiguous.  A plain object array
    with ``np.nan`` retains values and has conventional missing semantics.
    """

    if isinstance(values, (pd.DataFrame, pd.Series)):
        array = values.astype(object).to_numpy(copy=True)
    else:
        array = np.asarray(values, dtype=object).copy()
    array[pd.isna(array)] = np.nan
    return array


def sparse_structured_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    *,
    min_frequency: int | float | None = 20,
) -> Pipeline:
    """Train-only median/scale and missing/one-hot sparse preprocessing."""

    numeric_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler(with_mean=False)),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            (
                "normalize_missing",
                FunctionTransformer(
                    _pandas_na_to_numpy_nan,
                    feature_names_out="one-to-one",
                ),
            ),
            (
                "impute",
                SimpleImputer(
                    strategy="constant", fill_value="__MISSING__", keep_empty_features=True
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_frequency,
                    sparse_output=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    columns = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, list(numeric_features)),
            ("categorical", categorical_pipeline, list(categorical_features)),
        ],
        sparse_threshold=1.0,
        verbose_feature_names_out=True,
    )
    # ColumnTransformer returns dense output when a feature set contains only
    # dense numeric columns. The final conversion makes the sparse contract
    # unconditional and keeps structured/text concatenation memory-safe.
    return Pipeline(
        [
            ("columns", columns),
            (
                "to_csr",
                FunctionTransformer(
                    _as_float32_csr,
                    accept_sparse=True,
                    feature_names_out="one-to-one",
                ),
            ),
        ]
    )


def dense_ordinal_preprocessor(
    numeric_features: Sequence[str], categorical_features: Sequence[str]
) -> ColumnTransformer:
    """Bounded dense representation for histogram gradient boosting."""

    numeric_pipeline = Pipeline(
        [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    )
    categorical_pipeline = Pipeline(
        [
            (
                "normalize_missing",
                FunctionTransformer(
                    _pandas_na_to_numpy_nan,
                    feature_names_out="one-to-one",
                ),
            ),
            (
                "impute",
                SimpleImputer(
                    strategy="constant", fill_value="__MISSING__", keep_empty_features=True
                ),
            ),
            (
                "ordinal",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                    dtype=np.float64,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, list(numeric_features)),
            ("categorical", categorical_pipeline, list(categorical_features)),
        ],
        sparse_threshold=0.0,
    )


def logistic_pipeline(
    feature_set: FeatureSet,
    *,
    c: float = 1.0,
    class_weight: str | dict[int, float] | None = None,
    min_frequency: int | float | None = 20,
    random_state: int = RANDOM_SEED,
) -> Pipeline:
    feature_set.validate_pre_rental()
    return Pipeline(
        [
            (
                "preprocess",
                sparse_structured_preprocessor(
                    feature_set.numeric, feature_set.categorical, min_frequency=min_frequency
                ),
            ),
            (
                "model",
                LogisticRegression(
                    C=c,
                    l1_ratio=0.0,
                    class_weight=class_weight,
                    solver="lbfgs",
                    max_iter=1_200,
                    random_state=random_state,
                ),
            ),
        ]
    )


def retrospective_structured_pipeline(
    feature_set: FeatureSet,
    *,
    include_rating: bool,
    c: float = 1.0,
    class_weight: str | dict[int, float] | None = None,
    min_frequency: int | float | None = 20,
    random_state: int = RANDOM_SEED,
) -> Pipeline:
    """Structured logistic model with an explicit outcome-time rating switch.

    The supplied feature set must itself obey the pre-rental contract. Only
    this helper's ``include_rating`` switch may add ``rating_num``.
    """

    feature_set.validate_pre_rental()
    numeric = list(feature_set.numeric)
    if include_rating:
        numeric.append("rating_num")
    return Pipeline(
        [
            (
                "preprocess",
                sparse_structured_preprocessor(
                    numeric, feature_set.categorical, min_frequency=min_frequency
                ),
            ),
            (
                "model",
                LogisticRegression(
                    C=c,
                    l1_ratio=0.0,
                    class_weight=class_weight,
                    solver="lbfgs",
                    max_iter=1_200,
                    random_state=random_state,
                ),
            ),
        ]
    )


def ridge_pipeline(feature_set: FeatureSet, *, alpha: float = 10.0) -> Pipeline:
    feature_set.validate_pre_rental()
    return Pipeline(
        [
            (
                "preprocess",
                sparse_structured_preprocessor(
                    feature_set.numeric, feature_set.categorical, min_frequency=20
                ),
            ),
            ("model", Ridge(alpha=alpha, solver="lsqr")),
        ]
    )


def svm_pipeline(
    feature_set: FeatureSet,
    *,
    c: float = 1.0,
    class_weight: str | dict[int, float] | None = None,
    random_state: int = RANDOM_SEED,
) -> Pipeline:
    feature_set.validate_pre_rental()
    return Pipeline(
        [
            (
                "preprocess",
                sparse_structured_preprocessor(
                    feature_set.numeric, feature_set.categorical, min_frequency=20
                ),
            ),
            (
                "model",
                LinearSVC(
                    C=c,
                    class_weight=class_weight,
                    random_state=random_state,
                    max_iter=5_000,
                    dual="auto",
                ),
            ),
        ]
    )


def hgb_pipeline(
    feature_set: FeatureSet,
    *,
    learning_rate: float = 0.1,
    max_leaf_nodes: int = 31,
    max_iter: int = 120,
    class_weight: str | dict[int, float] | None = "balanced",
    random_state: int = RANDOM_SEED,
) -> Pipeline:
    feature_set.validate_pre_rental()
    categorical_mask = [False] * len(feature_set.numeric) + [True] * len(feature_set.categorical)
    return Pipeline(
        [
            (
                "preprocess",
                dense_ordinal_preprocessor(feature_set.numeric, feature_set.categorical),
            ),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=learning_rate,
                    max_leaf_nodes=max_leaf_nodes,
                    max_iter=max_iter,
                    l2_regularization=1.0,
                    class_weight=class_weight,
                    categorical_features=categorical_mask,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=15,
                    random_state=random_state,
                ),
            ),
        ]
    )


def count_nb_pipeline(*, max_features: int = 30_000, min_df: int = 5) -> Pipeline:
    return Pipeline(
        [
            (
                "vectorize",
                CountVectorizer(
                    max_features=max_features,
                    min_df=min_df,
                    ngram_range=(1, 1),
                    dtype=np.float64,
                ),
            ),
            ("model", MultinomialNB(alpha=1.0)),
        ]
    )


def count_logistic_pipeline(
    *, max_features: int = 30_000, min_df: int = 5, c: float = 1.0
) -> Pipeline:
    return Pipeline(
        [
            (
                "vectorize",
                CountVectorizer(
                    max_features=max_features,
                    min_df=min_df,
                    ngram_range=(1, 1),
                    binary=True,
                    dtype=np.float32,
                ),
            ),
            (
                "model",
                LogisticRegression(
                    C=c,
                    l1_ratio=0.0,
                    max_iter=1_200,
                    tol=1e-3,
                    solver="saga",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def tfidf_logistic_pipeline(
    *,
    max_features: int = 30_000,
    min_df: int = 5,
    ngram_range: tuple[int, int] = (1, 2),
    c: float = 1.0,
) -> Pipeline:
    return Pipeline(
        [
            (
                "vectorize",
                TfidfVectorizer(
                    max_features=max_features,
                    min_df=min_df,
                    ngram_range=ngram_range,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
            (
                "model",
                LogisticRegression(
                    C=c,
                    l1_ratio=0.0,
                    max_iter=1_200,
                    tol=1e-3,
                    solver="saga",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def hybrid_logistic_pipeline(
    feature_set: FeatureSet,
    *,
    include_rating: bool,
    max_features: int = 30_000,
    min_df: int = 5,
    c: float = 1.0,
) -> Pipeline:
    """Sparse structured + current review text retrospective classifier."""

    feature_set.validate_pre_rental()
    numeric = list(feature_set.numeric)
    if include_rating:
        numeric.append("rating_num")
    structured = sparse_structured_preprocessor(numeric, feature_set.categorical, min_frequency=20)
    combined = ColumnTransformer(
        [
            ("structured", structured, numeric + list(feature_set.categorical)),
            (
                "text",
                TfidfVectorizer(
                    max_features=max_features,
                    min_df=min_df,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
                "combined_review_text",
            ),
        ],
        sparse_threshold=1.0,
    )
    return Pipeline(
        [
            ("features", combined),
            (
                "model",
                LogisticRegression(
                    C=c,
                    l1_ratio=0.0,
                    max_iter=1_200,
                    tol=1e-3,
                    solver="saga",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def ensure_sparse(matrix: Any) -> sparse.spmatrix:
    """Small assertion helper used by tests and notebook diagnostics."""

    if not sparse.issparse(matrix):
        raise TypeError("Expected a sparse matrix")
    return matrix


def ordinal_predictions(values: Sequence[float], cutoffs: tuple[float, float] = (0.5, 1.5)) -> np.ndarray:
    """Map continuous ordinal ridge predictions to the fixed three classes."""

    lower, upper = cutoffs
    if not lower < upper:
        raise ValueError("cutoffs must be increasing")
    values_array = np.asarray(values, dtype=float)
    return np.where(values_array < lower, 0, np.where(values_array < upper, 1, 2)).astype(int)
