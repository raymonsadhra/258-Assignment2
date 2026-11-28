"""Fast estimator/preprocessor contract tests."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning

from src.modeling import (
    CategoryPriorClassifier,
    FeatureSet,
    HistoricalPriorClassifier,
    MajorityClassifier,
    StratifiedRandomClassifier,
    count_logistic_pipeline,
    count_nb_pipeline,
    dense_ordinal_preprocessor,
    hgb_pipeline,
    hybrid_logistic_pipeline,
    logistic_pipeline,
    ordinal_predictions,
    retrospective_structured_pipeline,
    ridge_pipeline,
    sparse_structured_preprocessor,
    svm_pipeline,
    tfidf_logistic_pipeline,
)


def _toy_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "size_num": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            "age_num": [21.0, 30.0, np.nan, 45.0, 27.0, 33.0],
            "category": ["dress", "dress", "top", "top", None, "dress"],
        }
    )


def _three_class_data() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    y = np.tile(np.array([0, 1, 2]), 20)
    frame = pd.DataFrame(
        {
            "size_num": np.tile([2.0, 6.0, 10.0], 20),
            "age_num": 20.0 + np.arange(len(y)) % 40,
            "all_missing_num": np.nan,
            "category": np.tile(["dress", "top", "gown"], 20),
            "body_type": np.tile(["petite", "athletic", "full bust"], 20),
            "all_missing_category": np.nan,
            "rating_num": np.tile([4.0, 8.0, 10.0], 20),
            "combined_review_text": np.tile(
                ["too small and tight", "perfect fit true size", "too large and loose"],
                20,
            ),
        }
    )
    frame.loc[::11, "age_num"] = np.nan
    query = pd.DataFrame(
        {
            "size_num": [3.0, np.nan, 11.0],
            "age_num": [np.nan, 44.0, 28.0],
            "all_missing_num": np.nan,
            "category": ["unseen category", np.nan, "dress"],
            "body_type": ["unseen body type", np.nan, "petite"],
            "all_missing_category": np.nan,
            "rating_num": [5.0, np.nan, 9.0],
            "combined_review_text": [
                "small tight waist",
                "perfect fit",
                "large loose top",
            ],
        }
    )
    return frame, y, query


def _full_feature_set() -> FeatureSet:
    return FeatureSet(
        "three-class-toy",
        numeric=("size_num", "age_num", "all_missing_num"),
        categorical=("category", "body_type", "all_missing_category"),
    )


def _assert_no_deprecation_or_convergence_warnings(
    caught: list[warnings.WarningMessage],
) -> None:
    forbidden = (DeprecationWarning, FutureWarning, ConvergenceWarning)
    assert not [warning for warning in caught if issubclass(warning.category, forbidden)]


def test_simple_baselines_have_fixed_probability_order() -> None:
    X = _toy_frame()
    y = np.array([0, 1, 1, 1, 2, 1])
    majority = MajorityClassifier().fit(X, y)
    assert majority.predict(X).tolist() == [1] * len(X)
    assert np.allclose(majority.predict_proba(X)[0], [1 / 6, 4 / 6, 1 / 6])
    random_a = StratifiedRandomClassifier(42).fit(X, y).predict(X)
    random_b = StratifiedRandomClassifier(42).fit(X, y).predict(X)
    assert np.array_equal(random_a, random_b)


def test_category_prior_falls_back_for_unknown_category() -> None:
    X = _toy_frame()
    y = np.array([0, 1, 1, 1, 2, 1])
    model = CategoryPriorClassifier(alpha=2).fit(X, y)
    probabilities = model.predict_proba(pd.DataFrame({"category": ["new-category"]}))
    assert probabilities.shape == (1, 3)
    assert np.allclose(probabilities.sum(axis=1), 1)
    assert np.allclose(probabilities[0], [1 / 6, 4 / 6, 1 / 6])


def test_sparse_preprocessor_handles_unknown_and_missing_categories() -> None:
    train = _toy_frame()
    preprocessor = sparse_structured_preprocessor(
        ["size_num", "age_num"], ["category"], min_frequency=None
    )
    transformed_train = preprocessor.fit_transform(train)
    transformed_test = preprocessor.transform(
        pd.DataFrame({"size_num": [5.0], "age_num": [np.nan], "category": ["unseen"]})
    )
    assert sparse.issparse(transformed_train)
    assert sparse.issparse(transformed_test)
    assert transformed_test.shape[1] == transformed_train.shape[1]
    assert np.isfinite(transformed_test.data).all()


def test_sparse_preprocessor_handles_pandas_nullable_string_missing_value() -> None:
    train = _toy_frame().copy()
    train["category"] = train["category"].astype("string")
    assert train["category"].isna().any()
    preprocessor = sparse_structured_preprocessor(
        ["size_num", "age_num"], ["category"], min_frequency=None
    )
    transformed = preprocessor.fit_transform(train)
    assert sparse.issparse(transformed)
    assert np.isfinite(transformed.data).all()


def test_logistic_pipeline_prediction_shapes_and_classes() -> None:
    X = pd.concat([_toy_frame()] * 4, ignore_index=True)
    y = np.tile(np.array([0, 1, 1, 1, 2, 1]), 4)
    feature_set = FeatureSet(
        "toy", numeric=("size_num", "age_num"), categorical=("category",)
    )
    model = logistic_pipeline(feature_set, c=1.0, min_frequency=None).fit(X, y)
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    assert predictions.shape == y.shape
    assert probabilities.shape == (len(y), 3)
    assert model.named_steps["model"].classes_.tolist() == [0, 1, 2]
    assert np.allclose(probabilities.sum(axis=1), 1)


def test_historical_prior_is_finite_and_normalized() -> None:
    X = pd.DataFrame(
        {
            "hist_user_prob_small": [1 / 3, 0.7],
            "hist_user_prob_fit": [1 / 3, 0.2],
            "hist_user_prob_large": [1 / 3, 0.1],
            "hist_item_prob_small": [1 / 3, 0.1],
            "hist_item_prob_fit": [1 / 3, 0.3],
            "hist_item_prob_large": [1 / 3, 0.6],
            "hist_user_count": [0, 5],
            "hist_item_count": [0, 10],
        }
    )
    model = HistoricalPriorClassifier().fit(X, np.array([0, 1, 1, 2]))
    proba = model.predict_proba(X)
    assert proba.shape == (2, 3)
    assert np.isfinite(proba).all()
    assert np.allclose(proba.sum(axis=1), 1)


def test_ordinal_cutoffs() -> None:
    assert ordinal_predictions([-1, 0.5, 1.49, 1.5, 3]).tolist() == [0, 1, 1, 2, 2]


def test_fixed_class_order_includes_a_class_absent_from_baseline_training() -> None:
    X = _toy_frame().iloc[:3]
    model = MajorityClassifier().fit(X, np.array([0, 1, 1]))

    assert model.classes_.tolist() == [0, 1, 2]
    assert model.predict_proba(X).shape == (3, 3)
    assert np.allclose(model.predict_proba(X)[0], [1 / 3, 2 / 3, 0.0])


@pytest.mark.parametrize("bad_y", [[], [0, 3], [0, 0.5, 1]])
def test_baselines_reject_empty_or_out_of_contract_labels(bad_y: list[float]) -> None:
    with pytest.raises(ValueError, match="y |labels"):
        MajorityClassifier().fit(pd.DataFrame(index=range(len(bad_y))), bad_y)


def test_sparse_and_dense_preprocessors_preserve_empty_columns_and_formats() -> None:
    train, _, query = _three_class_data()
    feature_set = _full_feature_set()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sparse_preprocessor = sparse_structured_preprocessor(
            feature_set.numeric, feature_set.categorical, min_frequency=None
        ).fit(train)
        sparse_train = sparse_preprocessor.transform(train)
        sparse_query = sparse_preprocessor.transform(query)
        dense_preprocessor = dense_ordinal_preprocessor(
            feature_set.numeric, feature_set.categorical
        ).fit(train)
        dense_train = dense_preprocessor.transform(train)
        dense_query = dense_preprocessor.transform(query)

    assert sparse.isspmatrix_csr(sparse_train)
    assert sparse.isspmatrix_csr(sparse_query)
    assert sparse_train.dtype == np.float32
    assert sparse_query.shape[1] == sparse_train.shape[1]
    assert np.isfinite(sparse_query.data).all()
    assert isinstance(dense_train, np.ndarray)
    assert isinstance(dense_query, np.ndarray)
    assert dense_train.shape[1] == len(feature_set.all_columns)
    assert dense_query.shape == (len(query), len(feature_set.all_columns))
    assert np.isfinite(dense_query).all()
    assert (dense_query == -1).any()  # unknown categories use the explicit sentinel
    assert not [warning for warning in caught if "Skipping features" in str(warning.message)]

    # The sparse contract also holds for a numeric-only ablation.
    numeric_only = sparse_structured_preprocessor(
        ["size_num", "all_missing_num"], [], min_frequency=None
    ).fit_transform(train)
    assert sparse.isspmatrix_csr(numeric_only)
    assert numeric_only.shape == (len(train), 2)


@pytest.mark.parametrize(
    ("name", "factory"),
    [
        ("ridge", lambda features: ridge_pipeline(features, alpha=1.0)),
        (
            "logistic",
            lambda features: logistic_pipeline(features, c=1.0, min_frequency=None),
        ),
        ("svm", lambda features: svm_pipeline(features, c=1.0)),
        ("hgb", lambda features: hgb_pipeline(features, max_iter=8)),
    ],
)
def test_all_structured_pipelines_fit_predict_unknowns_without_deprecations(
    name: str, factory: object
) -> None:
    train, y, query = _three_class_data()
    model = factory(_full_feature_set())  # type: ignore[operator]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(train, y)
        predictions = model.predict(query)

    assert predictions.shape == (len(query),)
    assert np.isfinite(predictions).all()
    transformed = model.named_steps["preprocess"].transform(query)
    if name == "hgb":
        assert isinstance(transformed, np.ndarray)
    else:
        assert sparse.isspmatrix_csr(transformed)
    if name == "ridge":
        assert set(ordinal_predictions(predictions)).issubset({0, 1, 2})
    else:
        assert model.named_steps["model"].classes_.tolist() == [0, 1, 2]
        assert set(predictions).issubset({0, 1, 2})
    _assert_no_deprecation_or_convergence_warnings(caught)


@pytest.mark.parametrize(
    ("name", "factory"),
    [
        ("count_nb", lambda: count_nb_pipeline(min_df=1)),
        ("count_logistic", lambda: count_logistic_pipeline(min_df=1)),
        ("tfidf_logistic", lambda: tfidf_logistic_pipeline(min_df=1)),
    ],
)
def test_all_text_pipelines_remain_sparse_and_keep_class_order(
    name: str, factory: object
) -> None:
    train, y, query = _three_class_data()
    train_text = train["combined_review_text"].tolist()
    query_text = query["combined_review_text"].tolist()
    model = factory()  # type: ignore[operator]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(train_text, y)
        predictions = model.predict(query_text)
        probabilities = model.predict_proba(query_text)

    matrix = model.named_steps["vectorize"].transform(query_text)
    assert sparse.isspmatrix_csr(matrix), name
    assert predictions.shape == (len(query),)
    assert probabilities.shape == (len(query), 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert model.named_steps["model"].classes_.tolist() == [0, 1, 2]
    _assert_no_deprecation_or_convergence_warnings(caught)


@pytest.mark.parametrize("include_rating", [False, True])
def test_retrospective_structured_pipeline_has_explicit_rating_switch(
    include_rating: bool,
) -> None:
    train, y, query = _three_class_data()
    model = retrospective_structured_pipeline(
        _full_feature_set(),
        include_rating=include_rating,
        c=1.0,
        class_weight="balanced",
        min_frequency=None,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(train, y)
        predictions = model.predict(query)

    transformed = model.named_steps["preprocess"].transform(query)
    feature_names = model.named_steps["preprocess"].get_feature_names_out().tolist()
    assert sparse.isspmatrix_csr(transformed)
    assert ("numeric__rating_num" in feature_names) is include_rating
    assert predictions.shape == (len(query),)
    assert model.named_steps["model"].classes_.tolist() == [0, 1, 2]
    _assert_no_deprecation_or_convergence_warnings(caught)


@pytest.mark.parametrize("include_rating", [False, True])
def test_hybrid_pipeline_is_sparse_handles_unknowns_and_keeps_class_order(
    include_rating: bool,
) -> None:
    train, y, query = _three_class_data()
    model = hybrid_logistic_pipeline(
        _full_feature_set(), include_rating=include_rating, min_df=1, c=1.0
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(train, y)
        predictions = model.predict(query)
        probabilities = model.predict_proba(query)

    transformed = model.named_steps["features"].transform(query)
    feature_names = model.named_steps["features"].get_feature_names_out().tolist()
    rating_is_present = any(name.endswith("numeric__rating_num") for name in feature_names)
    assert sparse.isspmatrix_csr(transformed)
    assert rating_is_present is include_rating
    assert predictions.shape == (len(query),)
    assert probabilities.shape == (len(query), 3)
    assert model.named_steps["model"].classes_.tolist() == [0, 1, 2]
    _assert_no_deprecation_or_convergence_warnings(caught)


@pytest.mark.parametrize(
    "factory",
    [
        lambda features: retrospective_structured_pipeline(
            features, include_rating=True, min_frequency=None
        ),
        lambda features: hybrid_logistic_pipeline(features, include_rating=True, min_df=1),
    ],
)
def test_retrospective_helpers_bypass_denylist_only_for_explicit_rating_switch(
    factory: object,
) -> None:
    invalid = FeatureSet("invalid", numeric=("size_num", "rating_num"), categorical=())
    with pytest.raises(ValueError, match="rating_num"):
        factory(invalid)  # type: ignore[operator]
