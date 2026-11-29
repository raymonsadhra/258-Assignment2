from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from src.experiments import _hypothesis_findings


def _locked(validation_macro_f1: float, name: str) -> SimpleNamespace:
    return SimpleNamespace(
        model_name=name,
        validation_record={"macro_f1": validation_macro_f1},
    )


def test_hypothesis_summary_selects_models_on_validation_not_test() -> None:
    temporal = pd.DataFrame(
        [
            {"model_id": "M0", "accuracy": 0.75, "macro_f1": 0.29},
            {"model_id": "M4", "accuracy": 0.50, "macro_f1": 0.70},
            {"model_id": "M5", "accuracy": 0.60, "macro_f1": 0.40},
            {
                "model_id": "M6",
                "accuracy": 0.55,
                "macro_f1": 0.45,
                "recall_small": 0.40,
                "recall_large": 0.41,
            },
            {"model_id": "M8", "accuracy": 0.58, "macro_f1": 0.50},
            {"model_id": "M9", "accuracy": 0.52, "macro_f1": 0.55},
        ]
    )
    text = pd.DataFrame(
        [
            {
                "model_id": "PRE_RENTAL_COMPARATOR",
                "model_name": "pre-rental",
                "accuracy": 0.55,
                "macro_f1": 0.45,
            },
            {
                "model_id": "M12",
                "model_name": "validation winner",
                "accuracy": 0.70,
                "macro_f1": 0.60,
            },
            {
                "model_id": "M10",
                "model_name": "test winner",
                "accuracy": 0.80,
                "macro_f1": 0.75,
            },
            {"model_id": "RATING", "model_name": "rating", "accuracy": 0.60, "macro_f1": 0.46},
            {"model_id": "M13", "model_name": "hybrid", "accuracy": 0.62, "macro_f1": 0.48},
            {"model_id": "M13R", "model_name": "hybrid rating", "accuracy": 0.64, "macro_f1": 0.50},
            {"model_id": "M12_MASKED", "model_name": "masked", "accuracy": 0.66, "macro_f1": 0.55},
        ]
    )
    cold_start = pd.DataFrame(
        [
            {
                "group_type": "user_history",
                "model_id": "M8",
                "group": "unseen",
                "macro_f1": 0.40,
                "adequate_support": True,
                "n_samples": 500,
                "minimum_class_count": 40,
            },
            {
                "group_type": "user_history",
                "model_id": "M8",
                "group": "seen_6_plus",
                "macro_f1": 0.50,
                "adequate_support": True,
                "n_samples": 500,
                "minimum_class_count": 40,
            },
            {
                "group_type": "item_history",
                "model_id": "M8",
                "group": "unseen",
                "macro_f1": 0.42,
                "adequate_support": True,
                "n_samples": 500,
                "minimum_class_count": 40,
            },
            {
                "group_type": "item_history",
                "model_id": "M8",
                "group": "seen_6_plus",
                "macro_f1": 0.52,
                "adequate_support": True,
                "n_samples": 500,
                "minimum_class_count": 40,
            },
        ]
    )
    primary_models = {
        "M0": _locked(0.29, "majority"),
        "M4": _locked(0.30, "ordinal"),
        "M5": _locked(0.40, "logistic"),
        "M6": _locked(0.45, "weighted"),
        "M8": _locked(0.50, "personalized"),
        # M9 wins validation even though M4 has the larger test macro F1.
        "M9": _locked(0.60, "nonlinear"),
    }
    text_models = {
        "M12": _locked(0.80, "validation winner"),
        "M10": _locked(0.70, "test winner"),
        "RATING": _locked(0.46, "rating"),
        "M13": _locked(0.48, "hybrid"),
        "M13R": _locked(0.50, "hybrid rating"),
        "M12_MASKED": _locked(0.55, "masked"),
    }

    findings = _hypothesis_findings(
        temporal,
        text,
        cold_start,
        {
            "macro_f1_delta_ci_lower": 0.01,
            "macro_f1_delta_ci_upper": 0.03,
        },
        primary_models,
        text_models,
    )

    assert findings["best_retrospective_model"]["model_id"] == "M12"
    assert (
        findings["H5"][
            "nonlinear_M9_minus_personalized_logistic_M8_validation_macro_f1"
        ]
        == pytest.approx(0.10)
    )
    assert findings["H5"][
        "nonlinear_M9_minus_personalized_logistic_M8_test_macro_f1"
    ] == pytest.approx(0.05)
    assert findings["H3"]["status"] == "supported_for_user_and_item_history"


def test_h3_is_inconclusive_when_cold_start_strata_are_too_small() -> None:
    temporal = pd.DataFrame(
        [
            {"model_id": "M0", "accuracy": 0.75, "macro_f1": 0.29},
            {"model_id": "M4", "accuracy": 0.45, "macro_f1": 0.35},
            {"model_id": "M5", "accuracy": 0.50, "macro_f1": 0.40},
            {
                "model_id": "M6",
                "accuracy": 0.55,
                "macro_f1": 0.45,
                "recall_small": 0.40,
                "recall_large": 0.41,
            },
            {"model_id": "M8", "accuracy": 0.58, "macro_f1": 0.50},
            {"model_id": "M9", "accuracy": 0.52, "macro_f1": 0.46},
        ]
    )
    text = pd.DataFrame(
        [
            {
                "model_id": "PRE_RENTAL_COMPARATOR",
                "model_name": "pre-rental",
                "accuracy": 0.55,
                "macro_f1": 0.45,
            },
            {
                "model_id": "M12",
                "model_name": "text",
                "accuracy": 0.70,
                "macro_f1": 0.60,
            },
            {"model_id": "RATING", "model_name": "rating", "accuracy": 0.60, "macro_f1": 0.46},
            {"model_id": "M13", "model_name": "hybrid", "accuracy": 0.62, "macro_f1": 0.48},
            {"model_id": "M13R", "model_name": "hybrid rating", "accuracy": 0.64, "macro_f1": 0.50},
            {"model_id": "M12_MASKED", "model_name": "masked", "accuracy": 0.66, "macro_f1": 0.55},
        ]
    )
    cold_start = pd.DataFrame(
        [
            {
                "group_type": "user_history",
                "model_id": "M8",
                "group": "unseen",
                "macro_f1": 0.30,
                "adequate_support": True,
                "n_samples": 500,
                "minimum_class_count": 40,
            },
            {
                "group_type": "user_history",
                "model_id": "M8",
                "group": "seen_6_plus",
                "macro_f1": 0.90,
                "adequate_support": False,
                "n_samples": 10,
                "minimum_class_count": 1,
            },
            {
                "group_type": "item_history",
                "model_id": "M8",
                "group": "unseen",
                "macro_f1": 0.30,
                "adequate_support": True,
                "n_samples": 500,
                "minimum_class_count": 40,
            },
            {
                "group_type": "item_history",
                "model_id": "M8",
                "group": "seen_6_plus",
                "macro_f1": 0.50,
                "adequate_support": True,
                "n_samples": 500,
                "minimum_class_count": 40,
            },
        ]
    )
    primary_models = {
        key: _locked(value, key)
        for key, value in {
            "M0": 0.29,
            "M4": 0.35,
            "M5": 0.40,
            "M6": 0.45,
            "M8": 0.50,
            "M9": 0.46,
        }.items()
    }

    findings = _hypothesis_findings(
        temporal,
        text,
        cold_start,
        {
            "macro_f1_delta_ci_lower": -0.01,
            "macro_f1_delta_ci_upper": 0.03,
        },
        primary_models,
        {
            "M12": _locked(0.60, "text"),
            "RATING": _locked(0.46, "rating"),
            "M13": _locked(0.48, "hybrid"),
            "M13R": _locked(0.50, "hybrid rating"),
            "M12_MASKED": _locked(0.55, "masked"),
        },
    )

    assert findings["H3"]["status"] == "inconclusive_or_partial_evidence"
    assert (
        findings["H3"]["user_history_comparison"][
            "comparison_strata_have_adequate_support"
        ]
        is False
    )
