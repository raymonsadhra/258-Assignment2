"""Central configuration and feature-availability contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "renttherunway_final_data.json.gz"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
METRICS_DIR = ARTIFACT_DIR / "metrics"
FIGURES_DIR = ARTIFACT_DIR / "figures"
CACHE_DIR = ARTIFACT_DIR / "cache"

OFFICIAL_DATA_URL = (
    "https://mcauleylab.ucsd.edu/public_datasets/data/renttherunway/"
    "renttherunway_final_data.json.gz"
)
EXPECTED_DATA_SHA256 = (
    "c24b32298c8732521fa19fcd216401f609f170bbfccf3359c038f803c711c7ae"
)

RANDOM_SEED = 42
LABEL_MAP = {"small": 0, "fit": 1, "large": 2}
CLASS_LABELS = [0, 1, 2]
LABEL_NAMES = ["small", "fit", "large"]

POST_RENTAL_FIELDS = frozenset(
    {
        "fit",
        "target",
        "rating",
        "review_text",
        "review_summary",
        "review_date",
        "review_text_normalized",
        "review_summary_normalized",
        "combined_review_text",
        "review_word_count",
    }
)

# Identifiers are used only to build leakage-safe history and diagnostic groups.
# Raw IDs are deliberately excluded from estimator matrices.
IDENTIFIER_FIELDS = frozenset({"user_id", "item_id", "_source_row", "_record_signature"})

NUMERIC_BASE_FEATURES = [
    "size_num",
    "age_num",
    "height_inches",
    "weight_lbs",
    "bust_band",
    "bust_cup_index",
    "bmi",
    "height_missing",
    "weight_missing",
    "bust_missing",
    "age_missing",
]
CATEGORICAL_BASE_FEATURES = ["category", "rented_for", "body_type"]
CLOTHING_NUMERIC_FEATURES = ["size_num"]
CLOTHING_CATEGORICAL_FEATURES = ["category", "rented_for"]
CUSTOMER_NUMERIC_FEATURES = [
    "age_num",
    "height_inches",
    "weight_lbs",
    "bust_band",
    "bust_cup_index",
    "bmi",
    "height_missing",
    "weight_missing",
    "bust_missing",
    "age_missing",
]
CUSTOMER_CATEGORICAL_FEATURES = ["body_type"]

HISTORY_FEATURES = [
    "hist_user_count",
    "hist_item_count",
    "hist_user_prob_small",
    "hist_user_prob_fit",
    "hist_user_prob_large",
    "hist_item_prob_small",
    "hist_item_prob_fit",
    "hist_item_prob_large",
    "hist_user_mean_size",
    "hist_item_mean_size",
    "hist_user_category_count",
    "hist_user_category_mean_size",
    "size_minus_user_mean",
    "size_minus_item_mean",
    "size_minus_user_category_mean",
    "user_history_missing",
    "item_history_missing",
    "user_category_history_missing",
]


@dataclass(frozen=True)
class RunConfig:
    """Discoverable compute and model-selection settings for one run."""

    mode: str = "full"
    seed: int = RANDOM_SEED
    smoke_rows: int = 15_000
    temporal_train_fraction: float = 0.70
    temporal_validation_fraction: float = 0.15
    random_train_fraction: float = 0.80
    random_validation_fraction: float = 0.10
    history_alpha_grid: tuple[float, ...] = (2.0, 10.0, 30.0)
    logistic_c_grid: tuple[float, ...] = (0.1, 1.0, 10.0)
    ridge_alpha_grid: tuple[float, ...] = (1.0, 10.0, 100.0)
    svm_c_grid: tuple[float, ...] = (0.1, 1.0)
    hgb_learning_rate_grid: tuple[float, ...] = (0.05, 0.1)
    hgb_max_leaf_nodes_grid: tuple[int, ...] = (15, 31)
    hgb_max_iter: int = 120
    text_max_features: int = 30_000
    text_min_df: int = 5
    bootstrap_replicates: int = 500
    n_jobs: int = -1
    force: bool = False

    def __post_init__(self) -> None:
        if self.mode not in {"smoke", "full"}:
            raise ValueError("mode must be 'smoke' or 'full'")

    @property
    def is_smoke(self) -> bool:
        return self.mode == "smoke"

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        # JSON has no tuples; lists make manifests portable and explicit.
        for key, value in list(result.items()):
            if isinstance(value, tuple):
                result[key] = list(value)
        return result

