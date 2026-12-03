"""Cấu hình tập trung và hàm dựng Pipeline theo từng mô hình Titanic."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline

from titanic.features import TitanicDiscretePreprocessor
from titanic.id3 import ID3Classifier
from titanic.naive_bayes import CategoricalNBClassifier

DEFAULT_ID3_MODEL_PATH = Path("models/decision_tree.joblib")
DEFAULT_NB_MODEL_PATH = Path("models/naive_bayes.joblib")

DEFAULT_ID3_METRICS_PATH = Path("reports/decision_tree_metrics.json")
DEFAULT_NB_METRICS_PATH = Path("reports/naive_bayes_metrics.json")

DEFAULT_ID3_SUBMISSION_PATH = Path("reports/submission_decision_tree.csv")
DEFAULT_NB_SUBMISSION_PATH = Path("reports/submission_naive_bayes.csv")

DEFAULT_ID3_PARAM_GRID: dict[str, list[Any]] = {
    "preprocessor__age_bins": [3, 4, 5],
    "preprocessor__fare_bins": [3, 4, 5],
    "classifier__max_depth": [3, 4, 5, 6, None],
    "classifier__min_samples_split": [2, 5, 10, 20],
    "classifier__min_info_gain": [0.0, 0.005, 0.01],
}

DEFAULT_NB_PARAM_GRID: dict[str, list[Any]] = {
    "preprocessor__age_bins": [3, 4, 5],
    "preprocessor__fare_bins": [3, 4, 5],
    "classifier__alpha": [0.1, 0.5, 1.0, 2.0, 5.0],
    "classifier__fit_prior": [True, False],
}


def build_discrete_pipeline(
    classifier: BaseEstimator,
    *,
    age_bins: int = 4,
    fare_bins: int = 4,
) -> Pipeline:
    """Ghép TitanicDiscretePreprocessor với bộ phân loại rời rạc thành một Pipeline."""
    return Pipeline(
        steps=[
            (
                "preprocessor",
                TitanicDiscretePreprocessor(age_bins=age_bins, fare_bins=fare_bins),
            ),
            ("classifier", classifier),
        ]
    )


def build_id3_pipeline(
    age_bins: int = 4,
    fare_bins: int = 4,
    max_depth: int | None = None,
    min_samples_split: int = 2,
    min_info_gain: float = 0.0,
) -> Pipeline:
    """Tạo Pipeline gồm tiền xử lý rời rạc hóa Titanic và bộ phân loại ID3."""
    return build_discrete_pipeline(
        ID3Classifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_info_gain=min_info_gain,
        ),
        age_bins=age_bins,
        fare_bins=fare_bins,
    )


def build_nb_pipeline(
    age_bins: int = 4,
    fare_bins: int = 4,
    alpha: float = 1.0,
    fit_prior: bool = True,
    class_prior: Sequence[float] | None = None,
) -> Pipeline:
    """Tạo Pipeline gồm tiền xử lý rời rạc hóa Titanic và Categorical Naive Bayes."""
    return build_discrete_pipeline(
        CategoricalNBClassifier(
            alpha=alpha,
            fit_prior=fit_prior,
            class_prior=class_prior,
        ),
        age_bins=age_bins,
        fare_bins=fare_bins,
    )


@dataclass(frozen=True)
class ModelSpec:
    """Đặc tả cấu hình mặc định cho một thuật toán Titanic."""

    key: str
    report_key: str
    display_name: str
    model_path: Path
    metrics_path: Path
    submission_path: Path
    param_grid: dict[str, list[Any]]
    build_pipeline: Callable[..., Pipeline]


MODEL_SPECS: dict[str, ModelSpec] = {
    "id3": ModelSpec(
        key="id3",
        report_key="decision_tree_id3",
        display_name="ID3",
        model_path=DEFAULT_ID3_MODEL_PATH,
        metrics_path=DEFAULT_ID3_METRICS_PATH,
        submission_path=DEFAULT_ID3_SUBMISSION_PATH,
        param_grid=DEFAULT_ID3_PARAM_GRID,
        build_pipeline=build_id3_pipeline,
    ),
    "naive_bayes": ModelSpec(
        key="naive_bayes",
        report_key="categorical_nb",
        display_name="Categorical NB",
        model_path=DEFAULT_NB_MODEL_PATH,
        metrics_path=DEFAULT_NB_METRICS_PATH,
        submission_path=DEFAULT_NB_SUBMISSION_PATH,
        param_grid=DEFAULT_NB_PARAM_GRID,
        build_pipeline=build_nb_pipeline,
    ),
}


def get_model_spec(model_key: str) -> ModelSpec:
    """Lấy cấu hình ModelSpec theo tên khóa CLI ('id3' hoặc 'naive_bayes')."""
    if model_key not in MODEL_SPECS:
        valid = ", ".join(sorted(MODEL_SPECS))
        raise ValueError(f"Mô hình không hợp lệ: {model_key!r} (chỉ hỗ trợ: {valid})")
    return MODEL_SPECS[model_key]
