"""Đánh giá chéo (Stratified K-Fold CV) cho mô hình ID3 và baseline DummyClassifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from titanic.data import DEFAULT_DATA_DIR, load_train_data
from titanic.features import TitanicDiscretePreprocessor
from titanic.id3 import ID3Classifier

DEFAULT_N_SPLITS = 5
DEFAULT_RANDOM_STATE = 42
DEFAULT_METRICS_PATH = Path("reports/decision_tree_metrics.json")
METRIC_NAMES: tuple[str, ...] = ("accuracy", "precision", "recall", "f1", "roc_auc")


def create_cv(
    n_splits: int = DEFAULT_N_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> StratifiedKFold:
    """Tạo bộ chia StratifiedKFold cố định random_state để tái lập kết quả."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def build_id3_pipeline(
    age_bins: int = 4,
    fare_bins: int = 4,
    max_depth: int | None = None,
    min_samples_split: int = 2,
    min_info_gain: float = 0.0,
) -> Pipeline:
    """Tạo Pipeline gồm tiền xử lý rời rạc hóa Titanic và bộ phân loại ID3."""
    return Pipeline(
        steps=[
            (
                "preprocessor",
                TitanicDiscretePreprocessor(age_bins=age_bins, fare_bins=fare_bins),
            ),
            (
                "classifier",
                ID3Classifier(
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    min_info_gain=min_info_gain,
                ),
            ),
        ]
    )


def _build_scoring() -> dict[str, Any]:
    """Tạo từ điển metric chuẩn hóa cho cross_validate (tránh cảnh báo zero_division)."""
    return {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
    }


def evaluate_estimator(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold | None = None,
) -> dict[str, Any]:
    """Đánh giá một estimator/pipeline bằng StratifiedKFold trên 5 chỉ số phân loại."""
    cv_splitter = cv if cv is not None else create_cv()
    raw_scores = cross_validate(
        estimator,
        X,
        y,
        cv=cv_splitter,
        scoring=_build_scoring(),
        return_train_score=False,
    )

    metrics: dict[str, dict[str, float]] = {}
    fold_scores: dict[str, list[float]] = {}
    for metric in METRIC_NAMES:
        values = raw_scores[f"test_{metric}"]
        fold_scores[metric] = [float(v) for v in values]
        metrics[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
        }

    return {
        "metrics": metrics,
        "fold_scores": fold_scores,
    }


def evaluate_models(
    X: pd.DataFrame,
    y: pd.Series,
    id3_pipeline: Pipeline | None = None,
    n_splits: int = DEFAULT_N_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Đánh giá mô hình ID3 cùng baseline DummyClassifier(most_frequent) trên cùng CV."""
    cv = create_cv(n_splits=n_splits, random_state=random_state)
    model = id3_pipeline if id3_pipeline is not None else build_id3_pipeline()
    baseline = DummyClassifier(strategy="most_frequent")

    id3_result = evaluate_estimator(model, X, y, cv=cv)
    baseline_result = evaluate_estimator(baseline, X, y, cv=cv)

    report: dict[str, Any] = {
        "cv": {
            "strategy": "StratifiedKFold",
            "n_splits": n_splits,
            "shuffle": True,
            "random_state": random_state,
        },
        "n_samples": len(y),
        "models": {
            "decision_tree_id3": id3_result,
            "baseline_dummy_most_frequent": baseline_result,
        },
    }
    if extra_metadata:
        report.update(extra_metadata)
    return report


def save_metrics_report(
    report: dict[str, Any],
    output_path: str | Path = DEFAULT_METRICS_PATH,
) -> Path:
    """Lưu báo cáo chỉ số đánh giá ra file JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return path


def run_evaluation(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    output_path: str | Path = DEFAULT_METRICS_PATH,
) -> dict[str, Any]:
    """Chạy đánh giá CV mặc định cho ID3 và baseline rồi lưu báo cáo JSON."""
    X, y = load_train_data(data_dir=data_dir)
    report = evaluate_models(X, y)
    save_metrics_report(report, output_path=output_path)
    return report


def main() -> None:
    """Entry point CLI chạy đánh giá cross-validation mặc định."""
    report = run_evaluation()
    id3_acc = report["models"]["decision_tree_id3"]["metrics"]["accuracy"]["mean"]
    dummy_acc = report["models"]["baseline_dummy_most_frequent"]["metrics"]["accuracy"][
        "mean"
    ]
    print(
        f"ID3 CV Accuracy: {id3_acc:.4f} | Dummy Baseline CV Accuracy: {dummy_acc:.4f}"
    )


if __name__ == "__main__":
    main()
