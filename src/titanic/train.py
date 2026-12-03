"""Huấn luyện và tinh chỉnh siêu tham số cho Pipeline Decision Tree ID3."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from titanic.data import DEFAULT_DATA_DIR, load_train_data
from titanic.evaluate import (
    DEFAULT_METRICS_PATH,
    DEFAULT_N_SPLITS,
    DEFAULT_RANDOM_STATE,
    build_id3_pipeline,
    create_cv,
    evaluate_models,
    save_metrics_report,
)

DEFAULT_MODEL_PATH = Path("models/decision_tree.joblib")
DEFAULT_PARAM_GRID: dict[str, list[Any]] = {
    "preprocessor__age_bins": [3, 4, 5],
    "preprocessor__fare_bins": [3, 4, 5],
    "classifier__max_depth": [3, 4, 5, 6, None],
    "classifier__min_samples_split": [2, 5, 10, 20],
    "classifier__min_info_gain": [0.0, 0.005, 0.01],
}


def train_and_tune(
    X: pd.DataFrame,
    y: pd.Series,
    param_grid: dict[str, list[Any]] | None = None,
    n_splits: int = DEFAULT_N_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = -1,
) -> tuple[Pipeline, dict[str, Any]]:
    """Chạy GridSearchCV trên StratifiedKFold để chọn siêu tham số và huấn luyện ID3."""
    grid = param_grid if param_grid is not None else DEFAULT_PARAM_GRID
    cv = create_cv(n_splits=n_splits, random_state=random_state)

    grid_search = GridSearchCV(
        estimator=build_id3_pipeline(),
        param_grid=grid,
        cv=cv,
        scoring="accuracy",
        refit=True,
        n_jobs=n_jobs,
    )
    grid_search.fit(X, y)

    best_pipeline: Pipeline = grid_search.best_estimator_
    classifier = best_pipeline.named_steps["classifier"]

    # Tạo lại pipeline cấu hình tốt nhất (chưa fit) để evaluate_models tự fit trên từng CV fold
    eval_pipeline = build_id3_pipeline(
        age_bins=int(grid_search.best_params_.get("preprocessor__age_bins", 4)),
        fare_bins=int(grid_search.best_params_.get("preprocessor__fare_bins", 4)),
        max_depth=grid_search.best_params_.get("classifier__max_depth"),
        min_samples_split=int(
            grid_search.best_params_.get("classifier__min_samples_split", 2)
        ),
        min_info_gain=float(
            grid_search.best_params_.get("classifier__min_info_gain", 0.0)
        ),
    )

    extra_metadata = {
        "tuning": {
            "method": "GridSearchCV",
            "scoring": "accuracy",
            "n_candidates": len(grid_search.cv_results_["params"]),
            "best_cv_accuracy": float(grid_search.best_score_),
            "best_params": dict(grid_search.best_params_),
        },
        "model_summary": {
            "tree_depth": classifier.get_depth(),
            "n_leaves": classifier.get_n_leaves(),
        },
    }
    report = evaluate_models(
        X,
        y,
        id3_pipeline=eval_pipeline,
        n_splits=n_splits,
        random_state=random_state,
        extra_metadata=extra_metadata,
    )
    return best_pipeline, report


def save_model(model: Pipeline, model_path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Lưu Pipeline đã huấn luyện ra file joblib."""
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def run_training(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    param_grid: dict[str, list[Any]] | None = None,
    n_splits: int = DEFAULT_N_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = -1,
) -> tuple[Pipeline, dict[str, Any]]:
    """Huấn luyện, chọn siêu tham số, lưu model và xuất báo cáo đánh giá JSON."""
    X, y = load_train_data(data_dir=data_dir)
    best_pipeline, report = train_and_tune(
        X,
        y,
        param_grid=param_grid,
        n_splits=n_splits,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    save_model(best_pipeline, model_path=model_path)
    save_metrics_report(report, output_path=metrics_path)
    return best_pipeline, report


def main() -> None:
    """Entry point CLI huấn luyện mô hình ID3 và lưu artifact."""
    _, report = run_training()
    id3_metrics = report["models"]["decision_tree_id3"]["metrics"]
    dummy_metrics = report["models"]["baseline_dummy_most_frequent"]["metrics"]
    print(f"Best params: {report['tuning']['best_params']}")
    print(
        f"ID3 CV Accuracy: {id3_metrics['accuracy']['mean']:.4f} "
        f"(ROC-AUC: {id3_metrics['roc_auc']['mean']:.4f}) | "
        f"Dummy CV Accuracy: {dummy_metrics['accuracy']['mean']:.4f}"
    )


if __name__ == "__main__":
    main()
