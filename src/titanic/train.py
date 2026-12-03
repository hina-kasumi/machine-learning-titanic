"""Huấn luyện và tinh chỉnh siêu tham số cho Pipeline Decision Tree ID3 và Categorical Naive Bayes."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from titanic.data import DEFAULT_DATA_DIR, load_train_data
from titanic.evaluate import (
    DEFAULT_METRICS_PATH,
    DEFAULT_N_SPLITS,
    DEFAULT_NB_METRICS_PATH,
    DEFAULT_RANDOM_STATE,
    build_id3_pipeline,
    build_nb_pipeline,
    create_cv,
    evaluate_models,
    save_metrics_report,
)

DEFAULT_MODEL_PATH = Path("models/decision_tree.joblib")
DEFAULT_NB_MODEL_PATH = Path("models/naive_bayes.joblib")

DEFAULT_PARAM_GRID: dict[str, list[Any]] = {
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


def _run_grid_search(
    estimator: Pipeline,
    param_grid: dict[str, list[Any]],
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int,
    random_state: int,
    n_jobs: int,
) -> tuple[Pipeline, dict[str, Any]]:
    """Chạy GridSearchCV trên StratifiedKFold và trả về pipeline tốt nhất cùng metadata tuning."""
    cv = create_cv(n_splits=n_splits, random_state=random_state)
    grid_search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
        refit=True,
        n_jobs=n_jobs,
    )
    grid_search.fit(X, y)

    best_pipeline: Pipeline = grid_search.best_estimator_
    tuning_metadata = {
        "method": "GridSearchCV",
        "scoring": "accuracy",
        "n_candidates": len(grid_search.cv_results_["params"]),
        "best_cv_accuracy": float(grid_search.best_score_),
        "best_params": dict(grid_search.best_params_),
    }
    return best_pipeline, tuning_metadata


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
    best_pipeline, tuning_metadata = _run_grid_search(
        estimator=build_id3_pipeline(),
        param_grid=grid,
        X=X,
        y=y,
        n_splits=n_splits,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    classifier = best_pipeline.named_steps["classifier"]
    best_params = tuning_metadata["best_params"]

    # Tạo lại pipeline cấu hình tốt nhất (chưa fit) để evaluate_models tự fit trên từng CV fold
    eval_pipeline = build_id3_pipeline(
        age_bins=int(best_params.get("preprocessor__age_bins", 4)),
        fare_bins=int(best_params.get("preprocessor__fare_bins", 4)),
        max_depth=best_params.get("classifier__max_depth"),
        min_samples_split=int(best_params.get("classifier__min_samples_split", 2)),
        min_info_gain=float(best_params.get("classifier__min_info_gain", 0.0)),
    )

    extra_metadata = {
        "tuning": tuning_metadata,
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
        include_id3=True,
        include_nb=False,
    )
    return best_pipeline, report


def train_and_tune_nb(
    X: pd.DataFrame,
    y: pd.Series,
    param_grid: dict[str, list[Any]] | None = None,
    n_splits: int = DEFAULT_N_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = -1,
    *,
    include_id3_comparison: bool = True,
    id3_pipeline: Pipeline | None = None,
) -> tuple[Pipeline, dict[str, Any]]:
    """Chạy GridSearchCV trên StratifiedKFold cho Categorical Naive Bayes và so sánh với ID3."""
    grid = param_grid if param_grid is not None else DEFAULT_NB_PARAM_GRID
    best_pipeline, tuning_metadata = _run_grid_search(
        estimator=build_nb_pipeline(),
        param_grid=grid,
        X=X,
        y=y,
        n_splits=n_splits,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    classifier = best_pipeline.named_steps["classifier"]
    best_params = tuning_metadata["best_params"]

    eval_nb_pipeline = build_nb_pipeline(
        age_bins=int(best_params.get("preprocessor__age_bins", 4)),
        fare_bins=int(best_params.get("preprocessor__fare_bins", 4)),
        alpha=float(best_params.get("classifier__alpha", 1.0)),
        fit_prior=bool(best_params.get("classifier__fit_prior", True)),
        class_prior=best_params.get("classifier__class_prior"),
    )

    feature_names = (
        [str(name) for name in classifier.feature_names_in_]
        if hasattr(classifier, "feature_names_in_")
        else [f"feature_{idx}" for idx in range(classifier.n_features_in_)]
    )
    extra_metadata = {
        "tuning": tuning_metadata,
        "model_summary": {
            "n_classes": len(classifier.classes_),
            "n_features": int(classifier.n_features_in_),
            "class_counts": {
                str(cls): int(cnt)
                for cls, cnt in zip(
                    classifier.classes_, classifier.class_count_, strict=True
                )
            },
            "n_categories_per_feature": {
                name: len(cats)
                for name, cats in zip(feature_names, classifier.categories_, strict=True)
            },
        },
    }
    report = evaluate_models(
        X,
        y,
        id3_pipeline=id3_pipeline,
        nb_pipeline=eval_nb_pipeline,
        n_splits=n_splits,
        random_state=random_state,
        extra_metadata=extra_metadata,
        include_id3=include_id3_comparison,
        include_nb=True,
    )
    return best_pipeline, report


def save_model(model: Pipeline, model_path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Lưu Pipeline đã huấn luyện ra file joblib."""
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def _load_unfitted_reference_pipeline(model_path: str | Path | None) -> Pipeline | None:
    """Nạp cấu hình pipeline chưa fit từ model đã lưu để đối chiếu công bằng trên từng CV fold."""
    if model_path is None:
        return None
    path = Path(model_path)
    if not path.is_file():
        return None
    loaded = joblib.load(path)
    return clone(loaded)


def run_training(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    param_grid: dict[str, list[Any]] | None = None,
    n_splits: int = DEFAULT_N_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = -1,
) -> tuple[Pipeline, dict[str, Any]]:
    """Huấn luyện, chọn siêu tham số cho ID3, lưu model và xuất báo cáo đánh giá JSON."""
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


def run_nb_training(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    model_path: str | Path = DEFAULT_NB_MODEL_PATH,
    metrics_path: str | Path = DEFAULT_NB_METRICS_PATH,
    param_grid: dict[str, list[Any]] | None = None,
    n_splits: int = DEFAULT_N_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = -1,
    id3_model_path: str | Path | None = DEFAULT_MODEL_PATH,
) -> tuple[Pipeline, dict[str, Any]]:
    """Huấn luyện, chọn siêu tham số cho Categorical NB, lưu model và báo cáo so sánh JSON."""
    X, y = load_train_data(data_dir=data_dir)
    id3_reference = _load_unfitted_reference_pipeline(id3_model_path)
    best_pipeline, report = train_and_tune_nb(
        X,
        y,
        param_grid=param_grid,
        n_splits=n_splits,
        random_state=random_state,
        n_jobs=n_jobs,
        include_id3_comparison=True,
        id3_pipeline=id3_reference,
    )
    save_model(best_pipeline, model_path=model_path)
    save_metrics_report(report, output_path=metrics_path)
    return best_pipeline, report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Huấn luyện và tinh chỉnh siêu tham số cho mô hình Titanic."
    )
    parser.add_argument(
        "--model",
        choices=("id3", "naive_bayes"),
        default="id3",
        help="Chọn thuật toán huấn luyện (mặc định: id3).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Thư mục chứa train.csv.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Đường dẫn lưu file .joblib.",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=None,
        help="Đường dẫn lưu file báo cáo JSON.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Số luồng song song cho GridSearchCV (mặc định: -1).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point CLI huấn luyện mô hình (ID3 hoặc Categorical NB) và lưu artifact."""
    args = _parse_args(argv)
    if args.model == "naive_bayes":
        model_path = (
            args.model_path if args.model_path is not None else DEFAULT_NB_MODEL_PATH
        )
        metrics_path = (
            args.metrics_path if args.metrics_path is not None else DEFAULT_NB_METRICS_PATH
        )
        _, report = run_nb_training(
            data_dir=args.data_dir,
            model_path=model_path,
            metrics_path=metrics_path,
            n_jobs=args.n_jobs,
        )
        nb_metrics = report["models"]["categorical_nb"]["metrics"]
        id3_metrics = report["models"]["decision_tree_id3"]["metrics"]
        dummy_metrics = report["models"]["baseline_dummy_most_frequent"]["metrics"]
        print(f"Best params: {report['tuning']['best_params']}")
        print(
            f"Categorical NB CV Accuracy: {nb_metrics['accuracy']['mean']:.4f} "
            f"(ROC-AUC: {nb_metrics['roc_auc']['mean']:.4f}) | "
            f"ID3 CV Accuracy: {id3_metrics['accuracy']['mean']:.4f} | "
            f"Dummy CV Accuracy: {dummy_metrics['accuracy']['mean']:.4f}"
        )
        return

    model_path = args.model_path if args.model_path is not None else DEFAULT_MODEL_PATH
    metrics_path = (
        args.metrics_path if args.metrics_path is not None else DEFAULT_METRICS_PATH
    )
    _, report = run_training(
        data_dir=args.data_dir,
        model_path=model_path,
        metrics_path=metrics_path,
        n_jobs=args.n_jobs,
    )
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
