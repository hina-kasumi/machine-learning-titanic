"""Unit tests for titanic.evaluate and titanic.train."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from titanic.data import load_train_data
from titanic.evaluate import (
    METRIC_NAMES,
    build_id3_pipeline,
    build_nb_pipeline,
    create_cv,
    evaluate_models,
    save_metrics_report,
)
from titanic.train import (
    run_nb_training,
    run_training,
    train_and_tune,
    train_and_tune_nb,
)


def _small_titanic_subset(n_rows: int = 80) -> tuple[pd.DataFrame, pd.Series]:
    X, y = load_train_data()
    return X.iloc[:n_rows].copy(), y.iloc[:n_rows].copy()


def test_create_cv_is_deterministic() -> None:
    X, y = _small_titanic_subset(40)
    cv1 = list(create_cv(n_splits=5, random_state=42).split(X, y))
    cv2 = list(create_cv(n_splits=5, random_state=42).split(X, y))
    assert len(cv1) == 5
    for (tr1, va1), (tr2, va2) in zip(cv1, cv2, strict=True):
        assert np.array_equal(tr1, tr2)
        assert np.array_equal(va1, va2)


def test_evaluate_models_returns_all_metrics_and_baseline() -> None:
    X, y = _small_titanic_subset(80)
    pipeline = build_id3_pipeline(max_depth=3, min_samples_split=5)
    report = evaluate_models(X, y, id3_pipeline=pipeline, n_splits=3, random_state=42)

    assert report["cv"]["strategy"] == "StratifiedKFold"
    assert report["cv"]["n_splits"] == 3
    assert report["cv"]["random_state"] == 42
    assert report["n_samples"] == 80

    id3_res = report["models"]["decision_tree_id3"]
    nb_res = report["models"]["categorical_nb"]
    dummy_res = report["models"]["baseline_dummy_most_frequent"]
    for metric in METRIC_NAMES:
        assert metric in id3_res["metrics"]
        assert metric in nb_res["metrics"]
        assert metric in dummy_res["metrics"]
        assert 0.0 <= id3_res["metrics"][metric]["mean"] <= 1.0
        assert 0.0 <= nb_res["metrics"][metric]["mean"] <= 1.0
        assert len(id3_res["fold_scores"][metric]) == 3
        assert len(nb_res["fold_scores"][metric]) == 3

    assert dummy_res["metrics"]["roc_auc"]["mean"] == 0.5


def test_evaluate_models_supports_nb_pipeline_and_filtering() -> None:
    X, y = _small_titanic_subset(80)
    nb_pipeline = build_nb_pipeline(age_bins=3, fare_bins=3, alpha=0.5, fit_prior=True)
    report = evaluate_models(
        X,
        y,
        nb_pipeline=nb_pipeline,
        n_splits=3,
        random_state=42,
        include_id3=False,
        include_nb=True,
    )

    assert "categorical_nb" in report["models"]
    assert "decision_tree_id3" not in report["models"]
    assert "baseline_dummy_most_frequent" in report["models"]
    assert 0.0 <= report["models"]["categorical_nb"]["metrics"]["accuracy"]["mean"] <= 1.0


def test_save_metrics_report_creates_json(tmp_path: Path) -> None:
    X, y = _small_titanic_subset(50)
    report = evaluate_models(X, y, n_splits=3, random_state=42)
    out_file = tmp_path / "nested" / "metrics.json"

    saved_path = save_metrics_report(report, out_file)
    assert saved_path.is_file()
    loaded = json.loads(saved_path.read_text(encoding="utf-8"))
    assert loaded["n_samples"] == 50
    assert "decision_tree_id3" in loaded["models"]


def test_train_and_tune_selects_best_model() -> None:
    X, y = _small_titanic_subset(90)
    small_grid = {
        "preprocessor__age_bins": [3, 4],
        "preprocessor__fare_bins": [3],
        "classifier__max_depth": [2, 4],
        "classifier__min_samples_split": [2, 10],
        "classifier__min_info_gain": [0.0],
    }

    best_model, report = train_and_tune(
        X, y, param_grid=small_grid, n_splits=3, random_state=42, n_jobs=1
    )

    preds = best_model.predict(X.iloc[:10])
    assert set(preds.tolist()).issubset({0, 1})
    assert report["tuning"]["method"] == "GridSearchCV"
    assert report["tuning"]["n_candidates"] == 8
    assert report["model_summary"]["tree_depth"] <= 4
    assert (
        abs(
            report["tuning"]["best_cv_accuracy"]
            - report["models"]["decision_tree_id3"]["metrics"]["accuracy"]["mean"]
        )
        < 1e-12
    )


def test_run_training_persists_model_and_metrics(tmp_path: Path) -> None:
    model_path = tmp_path / "models" / "dt.joblib"
    metrics_path = tmp_path / "reports" / "metrics.json"
    tiny_grid = {
        "preprocessor__age_bins": [4],
        "preprocessor__fare_bins": [4],
        "classifier__max_depth": [3, 5],
        "classifier__min_samples_split": [5],
        "classifier__min_info_gain": [0.0],
    }

    best_model, report = run_training(
        data_dir="data",
        model_path=model_path,
        metrics_path=metrics_path,
        param_grid=tiny_grid,
        n_splits=3,
        random_state=42,
        n_jobs=1,
    )

    assert model_path.is_file()
    assert metrics_path.is_file()

    loaded_model = joblib.load(model_path)
    X, _ = _small_titanic_subset(15)
    assert np.array_equal(loaded_model.predict(X), best_model.predict(X))
    loaded_json = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert loaded_json["n_samples"] == report["n_samples"]


def test_train_and_tune_nb_selects_best_model() -> None:
    X, y = _small_titanic_subset(90)
    small_grid = {
        "preprocessor__age_bins": [3, 4],
        "preprocessor__fare_bins": [3],
        "classifier__alpha": [0.5, 1.0],
        "classifier__fit_prior": [True, False],
    }

    best_model, report = train_and_tune_nb(
        X, y, param_grid=small_grid, n_splits=3, random_state=42, n_jobs=1
    )

    preds = best_model.predict(X.iloc[:10])
    assert set(preds.tolist()).issubset({0, 1})
    assert report["tuning"]["method"] == "GridSearchCV"
    assert report["tuning"]["n_candidates"] == 8
    assert report["model_summary"]["n_classes"] == 2
    assert report["model_summary"]["n_features"] == 10
    assert "categorical_nb" in report["models"]
    assert "decision_tree_id3" in report["models"]
    assert "baseline_dummy_most_frequent" in report["models"]
    assert (
        abs(
            report["tuning"]["best_cv_accuracy"]
            - report["models"]["categorical_nb"]["metrics"]["accuracy"]["mean"]
        )
        < 1e-12
    )


def test_run_nb_training_persists_model_and_metrics(tmp_path: Path) -> None:
    model_path = tmp_path / "models" / "nb.joblib"
    metrics_path = tmp_path / "reports" / "nb_metrics.json"
    tiny_grid = {
        "preprocessor__age_bins": [4],
        "preprocessor__fare_bins": [4],
        "classifier__alpha": [0.5, 1.0],
        "classifier__fit_prior": [True],
    }

    best_model, report = run_nb_training(
        data_dir="data",
        model_path=model_path,
        metrics_path=metrics_path,
        param_grid=tiny_grid,
        n_splits=3,
        random_state=42,
        n_jobs=1,
        id3_model_path=None,
    )

    assert model_path.is_file()
    assert metrics_path.is_file()

    loaded_model = joblib.load(model_path)
    X, _ = _small_titanic_subset(15)
    assert np.array_equal(loaded_model.predict(X), best_model.predict(X))
    loaded_json = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert loaded_json["n_samples"] == report["n_samples"]
    assert "categorical_nb" in loaded_json["models"]
    assert "decision_tree_id3" in loaded_json["models"]
