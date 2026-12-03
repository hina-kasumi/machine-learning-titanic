"""Unit tests for titanic.predict."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from titanic.data import load_test_data, load_train_data
from titanic.evaluate import build_id3_pipeline, build_nb_pipeline
from titanic.predict import (
    SUBMISSION_COLUMNS,
    generate_predictions,
    load_model,
    run_prediction,
    validate_submission,
)
from titanic.predict import (
    main as predict_main,
)
from titanic.train import save_model


def _trained_dummy_pipeline(tmp_path: Path) -> Path:
    X_train, y_train = load_train_data()
    pipeline = build_id3_pipeline(max_depth=3, min_samples_split=5)
    pipeline.fit(X_train.iloc[:120], y_train.iloc[:120])
    return save_model(pipeline, tmp_path / "model.joblib")


def test_load_model_raises_when_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")


def test_generate_predictions_and_validate(tmp_path: Path) -> None:
    model_path = _trained_dummy_pipeline(tmp_path)
    model = load_model(model_path)
    X_test, passenger_ids = load_test_data()

    submission = generate_predictions(model, X_test, passenger_ids)
    assert list(submission.columns) == list(SUBMISSION_COLUMNS)
    assert len(submission) == 418
    validate_submission(submission, reference_path="data/gender_submission.csv")


def test_validate_submission_rejects_bad_data() -> None:
    bad_cols = pd.DataFrame({"Id": [1, 2], "Survived": [0, 1]})
    with pytest.raises(ValueError, match="cấu trúc cột"):
        validate_submission(bad_cols)

    bad_vals = pd.DataFrame({"PassengerId": [1, 2], "Survived": [0, 2]})
    with pytest.raises(ValueError, match="ngoài"):
        validate_submission(bad_vals)


def test_run_prediction_creates_valid_csv(tmp_path: Path) -> None:
    model_path = _trained_dummy_pipeline(tmp_path)
    output_csv = tmp_path / "reports" / "submission.csv"

    submission = run_prediction(
        data_dir="data",
        model_path=model_path,
        output_path=output_csv,
    )

    assert output_csv.is_file()
    written = pd.read_csv(output_csv)
    assert list(written.columns) == ["PassengerId", "Survived"]
    assert len(written) == 418
    assert written.equals(submission)


def test_run_prediction_with_nb_pipeline_and_cli(tmp_path: Path) -> None:
    X_train, y_train = load_train_data()
    nb_pipeline = build_nb_pipeline(age_bins=4, fare_bins=4, alpha=1.0)
    nb_pipeline.fit(X_train.iloc[:120], y_train.iloc[:120])
    model_path = save_model(nb_pipeline, tmp_path / "nb.joblib")
    output_csv = tmp_path / "reports" / "submission_naive_bayes.csv"

    predict_main(
        [
            "--model",
            "naive_bayes",
            "--data-dir",
            "data",
            "--model-path",
            str(model_path),
            "--output",
            str(output_csv),
        ]
    )

    assert output_csv.is_file()
    written = pd.read_csv(output_csv)
    validate_submission(written, reference_path="data/gender_submission.csv")
