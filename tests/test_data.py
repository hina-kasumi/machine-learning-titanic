"""Unit tests for titanic.data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from titanic.data import (
    ID_COLUMN,
    REQUIRED_FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_dataset,
    load_test_data,
    load_train_data,
)


def _sample_row(*, include_id: bool = True, include_target: bool = True) -> dict[str, object]:
    row: dict[str, object] = {
        "Pclass": 3,
        "Name": "Braund, Mr. Owen Harris",
        "Sex": "male",
        "Age": 22.0,
        "SibSp": 1,
        "Parch": 0,
        "Ticket": "A/5 21171",
        "Fare": 7.25,
        "Cabin": None,
        "Embarked": "S",
    }
    if include_id:
        row[ID_COLUMN] = 1
    if include_target:
        row[TARGET_COLUMN] = 0
    return row


def test_load_dataset_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv")


def test_load_dataset_missing_required_columns_raises(tmp_path: Path) -> None:
    csv_path = tmp_path / "bad.csv"
    pd.DataFrame([{"Pclass": 1}]).to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="Thiếu cột bắt buộc"):
        load_dataset(csv_path, required_columns=("Pclass", "Sex"))


def test_load_train_data_splits_features_and_target(tmp_path: Path) -> None:
    train_df = pd.DataFrame([_sample_row(), _sample_row()])
    train_df.loc[1, TARGET_COLUMN] = 1
    train_df.to_csv(tmp_path / "train.csv", index=False)

    x_train, y_train = load_train_data(tmp_path)

    assert list(x_train.columns) == list(REQUIRED_FEATURE_COLUMNS)
    assert ID_COLUMN not in x_train.columns
    assert TARGET_COLUMN not in x_train.columns
    assert y_train.tolist() == [0, 1]


def test_load_test_data_splits_features_and_ids(tmp_path: Path) -> None:
    test_df = pd.DataFrame(
        [
            _sample_row(include_target=False),
            {**_sample_row(include_target=False), ID_COLUMN: 892},
        ]
    )
    test_df.to_csv(tmp_path / "test.csv", index=False)

    x_test, passenger_ids = load_test_data(tmp_path)

    assert list(x_test.columns) == list(REQUIRED_FEATURE_COLUMNS)
    assert ID_COLUMN not in x_test.columns
    assert passenger_ids.tolist() == [1, 892]


def test_load_real_titanic_data() -> None:
    x_train, y_train = load_train_data(Path("data"))
    x_test, passenger_ids = load_test_data(Path("data"))

    assert x_train.shape == (891, len(REQUIRED_FEATURE_COLUMNS))
    assert y_train.shape == (891,)
    assert x_test.shape == (418, len(REQUIRED_FEATURE_COLUMNS))
    assert passenger_ids.shape == (418,)
