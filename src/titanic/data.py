"""Đọc và kiểm tra tính hợp lệ của dữ liệu Titanic."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

DEFAULT_DATA_DIR = Path("data")
ID_COLUMN = "PassengerId"
TARGET_COLUMN = "Survived"
REQUIRED_FEATURE_COLUMNS: tuple[str, ...] = (
    "Pclass",
    "Name",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Ticket",
    "Fare",
    "Cabin",
    "Embarked",
)


def load_dataset(
    csv_path: str | Path,
    required_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Đọc file CSV và kiểm tra các cột bắt buộc."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {path}")

    df = pd.read_csv(path)
    if required_columns is not None:
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Thiếu cột bắt buộc trong {path}: {missing}")
    return df


def load_train_data(
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> tuple[pd.DataFrame, pd.Series]:
    """Đọc tập train và tách đặc trưng X, nhãn Survived y."""
    train_path = Path(data_dir) / "train.csv"
    df = load_dataset(
        train_path,
        required_columns=(*REQUIRED_FEATURE_COLUMNS, TARGET_COLUMN),
    )
    features = df.drop(columns=[col for col in (ID_COLUMN, TARGET_COLUMN) if col in df.columns])
    target = df[TARGET_COLUMN].astype(int)
    return features, target


def load_test_data(
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> tuple[pd.DataFrame, pd.Series]:
    """Đọc tập test và tách đặc trưng X cùng chuỗi PassengerId."""
    test_path = Path(data_dir) / "test.csv"
    df = load_dataset(
        test_path,
        required_columns=(ID_COLUMN, *REQUIRED_FEATURE_COLUMNS),
    )
    passenger_ids = df[ID_COLUMN].astype(int)
    features = df.drop(columns=[ID_COLUMN])
    return features, passenger_ids
