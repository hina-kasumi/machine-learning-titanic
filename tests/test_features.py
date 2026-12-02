"""Unit tests for titanic.features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from titanic.data import load_test_data, load_train_data
from titanic.features import OUTPUT_FEATURES, TitanicDiscretePreprocessor, extract_title


def _make_df(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_extract_title_normalizes_and_groups_rare() -> None:
    names = pd.Series(
        [
            "Braund, Mr. Owen Harris",
            "Aubart, Mme. Leontine Pauline",
            "Sagesser, Mlle. Emma",
            "Reynaldo, Ms. Encarnacion",
            "Master, Master. Billy",
            "Minahan, Dr. William Edward",
            "Name Without Comma",
        ]
    )
    titles = extract_title(names)
    assert titles.tolist() == ["Mr", "Mrs", "Miss", "Miss", "Master", "Rare", "Rare"]


def test_preprocessor_requires_fit_before_transform() -> None:
    preprocessor = TitanicDiscretePreprocessor()
    df = _make_df(
        [
            {
                "Pclass": 3,
                "Name": "Braund, Mr. Owen Harris",
                "Sex": "male",
                "Age": 22.0,
                "SibSp": 1,
                "Parch": 0,
                "Ticket": "A/5",
                "Fare": 7.25,
                "Cabin": None,
                "Embarked": "S",
            }
        ]
    )
    with pytest.raises(NotFittedError):
        preprocessor.transform(df)


def test_preprocessor_feature_engineering_values() -> None:
    train_df = _make_df(
        [
            {
                "Pclass": 1,
                "Name": "A, Mr. Alpha",
                "Sex": "male",
                "Age": 20.0,
                "SibSp": 0,
                "Parch": 0,
                "Ticket": "1",
                "Fare": 10.0,
                "Cabin": "C85",
                "Embarked": "C",
            },
            {
                "Pclass": 2,
                "Name": "B, Mrs. Beta",
                "Sex": "female",
                "Age": 30.0,
                "SibSp": 1,
                "Parch": 1,
                "Ticket": "2",
                "Fare": 30.0,
                "Cabin": None,
                "Embarked": "C",
            },
            {
                "Pclass": 3,
                "Name": "C, Master. Gamma",
                "Sex": "male",
                "Age": 5.0,
                "SibSp": 3,
                "Parch": 2,
                "Ticket": "3",
                "Fare": 50.0,
                "Cabin": "",
                "Embarked": "S",
            },
        ]
    )
    preprocessor = TitanicDiscretePreprocessor(age_bins=3, fare_bins=3)
    out = preprocessor.fit_transform(train_df)

    assert list(out.columns) == list(OUTPUT_FEATURES)
    assert out["FamilyGroup"].tolist() == ["Alone", "Small", "Large"]
    assert out["IsAlone"].tolist() == ["1", "0", "0"]
    assert out["HasCabin"].tolist() == ["1", "0", "0"]
    assert out["Deck"].tolist() == ["C", "Unknown", "Unknown"]
    assert out.isna().sum().sum() == 0
    assert list(preprocessor.get_feature_names_out()) == list(OUTPUT_FEATURES)


def test_preprocessor_prevents_data_leakage_from_val_or_test() -> None:
    train_df = _make_df(
        [
            {
                "Pclass": 1,
                "Name": "Train, Mr. One",
                "Sex": "male",
                "Age": 40.0,
                "SibSp": 0,
                "Parch": 0,
                "Ticket": "1",
                "Fare": 100.0,
                "Cabin": "C10",
                "Embarked": "C",
            },
            {
                "Pclass": 1,
                "Name": "Train, Mr. Two",
                "Sex": "male",
                "Age": 50.0,
                "SibSp": 0,
                "Parch": 0,
                "Ticket": "2",
                "Fare": 200.0,
                "Cabin": "C20",
                "Embarked": "C",
            },
            {
                "Pclass": 3,
                "Name": "Train, Miss. Three",
                "Sex": "female",
                "Age": 18.0,
                "SibSp": 0,
                "Parch": 0,
                "Ticket": "3",
                "Fare": 8.0,
                "Cabin": None,
                "Embarked": "Q",
            },
        ]
    )
    val_df = _make_df(
        [
            {
                "Pclass": 1,
                "Name": "Val, Mr. Missing",
                "Sex": "male",
                "Age": np.nan,
                "SibSp": 0,
                "Parch": 0,
                "Ticket": "4",
                "Fare": np.nan,
                "Cabin": None,
                "Embarked": None,
            },
            {
                "Pclass": 3,
                "Name": "Val, Miss. Outlier",
                "Sex": "female",
                "Age": 99.0,
                "SibSp": 0,
                "Parch": 0,
                "Ticket": "5",
                "Fare": 9999.0,
                "Cabin": None,
                "Embarked": "S",
            },
        ]
    )

    preprocessor = TitanicDiscretePreprocessor(age_bins=2, fare_bins=2)
    preprocessor.fit(train_df)

    batch_out = preprocessor.transform(val_df)
    row0_out = preprocessor.transform(val_df.iloc[[0]])
    row1_out = preprocessor.transform(val_df.iloc[[1]])

    # Biến đổi theo lô hay từng dòng đều cho kết quả giống hệt (không dùng thống kê từ val_df)
    pd.testing.assert_frame_equal(batch_out.iloc[[0]], row0_out)
    pd.testing.assert_frame_equal(batch_out.iloc[[1]], row1_out)

    # Embarked thiếu được điền theo mode của train_df ("C"), không theo val_df ("S")
    assert batch_out.loc[0, "Embarked"] == "C"
    # Giá trị cực lớn ở val vẫn được gán bin hợp lệ, không NaN
    assert batch_out.isna().sum().sum() == 0
    assert "Unknown" not in batch_out.loc[1, "AgeBand"]
    assert "Unknown" not in batch_out.loc[1, "FareBand"]


def test_preprocessor_clone_and_real_data() -> None:
    original = TitanicDiscretePreprocessor(age_bins=4, fare_bins=4)
    cloned = clone(original)
    assert cloned.age_bins == 4
    assert cloned.fare_bins == 4

    x_train, _ = load_train_data(Path("data"))
    x_test, _ = load_test_data(Path("data"))

    x_train_discrete = original.fit_transform(x_train)
    x_test_discrete = original.transform(x_test)

    assert x_train_discrete.shape == (891, len(OUTPUT_FEATURES))
    assert x_test_discrete.shape == (418, len(OUTPUT_FEATURES))
    assert x_train_discrete.isna().sum().sum() == 0
    assert x_test_discrete.isna().sum().sum() == 0
