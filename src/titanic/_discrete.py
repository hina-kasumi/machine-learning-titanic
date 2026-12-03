"""Các hàm nội bộ dùng chung để kiểm tra và chuẩn hóa dữ liệu rời rạc."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

FeatureMatrix = pd.DataFrame | np.ndarray | Sequence[Sequence[Any]]
TargetVector = Sequence[Any] | np.ndarray | pd.Series


def is_missing(value: Any) -> bool:
    """Kiểm tra giá trị vô hướng có bị thiếu (None, NaN, pd.NA, pd.NaT) hay không."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, (float, np.floating)):
        return math.isnan(float(value))
    return False


def normalize_scalar(value: Any) -> Any:
    """Chuẩn hóa giá trị thiếu về None để dùng làm khóa dictionary an toàn."""
    return None if is_missing(value) else value


def to_1d_list(values: TargetVector, *, normalize_missing: bool = False) -> list[Any]:
    """Chuyển đầu vào 1 chiều thành danh sách Python."""
    if isinstance(values, pd.Series):
        raw = values.tolist()
    elif isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"Kỳ vọng mảng 1 chiều, nhận được {values.ndim} chiều")
        raw = values.tolist()
    else:
        raw = list(values)

    if normalize_missing:
        return [normalize_scalar(v) for v in raw]
    return raw


def convert_discrete_features(
    X: FeatureMatrix,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Chuyển X (DataFrame/ndarray/sequence) thành mảng 2D object đã chuẩn hóa giá trị thiếu."""
    column_names: np.ndarray | None = None
    if isinstance(X, pd.DataFrame):
        column_names = np.asarray(list(X.columns), dtype=object)
        raw = X.to_numpy(dtype=object)
    else:
        raw = np.asarray(X, dtype=object)

    if raw.ndim != 2:
        raise ValueError(f"X phải là mảng 2 chiều, nhận được {raw.ndim} chiều")
    if raw.shape[0] == 0 or raw.shape[1] == 0:
        raise ValueError("X phải có ít nhất 1 mẫu và 1 đặc trưng")

    normalized = np.empty(raw.shape, dtype=object)
    for row_idx in range(raw.shape[0]):
        for col_idx in range(raw.shape[1]):
            normalized[row_idx, col_idx] = normalize_scalar(raw[row_idx, col_idx])
    return normalized, column_names


def validate_fit_inputs(
    estimator: Any,
    X: FeatureMatrix,
    y: TargetVector,
) -> tuple[np.ndarray, np.ndarray]:
    """Kiểm tra X, y khi fit và thiết lập các thuộc tính chuẩn scikit-learn."""
    X_arr, column_names = convert_discrete_features(X)
    y_list = to_1d_list(y, normalize_missing=False)

    if len(y_list) != X_arr.shape[0]:
        raise ValueError(
            f"Số mẫu của X ({X_arr.shape[0]}) và y ({len(y_list)}) không khớp"
        )
    if any(is_missing(label) for label in y_list):
        raise ValueError("Nhãn y không được chứa giá trị thiếu (NaN/None)")

    y_arr = np.asarray(y_list)
    estimator.classes_ = np.unique(y_arr)
    estimator.n_features_in_ = X_arr.shape[1]
    if column_names is not None:
        estimator.feature_names_in_ = column_names
    elif hasattr(estimator, "feature_names_in_"):
        delattr(estimator, "feature_names_in_")
    return X_arr, y_arr


def prepare_predict_input(estimator: Any, X: FeatureMatrix) -> np.ndarray:
    """Kiểm tra, sắp lại cột (nếu là DataFrame) và chuẩn hóa đầu vào khi dự đoán."""
    if isinstance(X, pd.DataFrame) and hasattr(estimator, "feature_names_in_"):
        expected = list(estimator.feature_names_in_)
        missing = [col for col in expected if col not in X.columns]
        if missing:
            raise ValueError(f"Thiếu cột đặc trưng so với lúc huấn luyện: {missing}")
        if len(X.columns) != len(expected):
            raise ValueError(
                f"Số cột đặc trưng không khớp: nhận {len(X.columns)}, kỳ vọng {len(expected)}"
            )
        X = X.loc[:, expected]

    X_arr, _ = convert_discrete_features(X)
    if X_arr.shape[1] != estimator.n_features_in_:
        raise ValueError(
            f"Số đặc trưng không khớp: nhận {X_arr.shape[1]}, "
            f"kỳ vọng {estimator.n_features_in_}"
        )
    return X_arr
