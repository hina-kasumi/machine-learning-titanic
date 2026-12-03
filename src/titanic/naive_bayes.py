"""Thuật toán Categorical Naive Bayes thuần cài đặt từ đầu (Laplace/Lidstone smoothing)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


def _is_missing(value: Any) -> bool:
    """Kiểm tra giá trị vô hướng có bị thiếu (None, NaN, pd.NA, pd.NaT) hay không."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, (float, np.floating)):
        return math.isnan(float(value))
    return False


def _normalize_scalar(value: Any) -> Any:
    """Chuẩn hóa giá trị thiếu về None để tra cứu dictionary an toàn."""
    return None if _is_missing(value) else value


def _to_1d_list(values: Sequence[Any] | np.ndarray | pd.Series) -> list[Any]:
    """Chuyển đầu vào 1 chiều thành danh sách Python."""
    if isinstance(values, pd.Series):
        return values.tolist()
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"Kỳ vọng mảng 1 chiều, nhận được {values.ndim} chiều")
        return values.tolist()
    return list(values)


def _logsumexp_rows(matrix: np.ndarray) -> np.ndarray:
    """Tính log(sum(exp(x))) theo từng dòng một cách ổn định số học."""
    row_max = np.max(matrix, axis=1, keepdims=True)
    finite_mask = np.isfinite(row_max[:, 0])
    result = np.full(matrix.shape[0], -np.inf, dtype=float)
    if np.any(finite_mask):
        shifted = matrix[finite_mask] - row_max[finite_mask]
        result[finite_mask] = row_max[finite_mask, 0] + np.log(
            np.sum(np.exp(shifted), axis=1)
        )
    return result


class CategoricalNBClassifier(ClassifierMixin, BaseEstimator):
    """Bộ phân loại Categorical Naive Bayes thuần với làm mịn Laplace/Lidstone.

    Parameters
    ----------
    alpha : float, default=1.0
        Hệ số làm mịn cộng thêm (alpha = 1.0 là làm mịn Laplace; alpha = 0.0 là không làm mịn).
    fit_prior : bool, default=True
        Có ước lượng xác suất tiền nghiệm lớp từ dữ liệu huấn luyện hay dùng phân phối đều.
    class_prior : Sequence[float] | np.ndarray | None, default=None
        Xác suất tiền nghiệm chỉ định trước cho từng lớp theo thứ tự tăng dần của nhãn lớp.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        fit_prior: bool = True,
        class_prior: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        self.alpha = alpha
        self.fit_prior = fit_prior
        self.class_prior = class_prior

    def fit(
        self,
        X: pd.DataFrame | np.ndarray | Sequence[Sequence[Any]],
        y: Sequence[Any] | np.ndarray | pd.Series,
    ) -> CategoricalNBClassifier:
        """Huấn luyện Categorical Naive Bayes trên dữ liệu đặc trưng rời rạc X và nhãn y."""
        self._validate_hyperparameters()
        X_arr, column_names = self._convert_features(X)
        y_list = _to_1d_list(y)

        if len(y_list) != X_arr.shape[0]:
            raise ValueError(
                f"Số mẫu của X ({X_arr.shape[0]}) và y ({len(y_list)}) không khớp"
            )
        if any(_is_missing(label) for label in y_list):
            raise ValueError("Nhãn y không được chứa giá trị thiếu (NaN/None)")

        y_arr = np.asarray(y_list)
        self.classes_ = np.unique(y_arr)
        self.n_features_in_ = X_arr.shape[1]
        if column_names is not None:
            self.feature_names_in_ = column_names
        elif hasattr(self, "feature_names_in_"):
            delattr(self, "feature_names_in_")

        n_classes = len(self.classes_)
        n_samples = len(y_arr)
        self.class_count_ = np.array(
            [np.sum(y_arr == cls) for cls in self.classes_], dtype=float
        )
        self.class_log_prior_ = self._compute_class_log_prior(n_classes, n_samples)

        self.categories_: list[list[Any]] = []
        self._category_index_: list[dict[Any, int]] = []
        self.category_count_: list[np.ndarray] = []
        self.feature_log_prob_: list[np.ndarray] = []
        self.unseen_log_prob_: list[np.ndarray] = []

        alpha = float(self.alpha)
        for feat_idx in range(self.n_features_in_):
            col_values = X_arr[:, feat_idx].tolist()
            cat_to_idx: dict[Any, int] = {}
            categories: list[Any] = []
            for val in col_values:
                if val not in cat_to_idx:
                    cat_to_idx[val] = len(categories)
                    categories.append(val)

            n_cats = len(categories)
            counts = np.zeros((n_classes, n_cats), dtype=float)
            for cls_idx, cls in enumerate(self.classes_):
                cls_mask = y_arr == cls
                for val in X_arr[cls_mask, feat_idx]:
                    counts[cls_idx, cat_to_idx[val]] += 1.0

            denom_seen = self.class_count_[:, np.newaxis] + alpha * n_cats
            numer_seen = counts + alpha
            log_prob = self._safe_log_ratio(numer_seen, denom_seen)

            if alpha > 0.0:
                denom_unseen = self.class_count_ + alpha * (n_cats + 1)
                unseen_log = self._safe_log_ratio(
                    np.full(n_classes, alpha, dtype=float), denom_unseen
                )
            else:
                # Khi alpha = 0, bỏ qua đóng góp của giá trị lạ thay vì gán -inf cho mọi lớp
                unseen_log = np.zeros(n_classes, dtype=float)

            self.categories_.append(categories)
            self._category_index_.append(cat_to_idx)
            self.category_count_.append(counts)
            self.feature_log_prob_.append(log_prob)
            self.unseen_log_prob_.append(unseen_log)

        return self

    def predict_log_proba(
        self,
        X: pd.DataFrame | np.ndarray | Sequence[Sequence[Any]],
    ) -> np.ndarray:
        """Dự đoán log-xác suất hậu nghiệm các lớp theo thứ tự self.classes_."""
        check_is_fitted(self)
        X_arr = self._prepare_predict_input(X)
        jll = self._joint_log_likelihood(X_arr)
        log_norm = _logsumexp_rows(jll)

        result = np.empty_like(jll)
        finite_rows = np.isfinite(log_norm)
        if np.any(finite_rows):
            result[finite_rows] = jll[finite_rows] - log_norm[finite_rows, np.newaxis]
        if np.any(~finite_rows):
            # Fallback về log-prior đã chuẩn hóa nếu toàn bộ lớp bị -inf (chỉ xảy ra khi alpha = 0)
            fallback_norm = float(_logsumexp_rows(self.class_log_prior_[np.newaxis, :])[0])
            result[~finite_rows] = self.class_log_prior_ - fallback_norm
        return result

    def predict_proba(
        self,
        X: pd.DataFrame | np.ndarray | Sequence[Sequence[Any]],
    ) -> np.ndarray:
        """Dự đoán phân phối xác suất hậu nghiệm các lớp theo thứ tự self.classes_."""
        return np.exp(self.predict_log_proba(X))

    def predict(
        self,
        X: pd.DataFrame | np.ndarray | Sequence[Sequence[Any]],
    ) -> np.ndarray:
        """Dự đoán nhãn lớp cho từng mẫu trong X."""
        log_proba = self.predict_log_proba(X)
        indices = np.argmax(log_proba, axis=1)
        return self.classes_[indices]

    def _validate_hyperparameters(self) -> None:
        if isinstance(self.alpha, bool) or not isinstance(
            self.alpha, (int, float, np.integer, np.floating)
        ):
            raise TypeError("alpha phải là số thực >= 0.0")
        alpha_val = float(self.alpha)
        if not math.isfinite(alpha_val) or alpha_val < 0.0:
            raise ValueError("alpha phải là số hữu hạn >= 0.0")

    def _compute_class_log_prior(self, n_classes: int, n_samples: int) -> np.ndarray:
        if self.class_prior is not None:
            prior = np.asarray(self.class_prior, dtype=float)
            if prior.ndim != 1 or len(prior) != n_classes:
                raise ValueError(
                    f"class_prior phải có độ dài {n_classes}, nhận được {prior.shape}"
                )
            if np.any(~np.isfinite(prior)) or np.any(prior < 0.0):
                raise ValueError("class_prior chỉ được chứa giá trị không âm hữu hạn")
            total = float(prior.sum())
            if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("Tổng các phần tử trong class_prior phải bằng 1.0")
            return self._safe_log_ratio(prior, np.ones_like(prior))

        if self.fit_prior:
            return self._safe_log_ratio(
                self.class_count_, np.full(n_classes, float(n_samples))
            )

        return np.full(n_classes, -math.log(n_classes), dtype=float)

    @staticmethod
    def _safe_log_ratio(numer: np.ndarray, denom: np.ndarray) -> np.ndarray:
        ratio = np.divide(
            numer,
            denom,
            out=np.zeros_like(numer, dtype=float),
            where=denom > 0.0,
        )
        out = np.full_like(ratio, -np.inf, dtype=float)
        positive = ratio > 0.0
        out[positive] = np.log(ratio[positive])
        return out

    def _convert_features(
        self,
        X: pd.DataFrame | np.ndarray | Sequence[Sequence[Any]],
    ) -> tuple[np.ndarray, np.ndarray | None]:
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
                normalized[row_idx, col_idx] = _normalize_scalar(raw[row_idx, col_idx])
        return normalized, column_names

    def _prepare_predict_input(
        self,
        X: pd.DataFrame | np.ndarray | Sequence[Sequence[Any]],
    ) -> np.ndarray:
        if isinstance(X, pd.DataFrame) and hasattr(self, "feature_names_in_"):
            expected = list(self.feature_names_in_)
            missing = [col for col in expected if col not in X.columns]
            if missing:
                raise ValueError(
                    f"Thiếu cột đặc trưng so với lúc huấn luyện: {missing}"
                )
            if len(X.columns) != len(expected):
                raise ValueError(
                    f"Số cột đặc trưng không khớp: nhận {len(X.columns)}, kỳ vọng {len(expected)}"
                )
            X = X.loc[:, expected]

        X_arr, _ = self._convert_features(X)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Số đặc trưng không khớp: nhận {X_arr.shape[1]}, kỳ vọng {self.n_features_in_}"
            )
        return X_arr

    def _joint_log_likelihood(self, X_arr: np.ndarray) -> np.ndarray:
        n_samples = X_arr.shape[0]
        jll = np.tile(self.class_log_prior_, (n_samples, 1))

        for feat_idx in range(self.n_features_in_):
            cat_index = self._category_index_[feat_idx]
            feat_log_prob = self.feature_log_prob_[feat_idx]
            unseen_log_prob = self.unseen_log_prob_[feat_idx]
            for row_idx in range(n_samples):
                val = X_arr[row_idx, feat_idx]
                cat_pos = cat_index.get(val)
                if cat_pos is None:
                    jll[row_idx] += unseen_log_prob
                else:
                    jll[row_idx] += feat_log_prob[:, cat_pos]
        return jll
