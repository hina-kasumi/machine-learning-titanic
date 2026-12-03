"""Thuật toán Categorical Naive Bayes thuần cài đặt từ đầu (Laplace/Lidstone smoothing)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from titanic._discrete import (
    FeatureMatrix,
    TargetVector,
    prepare_predict_input,
    validate_fit_inputs,
)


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

    def fit(self, X: FeatureMatrix, y: TargetVector) -> CategoricalNBClassifier:
        """Huấn luyện Categorical Naive Bayes trên dữ liệu đặc trưng rời rạc X và nhãn y."""
        self._validate_hyperparameters()
        X_arr, y_arr = validate_fit_inputs(self, X, y)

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
            categories, cat_to_idx, counts, log_prob, unseen_log = (
                self._fit_feature_distribution(X_arr[:, feat_idx], y_arr, alpha)
            )
            self.categories_.append(categories)
            self._category_index_.append(cat_to_idx)
            self.category_count_.append(counts)
            self.feature_log_prob_.append(log_prob)
            self.unseen_log_prob_.append(unseen_log)

        return self

    def _fit_feature_distribution(
        self,
        col_values: np.ndarray,
        y_arr: np.ndarray,
        alpha: float,
    ) -> tuple[list[Any], dict[Any, int], np.ndarray, np.ndarray, np.ndarray]:
        """Học bảng tần suất và log-xác suất có làm mịn cho một đặc trưng."""
        cat_to_idx: dict[Any, int] = {}
        categories: list[Any] = []
        for val in col_values.tolist():
            if val not in cat_to_idx:
                cat_to_idx[val] = len(categories)
                categories.append(val)

        n_classes = len(self.classes_)
        n_cats = len(categories)
        counts = np.zeros((n_classes, n_cats), dtype=float)
        for cls_idx, cls in enumerate(self.classes_):
            for val in col_values[y_arr == cls]:
                counts[cls_idx, cat_to_idx[val]] += 1.0

        denom_seen = self.class_count_[:, np.newaxis] + alpha * n_cats
        log_prob = self._safe_log_ratio(counts + alpha, denom_seen)

        if alpha > 0.0:
            denom_unseen = self.class_count_ + alpha * (n_cats + 1)
            unseen_log = self._safe_log_ratio(
                np.full(n_classes, alpha, dtype=float), denom_unseen
            )
        else:
            # Khi alpha = 0, bỏ qua đóng góp của giá trị lạ thay vì gán -inf cho mọi lớp
            unseen_log = np.zeros(n_classes, dtype=float)

        return categories, cat_to_idx, counts, log_prob, unseen_log

    def predict_log_proba(self, X: FeatureMatrix) -> np.ndarray:
        """Dự đoán log-xác suất hậu nghiệm các lớp theo thứ tự self.classes_."""
        check_is_fitted(self)
        X_arr = prepare_predict_input(self, X)
        jll = self._joint_log_likelihood(X_arr)
        log_norm = _logsumexp_rows(jll)

        result = np.empty_like(jll)
        finite_rows = np.isfinite(log_norm)
        if np.any(finite_rows):
            result[finite_rows] = jll[finite_rows] - log_norm[finite_rows, np.newaxis]
        if np.any(~finite_rows):
            # Fallback về log-prior đã chuẩn hóa nếu toàn bộ lớp bị -inf (chỉ xảy ra khi alpha = 0)
            fallback_norm = float(
                _logsumexp_rows(self.class_log_prior_[np.newaxis, :])[0]
            )
            result[~finite_rows] = self.class_log_prior_ - fallback_norm
        return result

    def predict_proba(self, X: FeatureMatrix) -> np.ndarray:
        """Dự đoán phân phối xác suất hậu nghiệm các lớp theo thứ tự self.classes_."""
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: FeatureMatrix) -> np.ndarray:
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
