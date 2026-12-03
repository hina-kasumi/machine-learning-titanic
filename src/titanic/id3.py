"""Thuật toán Decision Tree ID3 thuần cài đặt từ đầu (Entropy & Information Gain)."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from titanic._discrete import (
    FeatureMatrix,
    TargetVector,
    prepare_predict_input,
    to_1d_list,
    validate_fit_inputs,
)


def entropy(y: TargetVector) -> float:
    """Tính Shannon Entropy (cơ số 2) cho vector nhãn y."""
    labels = to_1d_list(y, normalize_missing=True)
    total = len(labels)
    if total == 0:
        return 0.0

    counts = Counter(labels)
    if len(counts) <= 1:
        return 0.0

    result = -sum(
        (count / total) * math.log2(count / total) for count in counts.values()
    )
    return max(0.0, float(result))


def information_gain(x_col: TargetVector, y: TargetVector) -> float:
    """Tính Information Gain của một thuộc tính rời rạc x_col đối với nhãn y."""
    feature_values = to_1d_list(x_col, normalize_missing=True)
    labels = to_1d_list(y, normalize_missing=True)
    if len(feature_values) != len(labels):
        raise ValueError(
            f"Số phần tử không khớp giữa thuộc tính ({len(feature_values)}) và nhãn ({len(labels)})"
        )

    total = len(labels)
    if total == 0:
        return 0.0

    parent_entropy = entropy(labels)
    if parent_entropy == 0.0:
        return 0.0

    grouped_labels: dict[Any, list[Any]] = defaultdict(list)
    for feat_val, label in zip(feature_values, labels, strict=True):
        grouped_labels[feat_val].append(label)

    weighted_child_entropy = sum(
        (len(sub_labels) / total) * entropy(sub_labels)
        for sub_labels in grouped_labels.values()
    )
    return max(0.0, float(parent_entropy - weighted_child_entropy))


@dataclass
class _ID3Node:
    """Nút trong cây quyết định ID3 đa nhánh."""

    is_leaf: bool
    prediction: Any
    class_proba: np.ndarray
    n_samples: int
    feature_idx: int | None = None
    feature_name: Any = None
    info_gain: float = 0.0
    children: dict[Any, _ID3Node] = field(default_factory=dict)


class ID3Classifier(ClassifierMixin, BaseEstimator):
    """Bộ phân loại Decision Tree ID3 thuần dùng Entropy và Information Gain.

    Parameters
    ----------
    max_depth : int | None, default=None
        Độ sâu tối đa của cây (0 nghĩa là chỉ có nút gốc). None nghĩa là không giới hạn.
    min_samples_split : int, default=2
        Số mẫu tối thiểu tại một nút để tiếp tục chia nhánh.
    min_info_gain : float, default=0.0
        Information Gain tối thiểu cần đạt để chia nhánh.
    """

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_info_gain: float = 0.0,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_info_gain = min_info_gain

    def fit(self, X: FeatureMatrix, y: TargetVector) -> ID3Classifier:
        """Huấn luyện cây quyết định ID3 trên dữ liệu đặc trưng rời rạc X và nhãn y."""
        self._validate_hyperparameters()
        X_arr, y_arr = validate_fit_inputs(self, X, y)

        available_features = list(range(self.n_features_in_))
        self.tree_ = self._build_tree(X_arr, y_arr, available_features, depth=0)
        return self

    def predict_proba(self, X: FeatureMatrix) -> np.ndarray:
        """Dự đoán phân phối xác suất các lớp theo thứ tự self.classes_."""
        check_is_fitted(self)
        X_arr = prepare_predict_input(self, X)
        probas = [self._predict_proba_row(row) for row in X_arr]
        return np.vstack(probas)

    def predict(self, X: FeatureMatrix) -> np.ndarray:
        """Dự đoán nhãn lớp cho từng mẫu trong X."""
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return self.classes_[indices]

    def get_depth(self) -> int:
        """Trả về độ sâu tối đa của cây đã huấn luyện."""
        check_is_fitted(self)
        return self._node_depth(self.tree_)

    def get_n_leaves(self) -> int:
        """Trả về số nút lá của cây đã huấn luyện."""
        check_is_fitted(self)
        return self._count_leaves(self.tree_)

    def _validate_hyperparameters(self) -> None:
        if self.max_depth is not None and self.max_depth < 0:
            raise ValueError("max_depth phải >= 0 hoặc None")
        if self.min_samples_split < 2:
            raise ValueError("min_samples_split phải >= 2")
        if self.min_info_gain < 0.0:
            raise ValueError("min_info_gain phải >= 0.0")

    def _class_distribution(self, y_arr: np.ndarray) -> tuple[Any, np.ndarray]:
        counts = np.array([np.sum(y_arr == cls) for cls in self.classes_], dtype=float)
        proba = counts / float(len(y_arr))
        majority_class = self.classes_[int(np.argmax(counts))]
        return majority_class, proba

    @staticmethod
    def _make_leaf(
        majority_class: Any, class_proba: np.ndarray, n_samples: int
    ) -> _ID3Node:
        return _ID3Node(
            is_leaf=True,
            prediction=majority_class,
            class_proba=class_proba,
            n_samples=n_samples,
        )

    def _should_stop(
        self,
        y_arr: np.ndarray,
        available_features: list[int],
        depth: int,
        n_samples: int,
    ) -> bool:
        return (
            len(np.unique(y_arr)) == 1
            or not available_features
            or (self.max_depth is not None and depth >= self.max_depth)
            or n_samples < self.min_samples_split
        )

    @staticmethod
    def _select_best_feature(
        X_arr: np.ndarray,
        y_arr: np.ndarray,
        available_features: list[int],
    ) -> tuple[int | None, float]:
        best_feature: int | None = None
        best_gain = -1.0
        for feat_idx in available_features:
            gain = information_gain(X_arr[:, feat_idx], y_arr)
            if gain > best_gain:
                best_gain = gain
                best_feature = feat_idx
        return best_feature, best_gain

    def _build_tree(
        self,
        X_arr: np.ndarray,
        y_arr: np.ndarray,
        available_features: list[int],
        depth: int,
    ) -> _ID3Node:
        majority_class, class_proba = self._class_distribution(y_arr)
        n_samples = len(y_arr)

        if self._should_stop(y_arr, available_features, depth, n_samples):
            return self._make_leaf(majority_class, class_proba, n_samples)

        best_feature, best_gain = self._select_best_feature(
            X_arr, y_arr, available_features
        )
        if best_feature is None or best_gain <= 0.0 or best_gain < self.min_info_gain:
            return self._make_leaf(majority_class, class_proba, n_samples)

        grouped_indices: dict[Any, list[int]] = defaultdict(list)
        for row_idx, val in enumerate(X_arr[:, best_feature]):
            grouped_indices[val].append(row_idx)

        remaining_features = [
            feat for feat in available_features if feat != best_feature
        ]
        children: dict[Any, _ID3Node] = {
            val: self._build_tree(
                X_arr[indices],
                y_arr[indices],
                remaining_features,
                depth + 1,
            )
            for val, indices in grouped_indices.items()
        }

        feature_name = (
            self.feature_names_in_[best_feature]
            if hasattr(self, "feature_names_in_")
            else best_feature
        )
        return _ID3Node(
            is_leaf=False,
            prediction=majority_class,
            class_proba=class_proba,
            n_samples=n_samples,
            feature_idx=best_feature,
            feature_name=feature_name,
            info_gain=best_gain,
            children=children,
        )

    def _predict_proba_row(self, row: np.ndarray) -> np.ndarray:
        node = self.tree_
        while not node.is_leaf:
            assert node.feature_idx is not None
            child = node.children.get(row[node.feature_idx])
            if child is None:
                # Fallback về phân phối/lớp đa số tại nút cha khi gặp giá trị chưa thấy
                return node.class_proba
            node = child
        return node.class_proba

    def _node_depth(self, node: _ID3Node) -> int:
        if node.is_leaf or not node.children:
            return 0
        return 1 + max(self._node_depth(child) for child in node.children.values())

    def _count_leaves(self, node: _ID3Node) -> int:
        if node.is_leaf or not node.children:
            return 1
        return sum(self._count_leaves(child) for child in node.children.values())
