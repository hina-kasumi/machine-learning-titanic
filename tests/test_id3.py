"""Unit tests for titanic.id3."""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from titanic.data import load_train_data
from titanic.features import TitanicDiscretePreprocessor
from titanic.id3 import ID3Classifier, _ID3Node, entropy, information_gain


def _play_tennis_dataset() -> tuple[pd.DataFrame, pd.Series]:
    rows = [
        {"Outlook": "Sunny", "Temperature": "Hot", "Humidity": "High", "Wind": "Weak"},
        {
            "Outlook": "Sunny",
            "Temperature": "Hot",
            "Humidity": "High",
            "Wind": "Strong",
        },
        {
            "Outlook": "Overcast",
            "Temperature": "Hot",
            "Humidity": "High",
            "Wind": "Weak",
        },
        {"Outlook": "Rain", "Temperature": "Mild", "Humidity": "High", "Wind": "Weak"},
        {
            "Outlook": "Rain",
            "Temperature": "Cool",
            "Humidity": "Normal",
            "Wind": "Weak",
        },
        {
            "Outlook": "Rain",
            "Temperature": "Cool",
            "Humidity": "Normal",
            "Wind": "Strong",
        },
        {
            "Outlook": "Overcast",
            "Temperature": "Cool",
            "Humidity": "Normal",
            "Wind": "Strong",
        },
        {"Outlook": "Sunny", "Temperature": "Mild", "Humidity": "High", "Wind": "Weak"},
        {
            "Outlook": "Sunny",
            "Temperature": "Cool",
            "Humidity": "Normal",
            "Wind": "Weak",
        },
        {
            "Outlook": "Rain",
            "Temperature": "Mild",
            "Humidity": "Normal",
            "Wind": "Weak",
        },
        {
            "Outlook": "Sunny",
            "Temperature": "Mild",
            "Humidity": "Normal",
            "Wind": "Strong",
        },
        {
            "Outlook": "Overcast",
            "Temperature": "Mild",
            "Humidity": "High",
            "Wind": "Strong",
        },
        {
            "Outlook": "Overcast",
            "Temperature": "Hot",
            "Humidity": "Normal",
            "Wind": "Weak",
        },
        {
            "Outlook": "Rain",
            "Temperature": "Mild",
            "Humidity": "High",
            "Wind": "Strong",
        },
    ]
    labels = [
        "No",
        "No",
        "Yes",
        "Yes",
        "Yes",
        "No",
        "Yes",
        "No",
        "Yes",
        "Yes",
        "Yes",
        "Yes",
        "Yes",
        "No",
    ]
    return pd.DataFrame(rows), pd.Series(labels, name="PlayTennis")


def _collect_paths_features(
    node: _ID3Node, path: tuple[Any, ...] = ()
) -> list[tuple[Any, ...]]:
    if node.is_leaf:
        return [path]
    paths: list[tuple[Any, ...]] = []
    new_path = (*path, node.feature_name)
    for child in node.children.values():
        paths.extend(_collect_paths_features(child, new_path))
    return paths


def test_entropy_calculations() -> None:
    assert entropy([]) == 0.0
    assert entropy(["Yes", "Yes", "Yes"]) == 0.0
    assert entropy([0, 1]) == pytest.approx(1.0)

    _, y = _play_tennis_dataset()
    expected = -(9 / 14) * math.log2(9 / 14) - (5 / 14) * math.log2(5 / 14)
    assert entropy(y) == pytest.approx(expected)


def test_information_gain_play_tennis() -> None:
    X, y = _play_tennis_dataset()

    ig_outlook = information_gain(X["Outlook"], y)
    ig_humidity = information_gain(X["Humidity"], y)
    ig_wind = information_gain(X["Wind"], y)
    ig_temp = information_gain(X["Temperature"], y)

    assert ig_outlook == pytest.approx(0.24674981977443933)
    assert ig_humidity == pytest.approx(0.15183550136234159)
    assert ig_wind == pytest.approx(0.04812703040826949)
    assert ig_temp == pytest.approx(0.02922256565895487)
    assert ig_outlook > ig_humidity > ig_wind > ig_temp

    with pytest.raises(ValueError, match="không khớp"):
        information_gain(["a", "b"], [1])


def test_id3_classifier_play_tennis_tree_and_no_feature_reuse() -> None:
    X, y = _play_tennis_dataset()
    clf = ID3Classifier().fit(X, y)

    assert clf.tree_.feature_name == "Outlook"
    assert clf.tree_.children["Overcast"].is_leaf
    assert clf.tree_.children["Overcast"].prediction == "Yes"
    assert clf.tree_.children["Sunny"].feature_name == "Humidity"
    assert clf.tree_.children["Rain"].feature_name == "Wind"

    # Mỗi thuộc tính chỉ được sử dụng tối đa một lần trên mỗi nhánh
    for path in _collect_paths_features(clf.tree_):
        assert len(path) == len(set(path))

    preds = clf.predict(X)
    assert (preds == y.to_numpy()).all()

    proba = clf.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_id3_stopping_conditions_and_validation() -> None:
    X, y = _play_tennis_dataset()

    stump = ID3Classifier(max_depth=0).fit(X, y)
    assert stump.get_depth() == 0
    assert stump.get_n_leaves() == 1
    assert np.all(stump.predict(X) == "Yes")
    expected_root_proba = np.array([5 / 14, 9 / 14])
    assert np.allclose(stump.predict_proba(X.iloc[[0]])[0], expected_root_proba)

    depth_one = ID3Classifier(max_depth=1).fit(X, y)
    assert depth_one.get_depth() == 1

    min_split = ID3Classifier(min_samples_split=6).fit(X, y)
    # Sunny (5 mẫu) và Rain (5 mẫu) đều < 6 nên không chia tiếp
    assert min_split.get_depth() == 1
    assert min_split.get_n_leaves() == 3

    min_gain = ID3Classifier(min_info_gain=0.20).fit(X, y)
    # Tại gốc Outlook có IG ≈ 0.2467 >= 0.20; nhánh con Sunny chia tiếp theo Humidity (IG ≈ 0.971)
    assert min_gain.tree_.feature_name == "Outlook"

    high_gain = ID3Classifier(min_info_gain=0.30).fit(X, y)
    assert high_gain.get_depth() == 0

    # Dữ liệu trùng lặp gây xung đột nhãn (thuộc tính cạn kiệt / IG = 0)
    x_conflict = pd.DataFrame({"A": ["x", "x", "y", "y"]})
    y_conflict = pd.Series([1, 0, 1, 1])
    conflict_clf = ID3Classifier().fit(x_conflict, y_conflict)
    assert np.allclose(
        conflict_clf.predict_proba(pd.DataFrame({"A": ["x", "y"]})),
        [[0.5, 0.5], [0.0, 1.0]],
    )

    with pytest.raises(NotFittedError):
        ID3Classifier().predict(X)

    with pytest.raises(ValueError, match="max_depth"):
        ID3Classifier(max_depth=-1).fit(X, y)

    with pytest.raises(ValueError, match="min_samples_split"):
        ID3Classifier(min_samples_split=1).fit(X, y)

    with pytest.raises(ValueError, match="min_info_gain"):
        ID3Classifier(min_info_gain=-0.1).fit(X, y)


def test_id3_unseen_feature_value_fallback() -> None:
    X, y = _play_tennis_dataset()
    clf = ID3Classifier().fit(X, y)

    unseen_samples = pd.DataFrame(
        [
            # Giá trị lạ ngay tại nút gốc Outlook -> fallback về phân phối gốc (5 No, 9 Yes)
            {
                "Outlook": "Snow",
                "Temperature": "Hot",
                "Humidity": "High",
                "Wind": "Weak",
            },
            # Giá trị lạ tại nút con Sunny -> fallback về phân phối tại nút Sunny (3 No, 2 Yes)
            {
                "Outlook": "Sunny",
                "Temperature": "Hot",
                "Humidity": "Medium",
                "Wind": "Weak",
            },
        ]
    )

    preds = clf.predict(unseen_samples)
    proba = clf.predict_proba(unseen_samples)

    assert preds.tolist() == ["Yes", "No"]
    assert np.allclose(proba[0], [5 / 14, 9 / 14])
    assert np.allclose(proba[1], [3 / 5, 2 / 5])


def test_id3_sklearn_pipeline_and_titanic_cv() -> None:
    X, y = load_train_data(Path("data"))

    pipeline = Pipeline(
        [
            ("prep", TitanicDiscretePreprocessor(age_bins=4, fare_bins=4)),
            (
                "clf",
                ID3Classifier(max_depth=4, min_samples_split=10, min_info_gain=0.005),
            ),
        ]
    )

    cloned = clone(pipeline)
    assert cloned.get_params()["clf__max_depth"] == 4

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
    assert scores.shape == (5,)
    assert scores.mean() > 0.75

    # Kiểm tra predict_proba và ROC-AUC trên tập train/val split và serialization với pickle
    train_idx, val_idx = next(cv.split(X, y))
    pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
    val_proba = pipeline.predict_proba(X.iloc[val_idx])
    assert val_proba.shape == (len(val_idx), 2)
    assert np.allclose(val_proba.sum(axis=1), 1.0)
    assert roc_auc_score(y.iloc[val_idx], val_proba[:, 1]) > 0.75

    restored = pickle.loads(pickle.dumps(pipeline))
    assert np.array_equal(
        restored.predict(X.iloc[val_idx]), pipeline.predict(X.iloc[val_idx])
    )
