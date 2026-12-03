"""Unit tests for titanic.naive_bayes."""

from __future__ import annotations

import math
import pickle
from pathlib import Path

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
from titanic.naive_bayes import CategoricalNBClassifier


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


def test_categorical_nb_play_tennis_laplace_probabilities() -> None:
    X, y = _play_tennis_dataset()
    clf = CategoricalNBClassifier(alpha=1.0).fit(X, y)

    assert clf.classes_.tolist() == ["No", "Yes"]
    assert np.array_equal(clf.class_count_, [5.0, 9.0])
    assert np.allclose(np.exp(clf.class_log_prior_), [5 / 14, 9 / 14])

    # Kiểm chứng bảng xác suất cột Outlook (K=3: Sunny, Overcast, Rain)
    outlook_idx = clf._category_index_[0]
    outlook_probs = np.exp(clf.feature_log_prob_[0])
    assert outlook_probs[0, outlook_idx["Sunny"]] == pytest.approx((3 + 1) / (5 + 3))
    assert outlook_probs[0, outlook_idx["Overcast"]] == pytest.approx((0 + 1) / (5 + 3))
    assert outlook_probs[1, outlook_idx["Overcast"]] == pytest.approx((4 + 1) / (9 + 3))

    sample = pd.DataFrame(
        [{"Outlook": "Sunny", "Temperature": "Cool", "Humidity": "High", "Wind": "Strong"}]
    )
    p_no = (5 / 14) * (4 / 8) * (2 / 8) * (5 / 7) * (4 / 7)
    p_yes = (9 / 14) * (3 / 12) * (4 / 12) * (4 / 11) * (4 / 11)
    expected_proba = np.array([p_no, p_yes]) / (p_no + p_yes)

    proba = clf.predict_proba(sample)
    log_proba = clf.predict_log_proba(sample)
    assert proba.shape == (1, 2)
    assert np.allclose(proba[0], expected_proba)
    assert np.allclose(np.exp(log_proba), proba)
    assert clf.predict(sample).tolist() == ["No"]


def test_categorical_nb_alpha_and_priors() -> None:
    X, y = _play_tennis_dataset()

    clf_half = CategoricalNBClassifier(alpha=0.5, fit_prior=False).fit(X, y)
    assert np.allclose(np.exp(clf_half.class_log_prior_), [0.5, 0.5])
    outlook_idx = clf_half._category_index_[0]
    assert math.exp(
        float(clf_half.feature_log_prob_[0][0, outlook_idx["Overcast"]])
    ) == pytest.approx((0 + 0.5) / (5 + 0.5 * 3))

    clf_custom_prior = CategoricalNBClassifier(alpha=1.0, class_prior=[0.2, 0.8]).fit(X, y)
    assert np.allclose(np.exp(clf_custom_prior.class_log_prior_), [0.2, 0.8])

    # alpha = 0 không gây NaN ngay cả khi tất cả lớp có xác suất bằng 0
    X_zero = pd.DataFrame({"A": ["x", "y"]})
    y_zero = pd.Series([0, 1])
    clf_zero = CategoricalNBClassifier(alpha=0.0).fit(X_zero, y_zero)
    # Gặp giá trị lạ khi alpha=0 vẫn trả về phân phối hợp lệ từ prior
    proba_unseen = clf_zero.predict_proba(pd.DataFrame({"A": ["z"]}))
    assert np.allclose(proba_unseen, [[0.5, 0.5]])


def test_categorical_nb_unseen_and_missing_values() -> None:
    X, y = _play_tennis_dataset()
    clf = CategoricalNBClassifier(alpha=1.0).fit(X, y)

    # Outlook="Snow" chưa từng xuất hiện (K_0 = 3 -> dùng K_0 + 1 = 4 ở mẫu số)
    unseen_sample = pd.DataFrame(
        [{"Outlook": "Snow", "Temperature": "Cool", "Humidity": "Normal", "Wind": "Weak"}]
    )
    p_no = (5 / 14) * (1 / (5 + 4)) * (2 / 8) * (2 / 7) * (3 / 7)
    p_yes = (9 / 14) * (1 / (9 + 4)) * (4 / 12) * (7 / 11) * (7 / 11)
    expected = np.array([p_no, p_yes]) / (p_no + p_yes)

    proba = clf.predict_proba(unseen_sample)
    assert np.allclose(proba[0], expected)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert clf.predict(unseen_sample).tolist() == ["Yes"]

    # Giá trị thiếu (None / NaN) trong lúc fit và predict được chuẩn hóa đồng nhất
    X_missing = pd.DataFrame(
        {
            "A": [None, "a", np.nan, "b", "b"],
            "B": ["u", "u", "v", "v", "v"],
        }
    )
    y_missing = pd.Series([0, 1, 0, 1, 1])
    clf_missing = CategoricalNBClassifier(alpha=1.0).fit(X_missing, y_missing)
    assert None in clf_missing._category_index_[0]
    assert clf_missing.category_count_[0][0, clf_missing._category_index_[0][None]] == 2.0
    preds = clf_missing.predict(pd.DataFrame({"A": [np.nan, "c"], "B": ["u", "v"]}))
    assert preds.tolist() == [0, 1]


def test_categorical_nb_validation_errors() -> None:
    X, y = _play_tennis_dataset()

    with pytest.raises(NotFittedError):
        CategoricalNBClassifier().predict(X)

    with pytest.raises(TypeError, match="alpha"):
        CategoricalNBClassifier(alpha=True).fit(X, y)

    with pytest.raises(ValueError, match="alpha"):
        CategoricalNBClassifier(alpha=-0.1).fit(X, y)

    with pytest.raises(ValueError, match="class_prior"):
        CategoricalNBClassifier(class_prior=[0.3, 0.3]).fit(X, y)

    with pytest.raises(ValueError, match="thiếu"):
        CategoricalNBClassifier().fit(X.iloc[:2], pd.Series([0, np.nan]))

    clf = CategoricalNBClassifier().fit(X, y)
    with pytest.raises(ValueError, match="Thiếu cột"):
        clf.predict(X.drop(columns=["Wind"]))


def test_categorical_nb_sklearn_pipeline_and_titanic_cv() -> None:
    X, y = load_train_data(Path("data"))

    pipeline = Pipeline(
        [
            ("prep", TitanicDiscretePreprocessor(age_bins=4, fare_bins=4)),
            ("clf", CategoricalNBClassifier(alpha=1.0)),
        ]
    )

    cloned = clone(pipeline)
    assert cloned.get_params()["clf__alpha"] == 1.0

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
    assert scores.shape == (5,)
    assert scores.mean() > 0.75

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
