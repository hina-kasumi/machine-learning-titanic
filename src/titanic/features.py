"""Feature engineering và rời rạc hóa đặc trưng Titanic cho thuật toán ID3."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

COMMON_TITLES = {"Mr", "Mrs", "Miss", "Master"}
TITLE_ALIASES = {
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
}
OUTPUT_FEATURES: tuple[str, ...] = (
    "Pclass",
    "Sex",
    "Title",
    "AgeBand",
    "FareBand",
    "Embarked",
    "FamilyGroup",
    "IsAlone",
    "HasCabin",
    "Deck",
)


def extract_title(names: pd.Series) -> pd.Series:
    """Trích xuất và chuẩn hóa danh xưng Title từ cột Name."""
    extracted = names.fillna("").astype(str).str.extract(r",\s*([^\.]+)\.", expand=False)
    normalized = extracted.fillna("").str.strip().replace(TITLE_ALIASES)
    return normalized.where(normalized.isin(COMMON_TITLES), "Rare")


def _compute_quantile_edges(values: pd.Series, n_bins: int) -> np.ndarray:
    """Tính các mốc rời rạc hóa theo quantile với biên -inf/+inf."""
    if n_bins < 1:
        raise ValueError("n_bins phải lớn hơn hoặc bằng 1")
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty or n_bins == 1:
        return np.array([-np.inf, np.inf], dtype=float)

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    interior = np.unique(np.quantile(clean.to_numpy(dtype=float), quantiles))
    return np.concatenate(([-np.inf], interior, [np.inf]))


def _apply_bin_edges(values: pd.Series, edges: np.ndarray, prefix: str) -> pd.Series:
    """Áp dụng các mốc bin đã học thành nhãn rời rạc dạng chuỗi."""
    labels = [f"{prefix}_{idx}" for idx in range(len(edges) - 1)]
    binned = pd.cut(
        pd.to_numeric(values, errors="coerce"),
        bins=edges,
        labels=labels,
        include_lowest=True,
    )
    return binned.astype(str).replace("nan", f"{prefix}_Unknown")


class TitanicDiscretePreprocessor(BaseEstimator, TransformerMixin):
    """Tiền xử lý và rời rạc hóa dữ liệu Titanic, học tham số hoàn toàn trên tập train."""

    def __init__(self, age_bins: int = 4, fare_bins: int = 4) -> None:
        self.age_bins = age_bins
        self.fare_bins = fare_bins

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> TitanicDiscretePreprocessor:
        """Học các thống kê điền thiếu và ngưỡng rời rạc hóa từ tập train."""
        del y
        df = X.copy()
        self.feature_names_in_ = np.asarray(list(df.columns), dtype=object)

        titles = extract_title(df["Name"])
        pclass = pd.to_numeric(df["Pclass"], errors="coerce")
        age = pd.to_numeric(df["Age"], errors="coerce")
        fare = pd.to_numeric(df["Fare"], errors="coerce")

        embarked_mode = df["Embarked"].dropna().astype(str).mode()
        self.embarked_mode_: str = str(embarked_mode.iloc[0]) if not embarked_mode.empty else "S"

        self.global_fare_median_: float = (
            float(fare.median()) if not fare.dropna().empty else 0.0
        )
        fare_by_pclass = fare.groupby(pclass).median().dropna()
        self.fare_medians_: dict[float, float] = {
            float(k): float(v) for k, v in fare_by_pclass.items()
        }

        self.global_age_median_: float = float(age.median()) if not age.dropna().empty else 0.0
        age_by_title = age.groupby(titles).median().dropna()
        self.age_title_medians_: dict[str, float] = {
            str(k): float(v) for k, v in age_by_title.items()
        }
        age_by_group = age.groupby([titles, pclass]).median().dropna()
        self.age_group_medians_: dict[tuple[str, float], float] = {
            (str(t), float(c)): float(v) for (t, c), v in age_by_group.items()
        }

        filled_age = self._fill_age(age, titles, pclass)
        filled_fare = self._fill_fare(fare, pclass)

        self.age_bin_edges_ = _compute_quantile_edges(filled_age, self.age_bins)
        self.fare_bin_edges_ = _compute_quantile_edges(filled_fare, self.fare_bins)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Biến đổi tập dữ liệu sang các cột rời rạc phục vụ ID3."""
        check_is_fitted(self)
        df = X.copy()

        titles = extract_title(df["Name"])
        pclass_num = pd.to_numeric(df["Pclass"], errors="coerce")
        age_filled = self._fill_age(pd.to_numeric(df["Age"], errors="coerce"), titles, pclass_num)
        fare_filled = self._fill_fare(pd.to_numeric(df["Fare"], errors="coerce"), pclass_num)

        sibsp = pd.to_numeric(df["SibSp"], errors="coerce").fillna(0).astype(int)
        parch = pd.to_numeric(df["Parch"], errors="coerce").fillna(0).astype(int)
        family_size = sibsp + parch + 1

        family_group = pd.Series("Small", index=df.index, dtype="object")
        family_group = family_group.where(family_size > 1, "Alone")
        family_group = family_group.where(family_size <= 4, "Large")

        is_alone = np.where(family_size == 1, "1", "0")
        cabin_clean = df["Cabin"].fillna("").astype(str).str.strip()
        has_cabin = np.where(cabin_clean != "", "1", "0")
        deck = np.where(cabin_clean != "", cabin_clean.str[0].str.upper(), "Unknown")

        pclass_str = pclass_num.apply(lambda v: "Unknown" if pd.isna(v) else str(int(v)))
        sex_str = (
            df["Sex"]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .str.lower()
            .replace("", "unknown")
        )
        embarked_str = (
            df["Embarked"]
            .fillna(self.embarked_mode_)
            .astype(str)
            .str.strip()
            .replace("", self.embarked_mode_)
        )

        result = pd.DataFrame(
            {
                "Pclass": pclass_str,
                "Sex": sex_str,
                "Title": titles.astype(str),
                "AgeBand": _apply_bin_edges(age_filled, self.age_bin_edges_, "Age"),
                "FareBand": _apply_bin_edges(fare_filled, self.fare_bin_edges_, "Fare"),
                "Embarked": embarked_str,
                "FamilyGroup": family_group.astype(str),
                "IsAlone": pd.Series(is_alone, index=df.index, dtype="object").astype(str),
                "HasCabin": pd.Series(has_cabin, index=df.index, dtype="object").astype(str),
                "Deck": pd.Series(deck, index=df.index, dtype="object").astype(str),
            },
            index=df.index,
        )
        return result.loc[:, list(OUTPUT_FEATURES)]

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Trả về tên các đặc trưng rời rạc đầu ra."""
        del input_features
        return np.asarray(OUTPUT_FEATURES, dtype=object)

    def _fill_fare(self, fare: pd.Series, pclass: pd.Series) -> pd.Series:
        fallback = pclass.map(
            lambda c: self.fare_medians_.get(float(c), self.global_fare_median_)
            if pd.notna(c)
            else self.global_fare_median_
        )
        return fare.fillna(fallback).fillna(self.global_fare_median_)

    def _fill_age(self, age: pd.Series, titles: pd.Series, pclass: pd.Series) -> pd.Series:
        if age.notna().all():
            return age
        lookup_values = [
            self.age_group_medians_.get(
                (str(t), float(c)) if pd.notna(c) else ("", np.nan),
                self.age_title_medians_.get(str(t), self.global_age_median_),
            )
            for t, c in zip(titles, pclass, strict=True)
        ]
        fallback = pd.Series(lookup_values, index=age.index, dtype=float)
        return age.fillna(fallback).fillna(self.global_age_median_)
