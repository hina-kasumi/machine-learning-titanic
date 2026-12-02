# Tài liệu giải thích `src/titanic/features.py`

Module [`src/titanic/features.py`](../src/titanic/features.py) chịu trách nhiệm **biến đổi đặc trưng (feature engineering), điền giá trị thiếu (imputation) và rời rạc hóa biến liên tục (discretization/binning)** cho dữ liệu Titanic, sao cho toàn bộ đầu ra là **giá trị rời rạc dạng chuỗi, không còn `NaN`**, sẵn sàng cho thuật toán **Decision Tree ID3 thuần**.

---

## 1. Ý tưởng thiết kế & Bối cảnh bài toán

### 1.1. Tại sao cần `features.py`?
Dữ liệu thô từ `data.py` có 10 cột nhưng chưa thể đưa thẳng vào cây quyết định ID3 vì 3 lý do:
1. **ID3 thuần chỉ chia nhánh trên thuộc tính rời rạc (categorical/discrete):** Các cột số liên tục như `Age` (`22.0`, `34.5`, ...) hay `Fare` (`7.25`, `71.2833`, ...) nếu giữ nguyên sẽ có quá nhiều giá trị khác nhau, làm ID3 chia vụn dữ liệu và overfit nặng.
2. **Nhiều giá trị bị thiếu (`NaN`):** Trong Titanic, cột `Age`, `Fare`, `Embarked`, `Cabin` đều có ô trống. ID3 cần nhãn rõ ràng, không xử lý trực tiếp `NaN`.
3. **Thông tin quý nằm ẩn trong chuỗi thô:**
   - `Name` (ví dụ `"Cumings, Mrs. John Bradley..."`) chứa danh xưng xã hội (`Mrs`, `Mr`, `Miss`, `Master`, ...), phản ánh giới tính, độ tuổi và vai trò gia đình.
   - `SibSp` và `Parch` tách lẻ ít trực quan bằng tổng quy mô gia đình (`FamilyGroup`, `IsAlone`).
   - `Cabin` thiếu rất nhiều nhưng chính việc *có hay không có số cabin* (`HasCabin`) và *chữ cái boong tàu* (`Deck`) lại phản ánh hạng khoang và vị trí thoát hiểm.

### 1.2. Nguyên tắc sống còn: Chống Data Leakage (rò rỉ dữ liệu)
`TitanicDiscretePreprocessor` kế thừa `BaseEstimator` và `TransformerMixin` của `scikit-learn` để tách rạch ròi 2 pha:
- **Pha `fit(X_train)`:** Chỉ học các thống kê (mode của `Embarked`, median của `Fare` và `Age`, các ngưỡng chia bin của `Age` và `Fare`) **trên tập huấn luyện** (hoặc train fold trong cross-validation).
- **Pha `transform(X)`:** Dùng lại nguyên vẹn các thống kê đã lưu ở `fit()` để điền thiếu và chia bin cho tập validation/test. Dù bạn truyền vào `transform()` cả tập 418 dòng hay chỉ **1 dòng đơn lẻ**, kết quả biến đổi của dòng đó vẫn giống hệt nhau vì hoàn toàn không đọc thống kê từ tập test.

---

## 2. Các hằng số (Constants)

| Hằng số | Giá trị | Ý nghĩa |
|---|---|---|
| `COMMON_TITLES` | `{"Mr", "Mrs", "Miss", "Master"}` | 4 danh xưng phổ biến nhất được giữ làm nhãn riêng. |
| `TITLE_ALIASES` | `{"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}` | Bảng quy đổi các danh xưng đồng nghĩa (tiếng Pháp/viết tắt) về nhóm chuẩn. |
| `OUTPUT_FEATURES` | `("Pclass", "Sex", "Title", "AgeBand", "FareBand", "Embarked", "FamilyGroup", "IsAlone", "HasCabin", "Deck")` | Danh sách và thứ tự cố định của **10 đặc trưng rời rạc đầu ra**. |

> **Lưu ý:** Cột thô `Ticket` không nằm trong `OUTPUT_FEATURES`; còn `Name`, `Age`, `Fare`, `SibSp`, `Parch`, `Cabin` được chuyển hóa thành các đặc trưng mới sạch và gọn hơn.

---

## 3. Chi tiết các hàm trợ giúp (Helper Functions)

### 3.1. `extract_title(names: pd.Series) -> pd.Series`

**Ý tưởng:** Trích danh xưng từ cột `Name` (định dạng chuẩn của Titanic là `"Họ, Danh_xưng. Tên"`), chuẩn hóa các biến thể đồng nghĩa và gom các danh xưng hiếm về `"Rare"` để tránh cây ID3 bị phân mảnh thành nhiều nhánh có rất ít mẫu.

**Thuật toán từng bước:**
1. Điền chuỗi rỗng cho `NaN` và ép kiểu chuỗi: `names.fillna("").astype(str)`.
2. Dùng biểu thức chính quy `r",\s*([^\.]+)\."` để lấy phần chữ nằm giữa dấu phẩy `,` (kèm khoảng trắng nếu có) và dấu chấm `.` đầu tiên.
3. Loại bỏ khoảng trắng dư (`.str.strip()`) và thay thế theo `TITLE_ALIASES` (`Mlle` → `Miss`, `Ms` → `Miss`, `Mme` → `Mrs`).
4. Giữ nguyên nếu nằm trong `COMMON_TITLES` (`Mr`, `Mrs`, `Miss`, `Master`), ngược lại (bao gồm danh xưng hiếm như `Dr`, `Rev`, `Col` hoặc tên không khớp mẫu regex) đều gán thành `"Rare"`.

**Ví dụ:**

| Chuỗi `Name` đầu vào | Phần trích regex | Sau `TITLE_ALIASES` | Kết quả cuối |
|---|---|---|---|
| `"Braund, Mr. Owen Harris"` | `"Mr"` | `"Mr"` | `"Mr"` |
| `"Aubart, Mme. Leontine Pauline"` | `"Mme"` | `"Mrs"` | `"Mrs"` |
| `"Sagesser, Mlle. Emma"` | `"Mlle"` | `"Miss"` | `"Miss"` |
| `"Reynaldo, Ms. Encarnacion"` | `"Ms"` | `"Miss"` | `"Miss"` |
| `"Minahan, Dr. William Edward"` | `"Dr"` | `"Dr"` | `"Rare"` |
| `"Name Without Comma"` | `NaN` → `""` | `""` | `"Rare"` |

---

### 3.2. `_compute_quantile_edges(values: pd.Series, n_bins: int) -> np.ndarray`

**Ý tưởng:** Tìm các ngưỡng cắt (bin edges) để chia một biến số liên tục (`Age` hoặc `Fare`) thành `n_bins` nhóm có số lượng phần tử xấp xỉ đều nhau (**quantile binning / equal-frequency binning**).

**Tại sao dùng `-inf` và `+inf` ở hai đầu?**
Nếu dùng `min(train)` và `max(train)` làm biên ngoài, một hành khách trong tập test có giá trị nhỏ hơn `min(train)` hoặc lớn hơn `max(train)` (ví dụ `Age = 99.0` hay `Fare = 9999.0`) sẽ rơi ra ngoài khoảng và biến thành `NaN`. Đặt biên ngoài là `-np.inf` và `+np.inf` đảm bảo **mọi giá trị số hữu hạn ở test/val đều rơi vào một bin hợp lệ**.

**Thuật toán từng bước:**
1. Nếu `n_bins < 1`: ném `ValueError("n_bins phải lớn hơn hoặc bằng 1")`.
2. Ép kiểu số (`pd.to_numeric(..., errors="coerce")`) và loại bỏ `NaN` để lấy tập `clean`.
3. Nếu `clean` rỗng hoặc `n_bins == 1`: trả về `np.array([-np.inf, np.inf])` (tức chỉ có 1 bin duy nhất).
4. Tạo các mốc phân vị nội bộ: `quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]`.
   - Ví dụ `n_bins = 4` → `quantiles = [0.25, 0.5, 0.75]`.
5. Tính các giá trị phân vị và gọi `np.unique(...)` để **loại bỏ mốc trùng nhau** (rất hay xảy ra khi nhiều hành khách có cùng tuổi median sau khi điền thiếu, hoặc cùng giá vé phổ thông).
6. Ghép `[-np.inf]`, mảng mốc nội bộ, và `[+np.inf]`.

**Ví dụ thực tế trên `data/train.csv` (`age_bins=4, fare_bins=4`):**
- `age_bin_edges_` = `[-inf, 21.0, 26.0, 36.75, inf]` → tạo 4 khoảng: `(-inf, 21.0]`, `(21.0, 26.0]`, `(26.0, 36.75]`, `(36.75, inf]`.
- `fare_bin_edges_` = `[-inf, 7.9104, 14.4542, 31.0, inf]` → tạo 4 khoảng: `(-inf, 7.9104]`, `(7.9104, 14.4542]`, `(14.4542, 31.0]`, `(31.0, inf]`.

---

### 3.3. `_apply_bin_edges(values: pd.Series, edges: np.ndarray, prefix: str) -> pd.Series`

**Ý tưởng:** Ánh xạ một cột số thành nhãn rời rạc dạng chuỗi như `"Age_0"`, `"Age_1"`, ... dựa trên mảng ngưỡng `edges` đã học ở `fit()`.

**Thuật toán từng bước:**
1. Tạo danh sách nhãn `labels = [f"{prefix}_{idx}" for idx in range(len(edges) - 1)]`.
2. Gọi `pd.cut(pd.to_numeric(values, errors="coerce"), bins=edges, labels=labels, include_lowest=True)`.
3. Chuyển sang kiểu chuỗi `.astype(str)` và thay thế `"nan"` (nếu còn giá trị không phải số) bằng `f"{prefix}_Unknown"`.

**Ví dụ:** Với `prefix="Age"` và `edges = [-inf, 21.0, 26.0, 36.75, inf]`:
- `22.0` nằm trong `(21.0, 26.0]` → `"Age_1"`
- `38.0` nằm trong `(36.75, inf]` → `"Age_3"`
- `99.0` (outlier ở val/test) nằm trong `(36.75, inf]` → `"Age_3"` (không bị `NaN`)

---

## 4. Chi tiết class `TitanicDiscretePreprocessor`

Class kế thừa `(BaseEstimator, TransformerMixin)` của `scikit-learn`, tương thích hoàn toàn với `Pipeline`, `GridSearchCV`, `clone()`, và `check_is_fitted()`.

### 4.1. Khởi tạo: `__init__(self, age_bins: int = 4, fare_bins: int = 4)`
- `age_bins`: Số nhóm phân vị mong muốn cho `Age` (mặc định `4`).
- `fare_bins`: Số nhóm phân vị mong muốn cho `Fare` (mặc định `4`).
- Chỉ gán trực tiếp tham số lên `self` mà không chỉnh sửa hay tính toán gì trong `__init__` (đúng quy ước của `scikit-learn` để `clone()` hoạt động chuẩn).

---

### 4.2. Học tham số trên tập train: `fit(self, X, y=None)`

**Mục đích:** Học toàn bộ các giá trị dùng để điền thiếu và ngưỡng rời rạc hóa chỉ từ `X` (tập train).

**Luồng xử lý từng bước:**
1. Lưu `self.feature_names_in_` (mảng tên các cột đầu vào). Đây cũng là thuộc tính kết thúc bằng dấu `_` giúp `check_is_fitted(self)` biết đối tượng đã được fit.
2. Chuẩn bị tạm các cột từ `X`: `titles = extract_title(df["Name"])`, ép kiểu số cho `Pclass`, `Age`, `Fare`.
3. **Học mode của `Embarked`:**
   - Lấy giá trị xuất hiện nhiều nhất (`mode`) trên các dòng không thiếu của `Embarked` → lưu vào `self.embarked_mode_` (nếu cột toàn rỗng thì fallback về `"S"`).
4. **Học median của `Fare` (2 tầng):**
   - Tầng dự phòng toàn cục: `self.global_fare_median_` (nếu cột toàn rỗng thì `0.0`).
   - Tầng chi tiết theo hạng vé `Pclass`: `self.fare_medians_` (dict ánh xạ `{pclass: median_fare}`). Lý do: giá vé hạng 1, 2, 3 chênh lệch rất lớn.
5. **Học median của `Age` (3 tầng phân cấp từ chi tiết đến tổng quát):**
   - Tầng 1 (chi tiết nhất): `self.age_group_medians_` — trung vị tuổi theo từng cặp `(Title, Pclass)`. Ví dụ: `"Mr"` hạng 1 thường lớn tuổi hơn `"Mr"` hạng 3; `"Master"` (bé trai) có tuổi nhỏ hơn hẳn `"Mr"`.
   - Tầng 2: `self.age_title_medians_` — trung vị tuổi theo `Title` (dùng khi ở tập val/test gặp cặp `(Title, Pclass)` chưa từng thấy hoặc không có tuổi biết trước ở tập train, ví dụ `("Rare", 3.0)`).
   - Tầng 3: `self.global_age_median_` — trung vị tuổi toàn tập train (fallback `0.0`).
6. **Điền thiếu tạm trên tập train rồi mới học ngưỡng bin:**
   - Gọi `filled_age = self._fill_age(...)` và `filled_fare = self._fill_fare(...)`.
   - Gọi `_compute_quantile_edges` để lưu `self.age_bin_edges_` và `self.fare_bin_edges_`.
   - *Ý nghĩa:* Ngưỡng bin phản ánh phân phối đầy đủ sau khi điền thiếu, nhưng vẫn 100% chỉ sử dụng thông tin của tập train.
7. Trả về `self`.

**Giá trị học được thực tế khi `fit` trên toàn bộ `data/train.csv` (891 dòng):**
- `embarked_mode_`: `"S"`
- `global_fare_median_`: `14.4542`
- `fare_medians_`: `{1.0: 60.2875..., 2.0: 14.25, 3.0: 8.05}`
- `global_age_median_`: `28.0`
- `age_title_medians_`: `{'Master': 3.5, 'Miss': 21.0, 'Mr': 30.0, 'Mrs': 35.0, 'Rare': 48.5}`
- `age_group_medians_` (trích vài nhóm tiêu biểu):
  - `('Master', 3.0): 4.0`, `('Mr', 1.0): 40.0`, `('Mr', 3.0): 26.0`, `('Miss', 1.0): 30.0`, `('Miss', 3.0): 18.0`, ...
  - Chú ý `('Rare', 3.0)` không có trong `age_group_medians_` của `train.csv` → nếu gặp hành khách `Rare` hạng 3 thiếu tuổi, hệ thống sẽ tự lùi về tầng 2 là `age_title_medians_['Rare'] = 48.5`.

---

### 4.3. Các hàm điền thiếu nội bộ: `_fill_fare` và `_fill_age`

- **`_fill_fare(self, fare, pclass)`:**
  - Với mỗi dòng, tra cứu `self.fare_medians_[float(pclass)]`; nếu `pclass` là `NaN` hoặc chưa gặp trong `fare_medians_`, lùi về `self.global_fare_median_`.
  - Điền vào các ô `Fare` bị thiếu (`fare.fillna(fallback).fillna(self.global_fare_median_)`).

- **`_fill_age(self, age, titles, pclass)`:**
  - Đường đi nhanh (fast path): nếu `age.notna().all()` (không có ô thiếu nào), trả về luôn `age`.
  - Ngược lại, với từng cặp `(title, pclass)`:
    1. Thử tra `self.age_group_medians_[(str(t), float(c))]` (nếu `c` không phải `NaN`).
    2. Nếu không thấy, lùi về `self.age_title_medians_.get(str(t), self.global_age_median_)`.
  - Điền vào các ô `Age` bị thiếu và fallback cuối cùng về `self.global_age_median_`.

---

### 4.4. Biến đổi dữ liệu: `transform(self, X) -> pd.DataFrame`

**Luồng xử lý:**
1. Gọi `check_is_fitted(self)`: nếu chưa `fit()`, ném `NotFittedError` ngay.
2. Tạo bản sao `df = X.copy()` để không làm biến đổi DataFrame gốc bên ngoài.
3. Tạo và chuẩn hóa toàn bộ **10 đặc trưng rời rạc** theo bảng quy tắc sau:

| Đặc trưng đầu ra | Nguồn gốc | Cách tính / Quy tắc biến đổi | Ví dụ giá trị đầu ra |
|---|---|---|---|
| `Pclass` | `Pclass` | Ép số rồi chuyển chuỗi nguyên `"1"`, `"2"`, `"3"`; nếu thiếu → `"Unknown"`. | `"1"`, `"3"`, `"Unknown"` |
| `Sex` | `Sex` | Điền `"Unknown"`, bỏ khoảng trắng, viết thường; chuỗi rỗng → `"unknown"`. | `"male"`, `"female"` |
| `Title` | `Name` | Gọi `extract_title(df["Name"])`. | `"Mr"`, `"Mrs"`, `"Miss"`, `"Master"`, `"Rare"` |
| `AgeBand` | `Age`, `Name`, `Pclass` | Điền thiếu bằng `_fill_age`, sau đó rời rạc hóa theo `self.age_bin_edges_`. | `"Age_0"`, `"Age_1"`, `"Age_2"`, `"Age_3"` |
| `FareBand` | `Fare`, `Pclass` | Điền thiếu bằng `_fill_fare`, sau đó rời rạc hóa theo `self.fare_bin_edges_`. | `"Fare_0"`, `"Fare_1"`, `"Fare_2"`, `"Fare_3"` |
| `Embarked` | `Embarked` | Điền `NaN` và chuỗi rỗng (sau `strip()`) bằng `self.embarked_mode_`. | `"S"`, `"C"`, `"Q"` |
| `FamilyGroup` | `SibSp`, `Parch` | `family_size = SibSp + Parch + 1` (thiếu coi như `0`): `<= 1` → `"Alone"`, `2..4` → `"Small"`, `> 4` → `"Large"`. | `"Alone"`, `"Small"`, `"Large"` |
| `IsAlone` | `SibSp`, `Parch` | `"1"` nếu `family_size == 1`, ngược lại `"0"`. | `"1"`, `"0"` |
| `HasCabin` | `Cabin` | `"1"` nếu `Cabin` sau `strip()` khác rỗng, ngược lại `"0"`. | `"1"`, `"0"` |
| `Deck` | `Cabin` | Ký tự đầu in hoa của `Cabin` nếu khác rỗng (ví dụ `"C85"` → `"C"`), ngược lại `"Unknown"`. | `"C"`, `"E"`, `"Unknown"` |

4. Đóng gói thành `pd.DataFrame` giữ nguyên `index=df.index`, và chọn đúng thứ tự cột `OUTPUT_FEATURES`.

---

### 4.5. `get_feature_names_out(self, input_features=None) -> np.ndarray`
- Trả về mảng `np.asarray(OUTPUT_FEATURES, dtype=object)` (10 tên cột đầu ra) để đáp ứng giao diện chuẩn của `scikit-learn` (ví dụ khi gọi `pipeline[:-1].get_feature_names_out()`).

---

## 5. Ví dụ minh họa cụ thể (Đầu vào → Đầu ra)

Dưới đây là kết quả thực tế khi fit `TitanicDiscretePreprocessor(age_bins=4, fare_bins=4)` trên `data/train.csv` và biến đổi 6 hành khách đầu tiên:

**Dữ liệu thô đầu vào (`X_train.head(6)`):**

| Index | Pclass | Name | Sex | Age | SibSp | Parch | Fare | Cabin | Embarked |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 3 | Braund, Mr. Owen Harris | male | 22.0 | 1 | 0 | 7.25 | `NaN` | S |
| 1 | 1 | Cumings, Mrs. John Bradley (...) | female | 38.0 | 1 | 0 | 71.2833 | C85 | C |
| 2 | 3 | Heikkinen, Miss. Laina | female | 26.0 | 0 | 0 | 7.925 | `NaN` | S |
| 3 | 1 | Futrelle, Mrs. Jacques Heath (...) | female | 35.0 | 1 | 0 | 53.1 | C123 | S |
| 4 | 3 | Allen, Mr. William Henry | male | 35.0 | 0 | 0 | 8.05 | `NaN` | S |
| 5 | 3 | Moran, Mr. James | male | `NaN` | 0 | 0 | 8.4583 | `NaN` | Q |

**Dữ liệu rời rạc đầu ra sau `transform()`:**

| Index | Pclass | Sex | Title | AgeBand | FareBand | Embarked | FamilyGroup | IsAlone | HasCabin | Deck |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `"3"` | `"male"` | `"Mr"` | `"Age_1"` | `"Fare_0"` | `"S"` | `"Small"` | `"0"` | `"0"` | `"Unknown"` |
| 1 | `"1"` | `"female"` | `"Mrs"` | `"Age_3"` | `"Fare_3"` | `"C"` | `"Small"` | `"0"` | `"1"` | `"C"` |
| 2 | `"3"` | `"female"` | `"Miss"` | `"Age_1"` | `"Fare_1"` | `"S"` | `"Alone"` | `"1"` | `"0"` | `"Unknown"` |
| 3 | `"1"` | `"female"` | `"Mrs"` | `"Age_2"` | `"Fare_3"` | `"S"` | `"Small"` | `"0"` | `"1"` | `"C"` |
| 4 | `"3"` | `"male"` | `"Mr"` | `"Age_2"` | `"Fare_1"` | `"S"` | `"Alone"` | `"1"` | `"0"` | `"Unknown"` |
| 5 | `"3"` | `"male"` | `"Mr"` | `"Age_1"` | `"Fare_1"` | `"Q"` | `"Alone"` | `"1"` | `"0"` | `"Unknown"` |

**Giải thích nhanh từng điểm thú vị trong bảng trên:**
- **Hành khách 0:** `SibSp=1, Parch=0` → `family_size = 2` → `FamilyGroup = "Small"`, `IsAlone = "0"`. Giá vé `7.25 <= 7.9104` nên vào `"Fare_0"`.
- **Hành khách 1:** Có `Cabin = "C85"` → `HasCabin = "1"`, `Deck = "C"`. Tuổi `38.0 > 36.75` → `"Age_3"`.
- **Hành khách 5 (`Moran, Mr. James`):** Bị thiếu `Age` (`NaN`), có `Title = "Mr"` và `Pclass = 3`. Bộ tiền xử lý tra cứu `age_group_medians_[("Mr", 3.0)] = 26.0`, rồi xếp `26.0` vào khoảng `(21.0, 26.0]` → `"Age_1"`.

**Cách dùng điển hình trong Pipeline:**

```python
from sklearn.pipeline import Pipeline
from titanic.data import load_train_data
from titanic.features import TitanicDiscretePreprocessor

x_train, y_train = load_train_data("data")

preprocessor = TitanicDiscretePreprocessor(age_bins=4, fare_bins=4)
x_train_discrete = preprocessor.fit_transform(x_train)

# Hoặc gắn trực tiếp vào Pipeline của scikit-learn để tránh data leakage khi chạy CV:
# pipe = Pipeline([("prep", TitanicDiscretePreprocessor()), ("clf", ...)])
```
