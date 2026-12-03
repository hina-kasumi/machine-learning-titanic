# Tài liệu giải thích `src/titanic/features.py`

Module [`src/titanic/features.py`](../src/titanic/features.py) thực hiện **feature engineering và rời rạc hóa (discretization)** dữ liệu hành khách Titanic từ bảng đặc trưng thô thành 10 cột phân loại dạng chuỗi phục vụ thuật toán cây quyết định ID3, đồng thời đảm bảo mọi tham số thống kê chỉ được học trên tập `train` để tránh data leakage.

---

## 1. Mục đích tổng quan & Luồng xử lý

- **Bài toán & mục đích:**
  - **Đầu vào:** `pd.DataFrame` chứa 10 cột thô do [`load_train_data`](../src/titanic/data.py) hoặc [`load_test_data`](../src/titanic/data.py) trả về (`Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`).
  - **Xử lý:** Trích xuất đặc trưng mới (`Title`, `FamilyGroup`, `IsAlone`, `HasCabin`, `Deck`), điền giá trị thiếu (`Age`, `Fare`, `Embarked`), rời rạc hóa biến liên tục (`Age` → `AgeBand`, `Fare` → `FareBand`) theo ngưỡng quantile, và chuẩn hóa toàn bộ cột đầu ra về kiểu chuỗi.
  - **Đầu ra:** `pd.DataFrame` gồm đúng 10 cột rời rạc trong `OUTPUT_FEATURES`, không còn `NaN` (khi các cột được điền thiếu đúng quy trình).

- **Luồng xử lý tổng quát:**

```text
                    ┌───────────────────────────────────────────────────────────┐
                    │         TitanicDiscretePreprocessor (Pipeline)            │
                    └───────────────────────────────────────────────────────────┘
                                        │                       │
                                      fit(X)               transform(X)
                                        ▼                       ▼
  X_train ──▶ extract_title(Name)                    check_is_fitted(self)
          ──▶ học mode(Embarked)                                │
          ──▶ học median(Fare) theo Pclass                      ▼
          ──▶ học median(Age) theo (Title, Pclass)   extract_title(Name)
          ──▶ _fill_age() & _fill_fare()                        │
          ──▶ _compute_quantile_edges() ──▶ lưu edges_ ─────────┼──▶ _fill_age() & _fill_fare()
                                                                ├──▶ _apply_bin_edges() -> AgeBand, FareBand
                                                                ├──▶ FamilyGroup, IsAlone, HasCabin, Deck
                                                                └──▶ chuẩn hóa Pclass, Sex, Embarked
                                                                                │
                                                                                ▼
                                                                  DataFrame 10 cột (OUTPUT_FEATURES)
```

- **Tóm tắt từng chặng:**
  1. **Chặng 1 — Học thống kê trên `train` (`fit`):** Trích `Title`, tính mode của `Embarked`, tính các bảng trung vị phân tầng cho `Fare` và `Age`, điền thiếu tạm thời trên chính tập `train` rồi tính ngưỡng cắt quantile cho `Age` và `Fare`.
  2. **Chặng 2 — Biến đổi dữ liệu (`transform`):** Dùng các bảng trung vị, mode và ngưỡng bin đã lưu từ bước `fit` để điền thiếu, tạo đặc trưng gia đình/cabin, rời rạc hóa `AgeBand`/`FareBand` và trả về đúng 10 cột chuỗi.

---

## 2. Hằng số cấp module

| Tên | Giá trị | Ý nghĩa |
|---|---|---|
| `COMMON_TITLES` | `{"Mr", "Mrs", "Miss", "Master"}` | Tập 4 danh xưng phổ biến được giữ nguyên tên sau khi trích xuất từ `Name`; mọi danh xưng khác bị gộp thành `"Rare"`. |
| `TITLE_ALIASES` | `{"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}` | Bảng ánh xạ các danh xưng tiếng Pháp hoặc viết tắt ít gặp về nhóm phổ biến tương đương trước khi lọc theo `COMMON_TITLES`. |
| `OUTPUT_FEATURES` | `("Pclass", "Sex", "Title", "AgeBand", "FareBand", "Embarked", "FamilyGroup", "IsAlone", "HasCabin", "Deck")` | Danh sách và thứ tự cố định 10 cột rời rạc đầu ra của `TitanicDiscretePreprocessor.transform`. |

---

## 3. Chi tiết từng thành phần

### 3.1. `extract_title(names)`

- **Mục đích:** Nhận cột `Name` (`pd.Series`) → trích xuất danh xưng nằm giữa dấu phẩy và dấu chấm, chuẩn hóa các biến thể viết tắt rồi gộp danh xưng hiếm thành `"Rare"` → trả về `pd.Series` chuỗi.
- **Luồng đi trong hàm:** `Chuyển chuỗi & trích regex → Xóa khoảng trắng & đổi alias → Giữ COMMON_TITLES, còn lại gán "Rare"`.
- **Tham số chính:**
  - `names` (`pd.Series`): Cột tên hành khách (có thể chứa `None`/`NaN` hoặc chuỗi không đúng mẫu chuẩn).

**Giải thích từng đoạn code & lý do thiết kế tại chỗ:**

1. **Đoạn 1 — Chuẩn hóa đầu vào và trích danh xưng bằng regex (dòng 32–34):**
   - `names.fillna("").astype(str).str.extract(r",\s*([^\.]+)\.", expand=False)`
   - Điền `""` cho giá trị thiếu rồi ép kiểu chuỗi trước khi dùng biểu thức chính quy `,\s*([^\.]+)\.` để bắt phần chữ ngay sau dấu `,` (bỏ qua khoảng trắng sau dấu phẩy) cho đến trước dấu `.` đầu tiên.
   - `expand=False` giúp trả về `pd.Series` 1 chiều thay vì `pd.DataFrame` 1 cột.

2. **Đoạn 2 — Chuẩn hóa alias và gộp nhóm hiếm (dòng 35–36):**
   - `extracted.fillna("").str.strip().replace(TITLE_ALIASES)` biến các chuỗi không khớp regex (đang là `NaN`) thành `""`, cắt khoảng trắng dư hai đầu và thay `"Mlle"`, `"Ms"` → `"Miss"`, `"Mme"` → `"Mrs"`.
   - `normalized.where(normalized.isin(COMMON_TITLES), "Rare")` giữ lại 4 danh xưng trong `COMMON_TITLES`, mọi giá trị còn lại (gồm cả `"Dr"`, `"Rev"`, hoặc `""` khi không trích được) đều đổi thành `"Rare"`.
   - *Lý do thiết kế:* Dữ liệu Titanic có nhiều danh xưng xuất hiện rất ít lần; gộp chúng thành `"Rare"` giúp tránh phân mảnh nhánh quá nhỏ khi cây ID3 chia theo `Title`. *(Suy đoán dựa trên mục tiêu rời rạc hóa cho ID3 ở docstring đầu file.)*

**Lưu ý / Trường hợp biên (quan sát từ code/test):**
- Tên không có dấu phẩy hoặc không có dấu chấm sau danh xưng (như `"Name Without Comma"`) hoặc giá trị `None`/`NaN` đều không khớp regex và cho kết quả `"Rare"`.

**Ví dụ Input → Output mẫu:**

| Trường hợp | Input mẫu (`names`) | Trung gian (`extracted` → `normalized`) | Output mẫu |
|---|---|---|---|
| Chuẩn phổ biến | `"Braund, Mr. Owen Harris"` | `"Mr"` → `"Mr"` | `"Mr"` |
| Alias tiếng Pháp | `"Aubart, Mme. Leontine Pauline"` | `"Mme"` → `"Mrs"` | `"Mrs"` |
| Alias viết tắt | `"Sagesser, Mlle. Emma"` | `"Mlle"` → `"Miss"` | `"Miss"` |
| Danh xưng ít gặp | `"Minahan, Dr. William Edward"` | `"Dr"` → `"Dr"` | `"Rare"` |
| Thiếu dấu phẩy / `None` | `"Name Without Comma"` / `None` | `NaN` → `""` | `"Rare"` |

---

### 3.2. `_compute_quantile_edges(values, n_bins)`

- **Mục đích:** Nhận một `pd.Series` số (như `Age` hoặc `Fare`) và số lượng bin mong muốn `n_bins` → tính mảng mốc chia bin theo phân vị (quantile) có hai biên `-inf` và `+inf` → trả về `np.ndarray`.
- **Luồng đi trong hàm:** `Kiểm tra n_bins ≥ 1 → Ép số & bỏ NaN → Xử lý biên (rỗng / 1 bin) → Tính quantile nội tại & lọc trùng → Ghép -inf và +inf`.
- **Tham số chính:**
  - `values` (`pd.Series`): Chuỗi giá trị cần chia khoảng.
  - `n_bins` (`int`): Số lượng khoảng chia mong muốn (phải `>= 1`).

**Giải thích từng đoạn code & lý do thiết kế tại chỗ:**

1. **Đoạn 1 — Kiểm tra tham số và làm sạch dữ liệu (dòng 39–43):**
   - Nếu `n_bins < 1`, ném `ValueError("n_bins phải lớn hơn hoặc bằng 1")`.
   - `pd.to_numeric(values, errors="coerce").dropna()` chuyển dữ liệu sang số, biến giá trị không hợp lệ thành `NaN` rồi loại bỏ `NaN`.
   - Nếu `clean.empty` hoặc `n_bins == 1`, trả về ngay `np.array([-np.inf, np.inf], dtype=float)` (tức chỉ có 1 bin bao trùm toàn bộ trục số).

2. **Đoạn 2 — Tính mốc phân vị nội tại và ghép hai đầu vô cực (dòng 45–47):**
   - `np.linspace(0.0, 1.0, n_bins + 1)[1:-1]` tạo các mức phân vị bên trong (ví dụ với `n_bins = 4`, mảng là `[0.25, 0.5, 0.75]`; với `n_bins = 3`, mảng là `[0.3333..., 0.6666...]`).
   - `np.unique(np.quantile(..., quantiles))` tính giá trị ngưỡng tương ứng và **loại bỏ mốc trùng lặp** (xảy ra khi dữ liệu có nhiều giá trị giống nhau, ví dụ nhiều hành khách có cùng giá vé).
   - *Lý do thiết kế:*
     - Dùng `np.unique` để tránh lỗi `Bin edges must be unique` khi truyền vào `pd.cut`, đồng nghĩa số bin thực tế có thể ít hơn `n_bins` nếu dữ liệu bị lặp nhiều.
     - Gắn `-np.inf` ở đầu và `np.inf` ở cuối để các giá trị ngoại lai (nhỏ hơn min hoặc lớn hơn max của tập `train`, ví dụ `Age=99.0` hoặc `Fare=9999.0` trong tập validation/test) luôn rơi vào bin đầu hoặc bin cuối thay vì thành `NaN`. *(Được xác nhận trực tiếp trong `test_preprocessor_prevents_data_leakage_from_val_or_test`.)*

**Lưu ý / Trường hợp biên (quan sát từ code/test):**
- Khi `values` toàn `NaN` hoặc chuỗi không ép số được (`clean.empty == True`), hàm không báo lỗi mà trả về `[-inf, inf]`.
- Khi `n_bins < 1`, hàm ném `ValueError`.

**Ví dụ Input → Output mẫu:**

| Trường hợp | Input mẫu (`values`, `n_bins`) | `interior` sau `np.unique` | Output mẫu (`edges`) |
|---|---|---|---|
| Dữ liệu đều | `[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]`, `n_bins=3` | `[26.6667, 43.3333]` | `[-inf, 26.666666666666664, 43.33333333333333, inf]` |
| Dữ liệu lặp nhiều | `[10.0, 10.0, 10.0, 50.0]`, `n_bins=3` | `[10.0]` (2 mốc 1/3 và 2/3 trùng nhau) | `[-inf, 10.0, inf]` |
| 1 bin | `[10.0, 20.0, 30.0]`, `n_bins=1` | *(bỏ qua)* | `[-inf, inf]` |
| Rỗng / toàn lỗi | `[np.nan, "abc"]`, `n_bins=4` | *(bỏ qua)* | `[-inf, inf]` |

---

### 3.3. `_apply_bin_edges(values, edges, prefix)`

- **Mục đích:** Nhận chuỗi số `values`, mảng mốc `edges` đã học và tiền tố `prefix` (như `"Age"` hoặc `"Fare"`) → gán từng phần tử vào nhãn bin `"<prefix>_0"`, `"<prefix>_1"`, ... → trả về `pd.Series`.
- **Luồng đi trong hàm:** `Sinh danh sách nhãn → Cắt bin bằng pd.cut → Chuyển kiểu chuỗi & thử thay "nan"`.
- **Tham số chính:**
  - `values` (`pd.Series`): Chuỗi giá trị cần rời rạc hóa.
  - `edges` (`np.ndarray`): Mảng mốc tăng dần gồm `k + 1` phần tử (tạo ra `k` khoảng).
  - `prefix` (`str`): Tiền tố đặt tên nhãn (ví dụ `"Age"` → `"Age_0"`, `"Age_1"`...).

**Giải thích từng đoạn code & lý do thiết kế tại chỗ:**

1. **Đoạn 1 — Tạo nhãn và gán bin với `pd.cut` (dòng 52–58):**
   - `labels = [f"{prefix}_{idx}" for idx in range(len(edges) - 1)]` tạo đúng `len(edges) - 1` nhãn tương ứng với số khoảng giữa các cặp mốc liên tiếp.
   - `pd.cut(pd.to_numeric(values, errors="coerce"), bins=edges, labels=labels, include_lowest=True)` phân loại từng giá trị vào khoảng `(edges[i], edges[i+1]]` (riêng khoảng đầu đóng cả biên trái nhờ `include_lowest=True`).

2. **Đoạn 2 — Ép chuỗi và xử lý giá trị `NaN` (dòng 59):**
   - `binned.astype(str).replace("nan", f"{prefix}_Unknown")`.
   - *Lý do thiết kế:* Chuyển kết quả `Categorical` của `pd.cut` sang chuỗi thường để đồng nhất với các đặc trưng phân loại khác cho ID3, và dự phòng fallback về `f"{prefix}_Unknown"` nếu có giá trị bị `NaN`. *(Suy đoán: câu lệnh `.replace("nan", ...)` được viết theo hành vi của pandas cũ khi `astype(str)` biến `NaN` thành chuỗi `"nan"`.)*

**Lưu ý / Trường hợp biên (quan sát thực tế khi chạy trên `pandas 3.1.1`):**
- Trong môi trường dự án dùng `pandas 3.1.1` (kiểu `str` / StringDtype mặc định cho chuỗi), `binned.astype(str)` giữ nguyên các ô thiếu là giá trị missing `NaN` chứ **không** biến thành chuỗi `"nan"`. Do đó nếu truyền trực tiếp `NaN` hoặc chuỗi không hợp lệ (như `"bad"`) vào `_apply_bin_edges`, kết quả ở các vị trí đó vẫn là `NaN` chứ không thành `"Age_Unknown"`.
- Trong luồng bình thường của `TitanicDiscretePreprocessor.transform`, `Age` và `Fare` luôn được điền thiếu trước bởi `_fill_age` và `_fill_fare` nên không có `NaN` nào đi vào `_apply_bin_edges`.

**Ví dụ Input → Output mẫu (với `edges = [-inf, 20.0, 40.0, inf]`, `prefix = "Age"`):**

| Trường hợp | Input mẫu (`values`) | Khoảng rơi vào | Output mẫu (`pandas 3.1.1`) |
|---|---|---|---|
| Khoảng đầu | `5.0` | `(-inf, 20.0]` | `"Age_0"` |
| Đúng mốc biên | `20.0` | `(-inf, 20.0]` | `"Age_0"` |
| Khoảng giữa | `35.0` | `(20.0, 40.0]` | `"Age_1"` |
| Khoảng cuối | `100.0` | `(40.0, inf]` | `"Age_2"` |
| `NaN` / chuỗi lỗi | `np.nan` / `"bad"` | *(không thuộc bin)* | `NaN` (`pd.NA` / missing trong `dtype: str`) |

---

### 3.4. Class `TitanicDiscretePreprocessor`

- **Ý tưởng & vai trò:** Đóng gói toàn bộ quy trình tiền xử lý, điền thiếu và rời rạc hóa đặc trưng Titanic thành một **scikit-learn transformer** chuẩn (kế thừa `BaseEstimator` và `TransformerMixin`). Nhờ kế thừa này, class hỗ trợ `fit_transform()`, `clone()`, `get_params()`/`set_params()` và gắn trực tiếp vào `sklearn.pipeline.Pipeline` khi cross-validation, đảm bảo tách biệt hoàn toàn pha `fit` (trên `train`) và `transform` (trên `val`/`test`).

- **Thuộc tính trạng thái được học sau `fit`:**

| Thuộc tính | Kiểu dữ liệu | Ý nghĩa |
|---|---|---|
| `feature_names_in_` | `np.ndarray` | Danh sách tên các cột đầu vào lúc `fit` (theo quy ước scikit-learn). |
| `embarked_mode_` | `str` | Giá trị phổ biến nhất của `Embarked` trên `train` (mặc định `"S"` nếu cột rỗng). |
| `global_fare_median_` | `float` | Trung vị toàn cục của `Fare` trên `train` (mặc định `0.0` nếu toàn `NaN`). |
| `fare_medians_` | `dict[float, float]` | Trung vị `Fare` theo từng `Pclass`. |
| `global_age_median_` | `float` | Trung vị toàn cục của `Age` trên `train` (mặc định `0.0` nếu toàn `NaN`). |
| `age_title_medians_` | `dict[str, float]` | Trung vị `Age` theo từng `Title`. |
| `age_group_medians_` | `dict[tuple[str, float], float]` | Trung vị `Age` theo cặp `(Title, Pclass)`. |
| `age_bin_edges_` | `np.ndarray` | Mảng ngưỡng cắt quantile của `Age` (sau khi đã điền thiếu trên `train`). |
| `fare_bin_edges_` | `np.ndarray` | Mảng ngưỡng cắt quantile của `Fare` (sau khi đã điền thiếu trên `train`). |

---

#### 3.4.1. `__init__(self, age_bins=4, fare_bins=4)`

- **Mục đích:** Khởi tạo siêu tham số số lượng bin cho `Age` và `Fare`.
- **Luồng đi trong phương thức:** `Gán trực tiếp self.age_bins và self.fare_bins`.
- **Tham số chính:**
  - `age_bins` (`int`, mặc định `4`): Số khoảng rời rạc hóa mong muốn cho `Age`.
  - `fare_bins` (`int`, mặc định `4`): Số khoảng rời rạc hóa mong muốn cho `Fare`.

**Giải thích code & lý do thiết kế:**
- Chỉ gán nguyên tên tham số `self.age_bins = age_bins` và `self.fare_bins = fare_bins` mà không biến đổi hay validate trong `__init__`.
- *Lý do thiết kế:* Tuân thủ quy ước của `sklearn.base.BaseEstimator` để `sklearn.base.clone()` và `GridSearchCV` có thể đọc/đặt lại đúng tham số khởi tạo.

**Ví dụ Input → Output mẫu:**

```python
# Input
prep = TitanicDiscretePreprocessor(age_bins=3, fare_bins=4)

# Output (thuộc tính cấu hình trước khi fit)
# prep.age_bins == 3
# prep.fare_bins == 4
```

---

#### 3.4.2. `fit(self, X, y=None)`

- **Mục đích:** Học toàn bộ giá trị điền thiếu và mốc rời rạc hóa từ tập `train` `X`, lưu vào các thuộc tính có hậu tố `_` rồi trả về chính `self`.
- **Luồng đi trong phương thức:** `Sao chép X & lưu tên cột → Trích Title & ép kiểu số → Học mode Embarked → Học các bảng median Fare & Age → Điền thiếu tạm trên train → Tính age_bin_edges_ & fare_bin_edges_ → Trả về self`.
- **Tham số chính:**
  - `X` (`pd.DataFrame`): Dữ liệu đặc trưng tập `train`.
  - `y` (`pd.Series | None`, mặc định `None`): Nhãn mục tiêu (bỏ qua, giữ chữ ký chuẩn scikit-learn).

**Giải thích từng đoạn code & lý do thiết kế tại chỗ:**

1. **Đoạn 1 — Chuẩn bị dữ liệu an toàn và lưu metadata (dòng 110–116):**
   - `del y` khẳng định không dùng nhãn để tránh target leakage.
   - Lưu `self.feature_names_in_`, trích `titles = extract_title(X["Name"])`, và ép kiểu số cho `Pclass`, `Age`, `Fare` với `errors="coerce"`.

2. **Đoạn 2 — Học `embarked_mode_` trong `_fit_imputers` (dòng 175–178):**
   - Lấy giá trị xuất hiện nhiều nhất (`mode()`) của `embarked.dropna().astype(str)`. Nếu cột toàn `NaN` thì fallback về `"S"`.
   - *Lý do thiết kế:* `Embarked` là biến phân loại chỉ thiếu rất ít dòng; chọn `"S"` làm fallback vì Southampton là cảng phổ biến nhất trong bài toán Titanic. *(Suy đoán về lý do chọn hằng số `"S"`.)*

3. **Đoạn 3 — Học `global_fare_median_` và `fare_medians_` theo `Pclass` (dòng 180–186):**
   - Tính trung vị `Fare` chung (`0.0` nếu rỗng) và trung vị `Fare` theo từng hạng vé `Pclass`.
   - *Lý do thiết kế:* Giá vé giữa hạng 1, 2, 3 chênh lệch rất lớn, nên điền thiếu `Fare` theo `Pclass` sát thực tế hơn dùng trung vị toàn bộ tàu.

4. **Đoạn 4 — Học 3 tầng trung vị cho `Age` (dòng 188–198):**
   - `global_age_median_`: trung vị tuổi toàn tập `train` (fallback `0.0`).
   - `age_title_medians_`: trung vị tuổi theo `Title` (ví dụ `Master` là bé trai nên tuổi nhỏ hơn hẳn `Mr`).
   - `age_group_medians_`: trung vị tuổi theo cặp `(Title, Pclass)`.
   - *Lý do thiết kế:* Tuổi phụ thuộc mạnh vào cả danh xưng (`Title`) lẫn tầng lớp vé (`Pclass`, hành khách hạng 1 thường lớn tuổi hơn hạng 3 ở cùng danh xưng), đồng thời vẫn có tầng fallback theo `Title` và toàn cục nếu một tổ hợp `(Title, Pclass)` hiếm không có dữ liệu tuổi hợp lệ trên `train`.

5. **Đoạn 5 — Điền thiếu trên `train` rồi mới tính ngưỡng rời rạc hóa (dòng 120–124):**
   - Gọi `self._fill_age(age, titles, pclass)` và `self._fill_fare(fare, pclass)` trước khi gọi `_compute_quantile_edges(..., self.age_bins)` và `_compute_quantile_edges(..., self.fare_bins)`.
   - *Lý do thiết kế:* Khi `transform` chạy, `Age` và `Fare` được điền thiếu trước rồi mới cắt bin; tính ngưỡng quantile trên dữ liệu đã điền thiếu giúp phân bố các bin ở `fit` nhất quán với dữ liệu thực sự đi qua `_apply_bin_edges` ở `transform`.

**Lưu ý / Trường hợp biên:**
- `df["Embarked"].dropna().astype(str).mode()` không gọi `.str.strip()` trước khi tính `mode()`, khác với `transform()` có `.str.strip()` và đổi `""` thành `self.embarked_mode_`.
- Nếu `X` có tất cả `Age` hoặc `Fare` là `NaN`, trung vị toàn cục sẽ là `0.0` và mảng edges tương ứng là `[-inf, 0.0, inf]` (vì các giá trị sau điền đều bằng `0.0`).

**Ví dụ Input → Output mẫu (với `age_bins=3, fare_bins=3` trên 5 dòng train mẫu):**

```python
# Input: df_train (5 dòng)
# Row 0: Pclass=1, Name="A, Mr. One",     Age=40.0, Fare=100.0, Embarked="C"
# Row 1: Pclass=1, Name="B, Mr. Two",     Age=50.0, Fare=200.0, Embarked="C"
# Row 2: Pclass=2, Name="C, Mrs. Three",  Age=30.0, Fare=30.0,  Embarked="S"
# Row 3: Pclass=3, Name="D, Master. Four",Age=5.0,  Fare=15.0,  Embarked="S"
# Row 4: Pclass=3, Name="E, Miss. Five",  Age=18.0, Fare=8.0,   Embarked="Q"

prep = TitanicDiscretePreprocessor(age_bins=3, fare_bins=3).fit(df_train)

# Output (các thuộc tính học được trên prep):
# prep.embarked_mode_      == "C"   # mode() chọn "C" đầu tiên khi "C" và "S" cùng tần suất 2
# prep.global_fare_median_ == 30.0
# prep.fare_medians_       == {1.0: 150.0, 2.0: 30.0, 3.0: 11.5}
# prep.global_age_median_  == 30.0
# prep.age_title_medians_  == {"Master": 5.0, "Miss": 18.0, "Mr": 45.0, "Mrs": 30.0}
# prep.age_group_medians_  == {("Master", 3.0): 5.0, ("Miss", 3.0): 18.0, ("Mr", 1.0): 45.0, ("Mrs", 2.0): 30.0}
# prep.age_bin_edges_      == [-inf, 22.0, 36.666666666666664, inf]
# prep.fare_bin_edges_     == [-inf, 20.0, 76.66666666666666, inf]
```

---

#### 3.4.3. `transform(self, X)`

- **Mục đích:** Biến đổi bảng dữ liệu `X` thành `pd.DataFrame` chứa đúng 10 đặc trưng rời rạc dạng chuỗi theo đúng thứ tự `OUTPUT_FEATURES`, chỉ sử dụng thống kê đã học từ `fit`.
- **Luồng đi trong phương thức:** `Kiểm tra đã fit → Trích Title & điền thiếu Age/Fare → Tạo FamilyGroup & IsAlone → Tạo HasCabin & Deck → Chuẩn hóa Pclass, Sex, Embarked → Cắt AgeBand & FareBand → Lọc và trả về 10 cột OUTPUT_FEATURES`.
- **Tham số chính:**
  - `X` (`pd.DataFrame`): Dữ liệu đầu vào (`train`, `validation` hoặc `test`).

**Giải thích từng đoạn code & lý do thiết kế tại chỗ:**

1. **Đoạn 1 — Kiểm tra trạng thái fit và điền thiếu `Age`, `Fare` (dòng 128–137):**
   - `check_is_fitted(self)` kiểm tra các thuộc tính hậu tố `_` đã tồn tại chưa; nếu chưa gọi `fit`, ném `NotFittedError`.
   - Trích `titles = extract_title(X["Name"])`, ép `pclass_num` sang số, rồi gọi `self._fill_age(...)` và `self._fill_fare(...)`.
   - *Lý do thiết kế:* Không tính bất kỳ thống kê nào từ `X` khi `transform`, nên biến đổi cả lô hay từng dòng riêng lẻ luôn cho kết quả giống hệt nhau (chống data leakage từ `val`/`test`).

2. **Đoạn 2 — Tạo đặc trưng gia đình qua `_build_family_features` (dòng 75–85, 139):**
   - Ép `SibSp`, `Parch` sang số nguyên, giá trị thiếu điền `0`, rồi tính `family_size = sibsp + parch + 1` (cộng `1` cho chính hành khách).
   - Khởi tạo `family_group` toàn `"Small"`, sau đó dùng `.where(family_size > 1, "Alone")` (những dòng `<= 1` thành `"Alone"`) và `.where(family_size <= 4, "Large")` (những dòng `> 4` thành `"Large"`). Kết quả chia 3 mức: `1` → `"Alone"`, `2..4` → `"Small"`, `>= 5` → `"Large"`.
   - `is_alone = pd.Series(np.where(family_size == 1, "1", "0"), index=df.index)`.

3. **Đoạn 3 — Tạo đặc trưng cabin qua `_build_cabin_features` (dòng 88–96, 140):**
   - `cabin_clean = cabin.fillna("").astype(str).str.strip()`: đồng nhất `None`/`NaN`, `""` và chuỗi toàn khoảng trắng về `""`.
   - `has_cabin`: `"1"` nếu `cabin_clean != ""`, ngược lại `"0"`.
   - `deck`: lấy ký tự đầu tiên viết hoa (`cabin_clean.str[0].str.upper()`) nếu có cabin (ví dụ `"b12"` → `"B"`, `"C85"` → `"C"`), ngược lại gán `"Unknown"`.
   - *Lý do thiết kế:* Cột `Cabin` thiếu rất nhiều và mỗi số phòng cụ thể quá rời rạc; chỉ giữ lại thông tin có cabin hay không (`HasCabin`) và tầng boong (`Deck`) giúp giảm nhiễu và giữ số nhánh hợp lý cho ID3. *(Suy đoán dựa trên đặc trưng cột `Cabin` và thiết kế cho ID3.)*

4. **Đoạn 4 — Chuẩn hóa `Pclass`, `Sex`, `Embarked` qua `_clean_text_column` (dòng 64–72, 141–152):**
   - `pclass_str`: nếu `NaN` trả về `"Unknown"`, ngược lại ép `int(v)` rồi `str(...)` (tránh trường hợp số thực như `1.0` thành `"1.0"`).
   - `Sex`: gọi `_clean_text_column(X["Sex"], "Unknown", lowercase=True)` (`NaN` → `"Unknown"`, cắt khoảng trắng, hạ chữ thường, chuỗi rỗng `""` → `"unknown"`).
   - `Embarked`: gọi `_clean_text_column(X["Embarked"], self.embarked_mode_)` (`NaN` → `self.embarked_mode_`, cắt khoảng trắng, chuỗi rỗng `""` → `self.embarked_mode_`).

5. **Đoạn 5 — Gộp bảng kết quả, rời rạc hóa `AgeBand`/`FareBand` và sắp xếp cột (dòng 145–160):**
   - Tạo `result` với `index=df.index` để giữ nguyên chỉ số dòng của `X`, gọi `_apply_bin_edges` cho `age_filled` và `fare_filled`.
   - Trả về `result.loc[:, list(OUTPUT_FEATURES)]` để đảm bảo đúng thứ tự 10 cột và loại bỏ các cột thô không dùng tiếp như `Name`, `Ticket`, `Cabin`, `SibSp`, `Parch`, `Age`, `Fare`.

**Lưu ý / Trường hợp biên:**
- Chưa gọi `fit()` trước `transform()` → ném `sklearn.exceptions.NotFittedError`.
- `Sex` thiếu/rỗng trở thành `"unknown"` (chữ thường), trong khi `Deck` và `Pclass` thiếu trở thành `"Unknown"` (viết hoa chữ cái đầu).

**Ví dụ Input → Output mẫu (dùng `prep` đã `fit` ở mục 3.4.2):**

Input `df_val` (2 dòng):

| Dòng | Pclass | Name | Sex | Age | SibSp | Parch | Ticket | Fare | Cabin | Embarked |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `1` | `"F, Mr. Missing"` | `" MALE "` | `NaN` | `0` | `0` | `"6"` | `NaN` | `None` | `None` |
| 1 | `3` | `"G, Dr. Rare"` | `"female"` | `99.0` | `1` | `2` | `"7"` | `9999.0` | `"b12"` | `""` |

Output `prep.transform(df_val)`:

| Dòng | Pclass | Sex | Title | AgeBand | FareBand | Embarked | FamilyGroup | IsAlone | HasCabin | Deck |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `"1"` | `"male"` | `"Mr"` | `"Age_2"` | `"Fare_2"` | `"C"` | `"Alone"` | `"1"` | `"0"` | `"Unknown"` |
| 1 | `"3"` | `"female"` | `"Rare"` | `"Age_2"` | `"Fare_2"` | `"C"` | `"Small"` | `"0"` | `"1"` | `"B"` |

*(Giải thích nhanh dòng 0: `Age` thiếu được điền `45.0` từ `("Mr", 1.0)` → vào `Age_2` vì `45.0 > 36.67`; `Fare` thiếu được điền `150.0` từ `Pclass=1.0` → vào `Fare_2` vì `150.0 > 76.67`; `Embarked=None` điền `"C"` từ `embarked_mode_`.)*

---

#### 3.4.4. `get_feature_names_out(self, input_features=None)`

- **Mục đích:** Trả về mảng tên 10 đặc trưng đầu ra theo chuẩn API scikit-learn (dùng khi kiểm tra hoặc trích xuất tên cột từ `Pipeline`).
- **Luồng đi trong phương thức:** `Bỏ qua input_features → Trả về np.asarray(OUTPUT_FEATURES, dtype=object)`.
- **Tham số chính:**
  - `input_features` (`object`, mặc định `None`): Giữ cho tương thích chữ ký scikit-learn, bị bỏ qua bên trong (`del input_features`).

**Ví dụ Input → Output mẫu:**

```python
# Input
names = prep.get_feature_names_out()

# Output
# array(['Pclass', 'Sex', 'Title', 'AgeBand', 'FareBand', 'Embarked',
#        'FamilyGroup', 'IsAlone', 'HasCabin', 'Deck'], dtype=object)
```

---

#### 3.4.5. `_fill_fare(self, fare, pclass)`

- **Mục đích:** Điền các giá trị thiếu trong `fare` theo thứ tự ưu tiên: trung vị `Fare` của cùng hạng vé `Pclass` → trung vị toàn cục `global_fare_median_`.
- **Luồng đi trong phương thức:** `Ánh xạ Pclass sang fallback → Điền NaN của fare bằng fallback → Điền fallback lần cuối bằng global_fare_median_`.
- **Tham số chính:**
  - `fare` (`pd.Series`): Chuỗi giá vé dạng số (có thể chứa `NaN`).
  - `pclass` (`pd.Series`): Chuỗi hạng vé dạng số tương ứng.

**Giải thích từng đoạn code & lý do thiết kế tại chỗ:**

1. **Đoạn 1 — Tạo chuỗi fallback theo `Pclass` (dòng 201–207):**
   - `pclass.map(...)`: với mỗi phần tử `c` hợp lệ (`pd.notna(c)`), tra cứu `self.fare_medians_.get(float(c), self.global_fare_median_)`; nếu `c` bị `NaN`, dùng luôn `self.global_fare_median_`.
2. **Đoạn 2 — Điền hai tầng (dòng 208):**
   - `fare.fillna(fallback).fillna(self.global_fare_median_)`: giữ nguyên giá vé gốc nếu không thiếu; nếu thiếu thì lấy `fallback` theo `Pclass`, và phòng thủ thêm một lần `.fillna(self.global_fare_median_)` để chắc chắn không còn `NaN`.

**Ví dụ Input → Output mẫu (với `fare_medians_ = {1.0: 150.0, 3.0: 11.5}`, `global_fare_median_ = 30.0`):**

| Trường hợp | `fare` | `pclass` | Nguồn giá trị điền | Output mẫu |
|---|---|---|---|---|
| Đã có giá vé | `50.0` | `1.0` | Giữ nguyên `fare` | `50.0` |
| Thiếu, có `Pclass` đã học | `NaN` | `3.0` | `fare_medians_[3.0]` | `11.5` |
| Thiếu, `Pclass` chưa từng thấy lúc `fit` | `NaN` | `2.0` | `global_fare_median_` | `30.0` |
| Thiếu cả `Fare` và `Pclass` | `NaN` | `NaN` | `global_fare_median_` | `30.0` |

---

#### 3.4.6. `_fill_age(self, age, titles, pclass)`

- **Mục đích:** Điền các giá trị thiếu trong `age` theo 3 tầng ưu tiên giảm dần độ chi tiết: `(Title, Pclass)` → `Title` → `global_age_median_`.
- **Luồng đi trong phương thức:** `Kiểm tra nhanh không thiếu thì trả về luôn → Tra cứu 3 tầng cho từng cặp (Title, Pclass) → Điền NaN bằng fallback`.
- **Tham số chính:**
  - `age` (`pd.Series`): Chuỗi tuổi dạng số.
  - `titles` (`pd.Series`): Chuỗi `Title` đã chuẩn hóa cùng chiều dài với `age`.
  - `pclass` (`pd.Series`): Chuỗi hạng vé dạng số cùng chiều dài với `age`.

**Giải thích từng đoạn code & lý do thiết kế tại chỗ:**

1. **Đoạn 1 — Đường rẽ nhanh khi không có giá trị thiếu (dòng 213–214):**
   - `if age.notna().all(): return age`: bỏ qua hoàn toàn vòng lặp tra cứu nếu cả cột `age` đều hợp lệ.
2. **Đoạn 2 — Tra cứu từ điển 3 tầng cho từng dòng (dòng 215–223):**
   - Duyệt `zip(titles, pclass, strict=True)`:
     - Tầng 1: tra `(str(t), float(c))` trong `self.age_group_medians_` (nếu `c` là `NaN`, truyền khóa giả `("", np.nan)` để chắc chắn trượt tầng 1).
     - Tầng 2: nếu không có ở tầng 1, tra `self.age_title_medians_.get(str(t), self.global_age_median_)`.
     - Tầng 3: nếu `Title` cũng không có trong `age_title_medians_` (ví dụ một danh xưng `"Rare"` không xuất hiện ở tập `train` nhỏ), rơi về `self.global_age_median_`.
   - Tạo `fallback` giữ nguyên `age.index` rồi gọi `age.fillna(fallback).fillna(self.global_age_median_)`.

**Ví dụ Input → Output mẫu (với `age_group_medians_ = {("Mr", 1.0): 45.0}`, `age_title_medians_ = {"Mr": 32.0}`, `global_age_median_ = 30.0`):**

| Trường hợp | `age` | `title` | `pclass` | Tầng khớp | Output mẫu |
|---|---|---|---|---|---|
| Đã có tuổi | `22.0` | `"Mr"` | `3.0` | Giữ nguyên `age` | `22.0` |
| Thiếu, khớp `(Title, Pclass)` | `NaN` | `"Mr"` | `1.0` | Tầng 1: `age_group_medians_[("Mr", 1.0)]` | `45.0` |
| Thiếu, chỉ khớp `Title` (hoặc thiếu `Pclass`) | `NaN` | `"Mr"` | `2.0` / `NaN` | Tầng 2: `age_title_medians_["Mr"]` | `32.0` |
| Thiếu, không khớp `Title` nào | `NaN` | `"Rare"` | `3.0` | Tầng 3: `global_age_median_` | `30.0` |

---

## 4. Ví dụ tổng hợp đầu vào → đầu ra (End-to-End)

Kết quả chạy thực tế trên toàn bộ tập `train` từ [`data/train.csv`](../data/train.csv) (891 dòng) với `TitanicDiscretePreprocessor(age_bins=4, fare_bins=4)`:

- **Ngưỡng quantile học được sau `fit_transform`:**
  - `age_bin_edges_`: `[-inf, 21.0, 26.0, 36.75, inf]`
  - `fare_bin_edges_`: `[-inf, 7.9104, 14.4542, 31.0, inf]`

- **5 dòng đầu tiên — Đầu vào thô (`load_train_data("data")`):**

| Index | Pclass | Name | Sex | Age | SibSp | Parch | Ticket | Fare | Cabin | Embarked |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 3 | `Braund, Mr. Owen Harris` | `male` | `22.0` | 1 | 0 | `A/5 21171` | `7.2500` | `NaN` | `S` |
| 1 | 1 | `Cumings, Mrs. John Bradley (Florence Briggs Thayer)` | `female` | `38.0` | 1 | 0 | `PC 17599` | `71.2833` | `C85` | `C` |
| 2 | 3 | `Heikkinen, Miss. Laina` | `female` | `26.0` | 0 | 0 | `STON/O2. 3101282` | `7.9250` | `NaN` | `S` |
| 3 | 1 | `Futrelle, Mrs. Jacques Heath (Lily May Peel)` | `female` | `35.0` | 1 | 0 | `113803` | `53.1000` | `C123` | `S` |
| 4 | 3 | `Allen, Mr. William Henry` | `male` | `35.0` | 0 | 0 | `373450` | `8.0500` | `NaN` | `S` |

- **5 dòng đầu tiên — Đầu ra rời rạc (`OUTPUT_FEATURES`):**

| Index | Pclass | Sex | Title | AgeBand | FareBand | Embarked | FamilyGroup | IsAlone | HasCabin | Deck |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `"3"` | `"male"` | `"Mr"` | `"Age_1"` | `"Fare_0"` | `"S"` | `"Small"` | `"0"` | `"0"` | `"Unknown"` |
| 1 | `"1"` | `"female"` | `"Mrs"` | `"Age_3"` | `"Fare_3"` | `"C"` | `"Small"` | `"0"` | `"1"` | `"C"` |
| 2 | `"3"` | `"female"` | `"Miss"` | `"Age_1"` | `"Fare_1"` | `"S"` | `"Alone"` | `"1"` | `"0"` | `"Unknown"` |
| 3 | `"1"` | `"female"` | `"Mrs"` | `"Age_2"` | `"Fare_3"` | `"S"` | `"Small"` | `"0"` | `"1"` | `"C"` |
| 4 | `"3"` | `"male"` | `"Mr"` | `"Age_2"` | `"Fare_1"` | `"S"` | `"Alone"` | `"1"` | `"0"` | `"Unknown"` |

---

## Điểm chưa rõ

- **Mặc định `age_bins=4, fare_bins=4`:** Trong code và unit test không ghi rõ lý do thực nghiệm chọn số bin mặc định là `4` (tứ phân vị) thay vì giá trị khác.
- **Lược bỏ hoàn toàn cột `Ticket`:** Dù `Ticket` là cột bắt buộc trong `REQUIRED_FEATURE_COLUMNS` ở [`src/titanic/data.py`](../src/titanic/data.py), `TitanicDiscretePreprocessor` không trích đặc trưng nào từ `Ticket`; chưa rõ đây là bỏ có chủ đích để tránh nhiễu ID vé hay chưa triển khai.
- **Nhánh `.replace("nan", f"{prefix}_Unknown")` trong `_apply_bin_edges`:** Trên `pandas 3.1.1` hiện tại của dự án, `binned.astype(str)` giữ `NaN` chứ không thành chuỗi `"nan"`, nên dòng `.replace("nan", ...)` thực tế không có tác dụng khi `_apply_bin_edges` nhận trực tiếp `NaN`. Chưa rõ tác giả có cần thêm `.fillna(f"{prefix}_Unknown")` để xử lý đúng ý đồ ban đầu hay coi như không bao giờ xảy ra vì `Age`/`Fare` đã được điền thiếu trước đó.
