# Tài liệu giải thích `src/titanic/id3.py`

Module [`src/titanic/id3.py`](../src/titanic/id3.py) cài đặt thuật toán cây quyết định **ID3 (Iterative Dichotomiser 3) thuần từ đầu** sử dụng **Shannon Entropy** và **Information Gain** để phân loại dữ liệu đặc trưng rời rạc, đồng thời tuân thủ giao diện `BaseEstimator` / `ClassifierMixin` của `scikit-learn` để tích hợp trực tiếp vào `Pipeline` và đánh giá cross-validation.

---

## 1. Mục đích tổng quan & Luồng xử lý

- **Bài toán & mục đích:**
  - **Đầu vào:** Bảng đặc trưng rời rạc `X` (`pd.DataFrame`, `np.ndarray` 2D hoặc danh sách 2D) — trong dự án Titanic là đầu ra 10 cột chuỗi từ [`TitanicDiscretePreprocessor`](../src/titanic/features.py) — cùng vector nhãn `y`.
  - **Xử lý:** Tính độ hỗn loạn (Entropy) và mức giảm hỗn loạn (Information Gain) của từng thuộc tính chưa dùng, chọn thuộc tính tốt nhất để tách dữ liệu thành nhiều nhánh con (mỗi giá trị rời rạc là một nhánh) theo đệ quy, dừng khi gặp điều kiện dừng (`max_depth`, `min_samples_split`, `min_info_gain`, nút thuần nhất hoặc hết thuộc tính).
  - **Đầu ra:** Mô hình cây `_ID3Node` đã huấn luyện có khả năng xuất nhãn dự đoán (`predict`) và phân phối xác suất từng lớp (`predict_proba`, phục vụ tính ROC-AUC), kèm cơ chế fallback về lớp đa số/phân phối tại nút cha khi gặp giá trị mới chưa xuất hiện trong tập train.

- **Luồng xử lý tổng quát:**

```text
  X, y (train) ──▶ ID3Classifier.fit(X, y)
                        │
                        ├── _validate_hyperparameters() & validate_fit_inputs(self, X, y)  [src/titanic/_discrete.py]
                        └── _build_tree(X_arr, y_arr, available_features, depth=0)
                                 │
                                 ├── Tính majority_class, class_proba (_class_distribution)
                                 ├── _should_stop(...)? ──(Có)──▶ _make_leaf(...)
                                 └──(Không)──▶ _select_best_feature() (information_gain)
                                                    │
                                                    ├── best_gain không đạt ngưỡng ──▶ _make_leaf(...)
                                                    └── Chia nhánh theo giá trị unique
                                                               └── Đệ quy _build_tree(..., depth+1)

  X_new ─────────▶ ID3Classifier.predict_proba(X_new) / predict(X_new)
                        │
                        ├── prepare_predict_input(self, X_new)  [src/titanic/_discrete.py]
                        └── _predict_proba_row(row): duyệt cây theo giá trị từng nút
                                 │
                                 ├── Giá trị tồn tại ──▶ đi tiếp xuống nút con ──▶ leaf.class_proba
                                 └── Giá trị lạ (child is None) ──▶ fallback node.class_proba
```

- **Tóm tắt từng chặng:**
  1. **Chặng 1 — Chuẩn hóa & đo lường thông tin:** Các hàm cấp module chuyển đổi dữ liệu đầu vào về dạng chuẩn (gom mọi giá trị thiếu về `None`), tính `entropy(y)` và `information_gain(x_col, y)`.
  2. **Chặng 2 — Dựng cây khi `fit`:** `ID3Classifier.fit` kiểm tra tham số, lưu danh sách lớp `classes_` và dựng cây đa nhánh đệ quy bằng `_build_tree` (không dùng lại thuộc tính đã chia trên cùng đường đi từ gốc tới lá).
  3. **Chặng 3 — Suy luận khi `predict` / `predict_proba`:** Duyệt từng dòng qua cây; nếu gặp nhánh chưa từng thấy trong dữ liệu huấn luyện thì trả về `class_proba` đã lưu ở nút cha làm phương án dự phòng an toàn.

---

## 2. Cấu trúc dữ liệu & Khái niệm cốt lõi

### 2.1. Dataclass `_ID3Node` (dòng 68–79)

| Trường | Kiểu dữ liệu | Ý nghĩa |
|---|---|---|
| `is_leaf` | `bool` | Đánh dấu nút hiện tại là nút lá (`True`) hay nút quyết định nội bộ (`False`). |
| `prediction` | `Any` | Nhãn lớp đa số tại nút này (dùng để biết quyết định đa số ngay tại nút). |
| `class_proba` | `np.ndarray` | Vector xác suất theo thứ tự `self.classes_`, lưu ở **mọi nút** (cả lá lẫn nút cha) để vừa phục vụ dự đoán ở lá, vừa làm fallback khi gặp giá trị lạ ở nút cha. |
| `n_samples` | `int` | Số lượng mẫu huấn luyện rơi vào nút này. |
| `feature_idx` | `int \| None` | Chỉ số cột dùng để tách nhánh tại nút nội bộ (`None` nếu là lá). |
| `feature_name` | `Any` | Tên cột (nếu `X` lúc `fit` là `pd.DataFrame`) hoặc chỉ số cột (`int`) để dễ đọc/kiểm thử. |
| `info_gain` | `float` | Giá trị Information Gain của thuộc tính được chọn tại nút nội bộ. |
| `children` | `dict[Any, _ID3Node]` | Ánh xạ từ mỗi giá trị rời rạc của thuộc tính chia sang nút con tương ứng. |

> *Lý do thiết kế:* Việc lưu sẵn `class_proba` trên **tất cả các nút** thay vì chỉ ở nút lá giúp khi tập kiểm tra xuất hiện một giá trị chưa từng thấy tại nút giữa cây, thuật toán có thể trả về phân phối xác suất ngay tại nút cha đó mà không cần tìm kiếm lại dữ liệu train.

---

## 3. Chi tiết từng thành phần

### 3.1. Nhóm hàm chuẩn hóa đầu vào trong `src/titanic/_discrete.py` (`is_missing`, `normalize_scalar`, `to_1d_list`)

- **Mục đích:** Bảo đảm mọi giá trị thiếu (`None`, `NaN`, `pd.NA`, `pd.NaT`) và các kiểu dữ liệu 1 chiều (`pd.Series`, `np.ndarray`, `list`/`tuple`) được chuyển về dạng Python nhất quán trước khi đưa vào `Counter` hoặc làm khóa `dict`. Nhóm hàm này được tách sang [`src/titanic/_discrete.py`](../src/titanic/_discrete.py) để dùng chung cho cả `ID3Classifier` và `CategoricalNBClassifier`.
- **Luồng đi:** `Kiểm tra vô hướng thiếu (is_missing) → Đưa về None (normalize_scalar) → Trích thành list Python (to_1d_list)`.

**Giải thích từng hàm:**

1. **`is_missing(value)` (`_discrete.py`, dòng 16–22):**
   - Trả về `True` nếu `value` là `None`, `pd.NA`, `pd.NaT`, hoặc số thực `float`/`np.floating` có giá trị `NaN`.
   - *Lý do thiết kế:* Trong Python, `float('nan') == float('nan')` cho kết quả `False` và mỗi đối tượng `np.nan` có thể tạo thành khóa riêng trong `dict`/`Counter`. Kiểm tra trực tiếp từng trường hợp vô hướng tránh gọi `pd.isna()` lên toàn bộ giá trị không phải vô hướng (tránh lỗi mơ hồ với mảng). *(Suy đoán: xử lý riêng scalar giúp an toàn và nhanh hơn trong vòng lặp từng ô.)*

2. **`normalize_scalar(value)` (`_discrete.py`, dòng 25–27):**
   - Nếu `is_missing(value)` là `True` thì trả về `None`, ngược lại giữ nguyên `value`.
   - *Lý do thiết kế:* `None` có thể hash ổn định và `None == None` luôn là `True`, nên mọi dạng dữ liệu thiếu gom gọn thành đúng một nhánh/nhóm duy nhất nếu xuất hiện trong tập đặc trưng.

3. **`to_1d_list(values, *, normalize_missing=False)` (`_discrete.py`, dòng 30–43):**
   - Nếu là `pd.Series` thì dùng `.tolist()`; nếu là `np.ndarray` thì kiểm tra bắt buộc `values.ndim == 1` (nếu khác ném `ValueError`) rồi gọi `.tolist()`; các `Sequence` khác chuyển bằng `list(values)`.
   - Nếu `normalize_missing=True`, áp dụng `normalize_scalar` lên từng phần tử.

**Ví dụ Input → Output mẫu:**

| Hàm | Input mẫu | Output mẫu | Ghi chú |
|---|---|---|---|
| `is_missing` | `float("nan")` / `pd.NA` / `"Male"` | `True` / `True` / `False` | Phân biệt đúng giá trị thiếu |
| `normalize_scalar` | `np.nan` | `None` | Gom các dạng `NaN` về `None` |
| `to_1d_list` | `pd.Series(["a", np.nan])`, `normalize_missing=True` | `["a", None]` | Chuẩn hóa từ Series |
| `to_1d_list` | `np.array([[1, 2]])`, `normalize_missing=False` | Ném `ValueError` | Từ chối mảng 2 chiều |

---

### 3.2. `entropy(y)` (dòng 23–37)

- **Mục đích:** Tính **Shannon Entropy** (cơ số 2) đo mức độ hỗn loạn của vector nhãn `y`:
  $$H(S) = -\sum_{c \in C} p_c \log_2(p_c)$$
- **Luồng đi trong hàm:** `Chuyển y thành list chuẩn hóa → Kiểm tra rỗng/thuần nhất → Đếm tần suất bằng Counter → Tính tổng -p * log2(p)`.
- **Tham số chính:**
  - `y` (`TargetVector`): Vector nhãn mục tiêu.

**Giải thích từng đoạn code & lý do thiết kế tại chỗ:**

1. **Đoạn 1 — Chuyển đổi và xử lý trường hợp biên (dòng 25–32):**
   - Gọi `to_1d_list(y, normalize_missing=True)`.
   - Nếu `total == 0` (tập rỗng) hoặc `len(counts) <= 1` (tất cả mẫu thuộc cùng 1 lớp), trả về ngay `0.0`.
   - *Lý do thiết kế:* Khi chỉ có 1 lớp, công thức `-1.0 * math.log2(1.0)` trong chuẩn số thực IEEE 754 tạo ra `-0.0`. Trả về sớm `0.0` giúp tránh `-0.0` và bỏ qua phép `log2` không cần thiết.

2. **Đoạn 2 — Tính Entropy theo công thức (dòng 34–37):**
   - Dùng `Counter(labels)` đếm số lần xuất hiện từng nhãn `count`, tính xác suất `p = count / total` và cộng dồn `- (count / total) * math.log2(count / total)`.
   - Bọc `max(0.0, float(result))` để chắc chắn kết quả không bị âm do sai số dấu phẩy động.

**Ví dụ Input → Output mẫu:**

| Trường hợp | Input mẫu (`y`) | Trung gian (`counts`, `p`) | Output mẫu |
|---|---|---|---|
| Tập rỗng | `[]` | `total = 0` | `0.0` |
| Thuần nhất | `["Yes", "Yes", "Yes"]` | `{"Yes": 3}` | `0.0` |
| Cân bằng 50-50 | `[0, 1]` | `{0: 1, 1: 1}`, `p = [0.5, 0.5]` | `1.0` |
| Play Tennis gốc | 9 `"Yes"`, 5 `"No"` (14 mẫu) | `-(9/14)log2(9/14) - (5/14)log2(5/14)` | `0.9402859586706311` |

---

### 3.3. `information_gain(x_col, y)` (dòng 40–65)

- **Mục đích:** Tính **Information Gain** — mức giảm Entropy của nhãn `y` sau khi chia tập mẫu theo các giá trị của thuộc tính rời rạc `x_col`:
  $$IG(S, A) = H(S) - \sum_{v \in Values(A)} \frac{|S_v|}{|S|} H(S_v)$$
- **Luồng đi trong hàm:** `Chuẩn hóa x_col & y → Kiểm tra khớp độ dài → Tính H(S) → Gom nhãn y theo giá trị x_col → Tính tổng Entropy có trọng số → Lấy H(S) - H_sau_chia`.
- **Tham số chính:**
  - `x_col`: Cột giá trị của một thuộc tính rời rạc.
  - `y`: Vector nhãn tương ứng.

**Giải thích từng đoạn code & lý do thiết kế tại chỗ:**

1. **Đoạn 1 — Kiểm tra đầu vào và điều kiện dừng sớm (dòng 42–55):**
   - Chuyển cả `x_col` và `y` qua `to_1d_list(..., normalize_missing=True)`. Nếu độ dài khác nhau, ném `ValueError`.
   - Nếu `total == 0` hoặc `parent_entropy == 0.0` (nhãn `y` đã thuần nhất), trả về ngay `0.0` vì không thể giảm Entropy thêm nữa.

2. **Đoạn 2 — Gom nhóm và tính Entropy có trọng số (dòng 57–65):**
   - Dùng `defaultdict(list)` gom các nhãn `label` vào từng khóa `feat_val` của `x_col` (`zip(..., strict=True)`).
   - Với mỗi nhóm con `sub_labels`, nhân tỷ lệ kích thước `len(sub_labels) / total` với `entropy(sub_labels)` rồi lấy `parent_entropy - weighted_child_entropy`.
   - Bọc `max(0.0, float(...))` để loại bỏ giá trị âm rất nhỏ (như `-1e-17`) khi thuộc tính không mang thông tin (`IG = 0`).

**Ví dụ Input → Output mẫu (trên bộ dữ liệu Play Tennis trong `tests/test_id3.py`):**

| Thuộc tính (`x_col`) | Các nhánh giá trị & phân bố (`No` / `Yes`) | Output mẫu (`IG`) |
|---|---|---|
| `Outlook` | Sunny (`3N/2Y`), Overcast (`0N/4Y`), Rain (`2N/3Y`) | `0.24674981977443933` |
| `Humidity` | High (`4N/3Y`), Normal (`1N/6Y`) | `0.15183550136234159` |
| `Wind` | Weak (`2N/6Y`), Strong (`3N/3Y`) | `0.04812703040826949` |
| `Temperature` | Hot (`2N/2Y`), Mild (`2N/4Y`), Cool (`1N/3Y`) | `0.02922256565895487` |
| Độ dài lệch | `x_col=["a", "b"]`, `y=[1]` | Ném `ValueError` |

---

### 3.4. Class `ID3Classifier(ClassifierMixin, BaseEstimator)` (dòng 82–262)

- **Mục đích:** Bộ phân loại cây quyết định ID3 đa nhánh hoàn chỉnh, tương thích chuẩn `scikit-learn` (`clone`, `Pipeline`, `cross_val_score`, `GridSearchCV`, `pickle`/`joblib`).
- **Thuộc tính sau khi `fit`:**
  - `classes_` (`np.ndarray`): Danh sách nhãn duy nhất đã sắp xếp tăng dần.
  - `n_features_in_` (`int`): Số lượng đặc trưng đầu vào.
  - `feature_names_in_` (`np.ndarray`, nếu `X` là `pd.DataFrame`): Tên các cột đầu vào.
  - `tree_` (`_ID3Node`): Nút gốc của cây quyết định đã huấn luyện.

---

#### 3.4.1. `__init__(self, max_depth=None, min_samples_split=2, min_info_gain=0.0)` (dòng 95–103)

- **Mục đích:** Lưu các siêu tham số điều khiển độ phức tạp cây (chống overfitting).
- **Tham số chính:**
  - `max_depth` (`int | None`): Độ sâu tối đa của cây (`0` là cây chỉ có 1 nút gốc; `None` là không giới hạn).
  - `min_samples_split` (`int`): Số mẫu tối thiểu tại một nút để được phép chia tiếp (mặc định `2`).
  - `min_info_gain` (`float`): Ngưỡng Information Gain tối thiểu để thực hiện chia nhánh (mặc định `0.0`).
- **Lý do thiết kế:** Chỉ gán nguyên giá trị tham số vào `self` và không kiểm tra hay biến đổi tham số trong `__init__`, đúng quy ước của `sklearn.base.BaseEstimator` để `clone()` và `GridSearchCV` hoạt động chính xác. Việc kiểm tra giá trị hợp lệ được dời sang `fit()`. *(Suy đoán: tuân thủ quy chuẩn estimator của `scikit-learn`.)*

---

#### 3.4.2. `fit(self, X, y)` (dòng 105–112)

- **Mục đích:** Kiểm tra dữ liệu, thiết lập siêu dữ liệu lớp/cột và khởi chạy dựng cây đệ quy từ nút gốc.
- **Luồng đi trong hàm:** `_validate_hyperparameters() → validate_fit_inputs(self, X, y) → _build_tree(..., depth=0)`.

**Giải thích từng đoạn code & lý do thiết kế tại chỗ:**

1. **Đoạn 1 — Kiểm tra tham số và chuẩn hóa dữ liệu (dòng 107–108):**
   - Gọi `_validate_hyperparameters()` và `validate_fit_inputs(self, X, y)` (từ `src/titanic/_discrete.py`) để chuyển `X` thành mảng 2D `X_arr` (`dtype=object`), kiểm tra nhãn `y` không thiếu/khớp số dòng, và gán `self.classes_`, `self.n_features_in_`, `self.feature_names_in_` (nếu `X` là `DataFrame`).
   - `self.classes_ = np.unique(y_arr)` giúp thứ tự cột trong `predict_proba` luôn cố định và nhất quán với `sklearn`; nếu `fit` lại bằng `np.ndarray` trên cùng instance, `validate_fit_inputs` tự xóa `feature_names_in_` cũ để tránh xung đột khi `predict`.

2. **Đoạn 2 — Khởi chạy dựng cây (dòng 110–112):**
   - Khởi tạo `available_features = list(range(self.n_features_in_))` và gọi `self._build_tree(...)` tại `depth=0`.

---

#### 3.4.3. `_validate_hyperparameters()` (`id3.py`, dòng 137–143) và các helper dùng chung (`_discrete.py`, dòng 46–114)

- **Mục đích:** Tách riêng phần kiểm tra ràng buộc siêu tham số và chuẩn hóa đầu vào cho `fit` và `predict`/`predict_proba`.

**Giải thích từng helper:**

1. **`_validate_hyperparameters` (`id3.py`, dòng 137–143):**
   - Ép `max_depth >= 0` (nếu khác `None`), `min_samples_split >= 2`, `min_info_gain >= 0.0`; vi phạm sẽ ném `ValueError`.

2. **`convert_discrete_features(X)` (`_discrete.py`, dòng 46–66):**
   - Nếu `X` là `pd.DataFrame`, giữ lại tên cột `column_names`; chuyển dữ liệu sang mảng `np.ndarray(..., dtype=object)` (để giữ nguyên chuỗi/giá trị rời rạc mà không bị ép kiểu số).
   - Kiểm tra bắt buộc mảng phải 2 chiều và có ít nhất 1 mẫu, 1 đặc trưng (`shape[0] > 0` và `shape[1] > 0`).
   - Duyệt từng ô để áp dụng `normalize_scalar` (đưa giá trị thiếu về `None`).

3. **`prepare_predict_input(estimator, X)` (`_discrete.py`, dòng 95–114):**
   - Nếu lúc `fit` nhận `DataFrame` (có `feature_names_in_`) và lúc dự đoán cũng nhận `DataFrame`:
     - Kiểm tra không thiếu cột nào và tổng số cột khớp nhau (`len(X.columns) == len(expected)`).
     - Sắp xếp lại đúng thứ tự cột `X.loc[:, expected]` trước khi chuyển sang mảng 2D.
   - *Lý do thiết kế:* Khi người dùng truyền `DataFrame` có thứ tự cột bị đảo so với lúc train, `X.loc[:, expected]` vẫn định tuyến đúng cột cho từng nút của cây thay vì đọc nhầm cột theo vị trí chỉ số.
   - Cuối cùng kiểm tra số lượng cột `X_arr.shape[1] == estimator.n_features_in_`.

**Ví dụ kiểm tra lỗi đầu vào (Validation):**

| Trường hợp | Lời gọi mẫu | Kết quả |
|---|---|---|
| `max_depth` âm | `ID3Classifier(max_depth=-1).fit(X, y)` | Ném `ValueError: max_depth phải >= 0 hoặc None` |
| `min_samples_split` < 2 | `ID3Classifier(min_samples_split=1).fit(X, y)` | Ném `ValueError: min_samples_split phải >= 2` |
| Dự đoán trước khi `fit` | `ID3Classifier().predict(X)` | Ném `NotFittedError` (qua `check_is_fitted`) |
| Sai thứ tự cột DataFrame | `X_test[["Wind", "Outlook", ...]]` | Tự sắp lại theo `feature_names_in_` và dự đoán đúng |

---

#### 3.4.4. `_class_distribution(y_arr)` và `_build_tree(...)` (dòng 145–241)

- **Mục đích:** Tính phân phối lớp tại một nút và đệ quy dựng toàn bộ cây quyết định ID3 thông qua các helper `_make_leaf`, `_should_stop`, `_select_best_feature`.
- **Luồng đi trong `_build_tree`:** `Tính majority_class & class_proba → _should_stop(...) → _select_best_feature(...) → Kiểm tra ngưỡng gain → Gom nhóm & đệ quy cho từng giá trị nhánh → Trả về _ID3Node`.

**Giải thích từng đoạn code & lý do thiết kế tại chỗ:**

1. **`_class_distribution(y_arr)` (dòng 145–149):**
   - Đếm số mẫu thuộc từng lớp theo đúng thứ tự `self.classes_`, chia cho `len(y_arr)` ra vector `proba`.
   - `majority_class` chọn lớp có số lượng lớn nhất bằng `np.argmax(counts)` (nếu hòa nhau, chọn lớp đứng trước trong `self.classes_` nên kết quả luôn tất định).

2. **Đoạn 1 của `_build_tree` — Kiểm tra điều kiện dừng qua `_should_stop` và tạo lá qua `_make_leaf` (dòng 151–202):**
   - Luôn tính trước `majority_class, class_proba` để nút dù là lá hay nút chia đều lưu sẵn thông tin này.
   - `_should_stop` trả về `True` (dừng thành `_make_leaf(...)`) nếu thỏa **bất kỳ** điều kiện nào sau đây:
     1. `len(np.unique(y_arr)) == 1`: Tất cả mẫu ở nút đã cùng một nhãn (Entropy = 0).
     2. `not available_features`: Không còn thuộc tính nào chưa sử dụng trên nhánh này.
     3. `self.max_depth is not None and depth >= self.max_depth`: Đã chạm độ sâu tối đa.
     4. `n_samples < self.min_samples_split`: Số mẫu quá ít, không đủ ngưỡng tách.

3. **Đoạn 2 của `_build_tree` — Chọn thuộc tính qua `_select_best_feature` và kiểm tra `min_info_gain` (dòng 177–208):**
   - `_select_best_feature` duyệt lần lượt `available_features`, gọi `information_gain(X_arr[:, feat_idx], y_arr)` và chọn thuộc tính có `gain > best_gain` (nếu bằng nhau thì giữ thuộc tính đứng trước).
   - Nếu `best_feature is None` hoặc `best_gain <= 0.0` hoặc `best_gain < self.min_info_gain`, dừng chia và trả về `_make_leaf(...)`.
   - *Lý do thiết kế:* Điều kiện `best_gain <= 0.0` đảm bảo kể cả khi người dùng để mặc định `min_info_gain=0.0`, cây vẫn **không tách vô ích** trên thuộc tính có Information Gain bằng 0 (như thuộc tính hằng số hoặc dữ liệu trùng lặp xung đột nhãn).

4. **Đoạn 3 của `_build_tree` — Tách đa nhánh và loại bỏ thuộc tính đã dùng (dòng 210–241):**
   - Gom chỉ số các dòng theo từng giá trị rời rạc của `X_arr[:, best_feature]` vào `grouped_indices`.
   - Tạo `remaining_features = [feat for feat in available_features if feat != best_feature]`: đúng nguyên tắc **ID3 thuần** là mỗi thuộc tính rời rạc chỉ được chia **tối đa 1 lần** trên mỗi đường đi từ gốc đến lá (vì sau khi chia theo giá trị chính xác, toàn bộ mẫu trong một nhánh con đều mang chung một giá trị của thuộc tính đó nên IG của nó ở các tầng dưới luôn bằng 0).
   - Đệ quy dựng các nút con trong `children` với `depth + 1` và trả về `_ID3Node(is_leaf=False, ...)`.

**Ví dụ cấu trúc cây & điều kiện dừng (quan sát từ `tests/test_id3.py` và lần chạy mẫu trên Play Tennis):**

| Cấu hình `ID3Classifier` | Độ sâu (`get_depth`) | Số lá (`get_n_leaves`) | Hành vi quan sát được |
|---|---|---|---|
| Mặc định (`max_depth=None`) | `2` | `5` | Gốc chia theo `Outlook` (`IG=0.24675`): `Overcast` → lá `"Yes"`; `Sunny` → chia `Humidity`; `Rain` → chia `Wind`. |
| `max_depth=0` | `0` | `1` | Dừng ngay ở gốc, dự đoán `"Yes"`, `predict_proba = [5/14, 9/14]`. |
| `min_samples_split=6` | `1` | `3` | Gốc (14 mẫu) chia theo `Outlook`; nhánh `Sunny` (5 mẫu) và `Rain` (5 mẫu) đều `< 6` nên dừng thành lá. |
| `min_info_gain=0.30` | `0` | `1` | `Outlook` có `IG=0.24675 < 0.30` nên dừng ngay ở gốc. |

---

#### 3.4.5. `predict_proba(self, X)`, `predict(self, X)`, `_predict_proba_row(self, row)` (dòng 114–125, 243–252)

- **Mục đích:** Dự đoán xác suất từng lớp và nhãn lớp cho tập dữ liệu mới, kèm cơ chế fallback khi gặp giá trị lạ.
- **Luồng đi:** `check_is_fitted(self) → prepare_predict_input(self, X) → Với mỗi dòng gọi _predict_proba_row(row) → Ghép thành ma trận xác suất → (Nếu gọi predict) lấy argmax ánh xạ sang self.classes_`.

**Giải thích từng đoạn code & lý do thiết kế tại chỗ:**

1. **`_predict_proba_row(row)` (dòng 243–252):**
   - Bắt đầu từ `node = self.tree_`.
   - Khi `not node.is_leaf`, tra `child = node.children.get(row[node.feature_idx])`.
   - Nếu `child is None` (tập train chưa từng có giá trị này tại nút đó), trả về ngay `node.class_proba` (phân phối xác suất của nút cha hiện tại).
   - Nếu `child` tồn tại, đi xuống `node = child` cho đến khi gặp nút lá rồi trả về `node.class_proba`.
   - *Lý do thiết kế:* Đảm bảo mô hình không bao giờ bị `KeyError` hay trả về `NaN` khi gặp giá trị/tổ hợp mới trên tập validation hoặc test, đồng thời tận dụng tri thức xác suất thu hẹp nhất có được trước khi nhánh bị đứt.

2. **`predict_proba(X)` và `predict(X)` (dòng 114–125):**
   - `predict_proba` chạy `_predict_proba_row` cho từng dòng rồi gộp bằng `np.vstack(probas)` thành mảng 2D kích thước `(n_samples, len(self.classes_))`.
   - `predict` gọi `predict_proba(X)` rồi lấy `self.classes_[np.argmax(proba, axis=1)]`.
   - *Lý do thiết kế:* Nhãn từ `predict` luôn nhất quán 100% với phân phối xác suất từ `predict_proba` (cả ở nút lá bình thường lẫn khi fallback tại nút cha).

**Ví dụ Fallback khi gặp giá trị chưa từng thấy (Play Tennis):**

| Mẫu đầu vào | Đường đi trên cây | Lý do & Nút dừng | `predict_proba` (`["No", "Yes"]`) | `predict` |
|---|---|---|---|---|
| `Outlook="Snow", ...` | Nút gốc `Outlook` không có nhánh `"Snow"` | Fallback ngay tại nút gốc (5 No, 9 Yes) | `[0.357143, 0.642857]` (`[5/14, 9/14]`) | `"Yes"` |
| `Outlook="Sunny", Humidity="Medium"` | `Outlook="Sunny"` → tới nút `Humidity`, không có `"Medium"` | Fallback tại nút con `Sunny` (3 No, 2 Yes) | `[0.6, 0.4]` (`[3/5, 2/5]`) | `"No"` |

---

#### 3.4.6. `get_depth()` & `get_n_leaves()` (dòng 127–135, 254–262)

- **Mục đích:** Cung cấp thông số kích thước cây đã huấn luyện (tương tự API của `sklearn.tree.DecisionTreeClassifier`) để kiểm tra độ sâu và độ phức tạp cây sau khi cắt tỉa/tuning.
- **Thuật toán:**
  - `get_depth()` gọi `_node_depth(self.tree_)`: trả về `0` nếu là nút lá (hoặc không có con), ngược lại `1 + max(...)` độ sâu các nút con.
  - `get_n_leaves()` gọi `_count_leaves(self.tree_)`: trả về `1` nếu là lá, ngược lại cộng tổng số lá của mọi nút con.
- Cả hai hàm đều gọi `check_is_fitted(self)` trước khi truy cập `self.tree_`.

---

## 4. Ví dụ tổng hợp đầu vào → đầu ra (End-to-End trong dự án Titanic)

Đoạn ví dụ dưới đây chạy trực tiếp `Pipeline` kết hợp [`TitanicDiscretePreprocessor`](../src/titanic/features.py) và `ID3Classifier` trên dữ liệu thật `data/train.csv` (891 mẫu):

```python
from pathlib import Path
from sklearn.pipeline import Pipeline
from titanic.data import load_train_data
from titanic.features import TitanicDiscretePreprocessor
from titanic.id3 import ID3Classifier

X_train, y_train = load_train_data(Path("data"))

pipeline = Pipeline(
    [
        ("prep", TitanicDiscretePreprocessor(age_bins=4, fare_bins=4)),
        ("clf", ID3Classifier(max_depth=4, min_samples_split=10, min_info_gain=0.005)),
    ]
)
pipeline.fit(X_train, y_train)

preds = pipeline.predict(X_train.iloc[:3])
probas = pipeline.predict_proba(X_train.iloc[:3])
```

**Kết quả quan sát thực tế khi chạy trên `data/train.csv`:**

- **Thông số cây huấn luyện được:**
  - Thuộc tính được chọn tại nút gốc: `"Title"` với `info_gain = 0.242927`.
  - Độ sâu cây (`get_depth()`): `4`.
  - Tổng số nút lá (`get_n_leaves()`): `86`.
- **Dự đoán 3 hành khách đầu tiên trong `data/train.csv`:**

| Hành khách (Index) | Nhãn thật (`Survived`) | `predict` | `predict_proba` (`[P(0), P(1)]`) |
|---|---|---|---|
| `0` (Nam, hạng 3, `Mr`) | `0` | `0` | `[0.9157, 0.0843]` |
| `1` (Nữ, hạng 1, `Mrs`) | `1` | `1` | `[0.0000, 1.0000]` |
| `2` (Nữ, hạng 3, `Miss`) | `1` | `0` | `[0.6000, 0.4000]` |
