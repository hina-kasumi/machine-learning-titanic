# Tài liệu giải thích `src/titanic/data.py`

Module [`src/titanic/data.py`](../src/titanic/data.py) chịu trách nhiệm **đọc các file CSV từ thư mục dữ liệu, kiểm tra tính hợp lệ của schema cột (validation), và tách rõ dữ liệu thành đặc trưng (`X`), nhãn mục tiêu (`y`), hoặc mã hành khách (`PassengerId`)** trước khi đưa vào pipeline Machine Learning.

---

## 1. Ý tưởng thiết kế & Vai trò trong dự án

Trong một dự án Machine Learning, việc đọc dữ liệu không chỉ là gọi `pd.read_csv(...)` rồi dùng ngay. Module `data.py` giải quyết 4 vấn đề cốt lõi:

1. **Fail-fast (báo lỗi sớm và rõ ràng):** Nếu file CSV bị thiếu, đường dẫn sai, hoặc file bị thiếu cột quan trọng (ví dụ thiếu cột `Sex` hay `Survived`), chương trình sẽ dừng ngay lập tức với thông báo lỗi rõ nghĩa (`FileNotFoundError` hoặc `ValueError`), thay vì chạy tiếp rồi chết ở sâu bên trong bước tiền xử lý.
2. **Tách biệt rạch ròi vai trò các cột:**
   - `PassengerId` chỉ là mã định danh, **không phải đặc trưng** (đưa vào mô hình sẽ gây học vẹt theo số thứ tự). Tuy nhiên ở tập `test.csv`, ta vẫn cần giữ `PassengerId` tách riêng để ghép vào file dự đoán nộp bài (`submission.csv`).
   - `Survived` là nhãn mục tiêu (`0` = tử vong, `1` = sống sót), chỉ có ở tập `train.csv`.
   - 10 cột còn lại (`REQUIRED_FEATURE_COLUMNS`) mới là đầu vào `X` cho bước feature engineering.
3. **Bảo vệ dữ liệu gốc:** Mọi hàm chỉ đọc dữ liệu ở chế độ read-only (`pd.read_csv`), không sửa đổi file gốc trong `data/`.
4. **Chuẩn hóa đường dẫn bằng `pathlib.Path`:** Chấp nhận đầu vào kiểu `str | Path` để code chạy nhất quán trên nhiều hệ điều hành.

> **Phân biệt với [`src/titanic/dataset.py`](../src/titanic/dataset.py):** `dataset.py` dùng để **tải dữ liệu từ Kaggle** qua `kagglehub` về ổ đĩa, còn `data.py` dùng để **đọc và kiểm tra dữ liệu đã có sẵn** trong thư mục `data/`.

---

## 2. Các hằng số (Constants)

| Hằng số | Giá trị | Ý nghĩa |
|---|---|---|
| `DEFAULT_DATA_DIR` | `Path("data")` | Thư mục mặc định chứa `train.csv` và `test.csv`. |
| `ID_COLUMN` | `"PassengerId"` | Tên cột mã định danh hành khách. |
| `TARGET_COLUMN` | `"Survived"` | Tên cột nhãn mục tiêu (0 hoặc 1). |
| `REQUIRED_FEATURE_COLUMNS` | `("Pclass", "Name", "Sex", "Age", "SibSp", "Parch", "Ticket", "Fare", "Cabin", "Embarked")` | Bộ 10 cột đặc trưng thô bắt buộc phải có ở cả tập train và tập test. |

---

## 3. Luồng xử lý tổng quát

```text
data/train.csv ──▶ load_train_data() ──▶ load_dataset(..., 10 features + Survived)
                                                │
                                                ├── X_train: 10 cột đặc trưng (bỏ PassengerId, Survived)
                                                └── y_train: Series int (Survived)

data/test.csv  ──▶ load_test_data()  ──▶ load_dataset(..., PassengerId + 10 features)
                                                │
                                                ├── X_test: 10 cột đặc trưng (bỏ PassengerId)
                                                └── passenger_ids: Series int (PassengerId)
```

---

## 4. Chi tiết từng hàm & Thuật toán

### 4.1. `load_dataset(csv_path, required_columns=None) -> pd.DataFrame`

**Mục đích:** Hàm nền tảng dùng chung để đọc một file CSV bất kỳ và kiểm tra xem các cột bắt buộc có tồn tại đủ hay không.

**Tham số:**
- `csv_path: str | Path`: Đường dẫn tới file CSV.
- `required_columns: Sequence[str] | None = None`: Danh sách tên các cột bắt buộc phải có. Nếu là `None`, hàm bỏ qua bước kiểm tra cột.

**Thuật toán từng bước:**
1. Chuyển `csv_path` sang đối tượng `Path(csv_path)`.
2. Kiểm tra `path.is_file()`:
   - Nếu đường dẫn không tồn tại hoặc trỏ vào thư mục (không phải file), ném ngoại lệ `FileNotFoundError("Không tìm thấy file dữ liệu: ...")`.
3. Đọc toàn bộ file CSV vào DataFrame bằng `pd.read_csv(path)`.
4. Nếu `required_columns is not None`:
   - Tạo danh sách `missing = [col for col in required_columns if col not in df.columns]`.
   - Nếu `missing` không rỗng, ném `ValueError("Thiếu cột bắt buộc trong ...: ...")`.
5. Trả về `df`.

**Lưu ý hành vi:**
- Hàm kiểm tra theo nguyên tắc **tập con bắt buộc**: file CSV có thêm cột phụ ngoài `required_columns` vẫn hợp lệ và các cột đó vẫn nằm trong `df` trả về.

**Ví dụ:**

```python
from titanic.data import load_dataset

# 1. Đọc thành công và kiểm tra 2 cột bắt buộc
df = load_dataset("data/train.csv", required_columns=("Pclass", "Sex"))

# 2. Nếu đường dẫn không tồn tại -> FileNotFoundError
# load_dataset("data/khong_ton_tai.csv")

# 3. Nếu file thiếu cột yêu cầu -> ValueError: Thiếu cột bắt buộc trong ...
# Giả sử bad.csv chỉ có cột Pclass:
# load_dataset("bad.csv", required_columns=("Pclass", "Sex"))
```

---

### 4.2. `load_train_data(data_dir=DEFAULT_DATA_DIR) -> tuple[pd.DataFrame, pd.Series]`

**Mục đích:** Đọc tập huấn luyện (`train.csv`) và tách sẵn thành cặp `(X_train, y_train)` để đưa thẳng vào `pipeline.fit(X_train, y_train)` hoặc cross-validation.

**Tham số:**
- `data_dir: str | Path = Path("data")`: Thư mục chứa file `train.csv`.

**Thuật toán từng bước:**
1. Ghép đường dẫn `train_path = Path(data_dir) / "train.csv"`.
2. Gọi `load_dataset(train_path, required_columns=(*REQUIRED_FEATURE_COLUMNS, TARGET_COLUMN))`:
   - Kiểm tra file phải có đủ **10 cột đặc trưng** + **1 cột `Survived`** (tổng 11 cột bắt buộc).
   - Chú ý: `PassengerId` **không** bắt buộc ở bước kiểm tra này (nếu có thì sẽ bị loại ở bước 3; nếu không có thì vẫn chạy bình thường).
3. Tạo `features` (`X_train`) bằng cách bỏ `PassengerId` (nếu có trong `df.columns`) và `Survived`:
   ```python
   features = df.drop(columns=[col for col in (ID_COLUMN, TARGET_COLUMN) if col in df.columns])
   ```
4. Tạo `target` (`y_train`) bằng `df[TARGET_COLUMN].astype(int)` để đảm bảo nhãn có kiểu số nguyên (`0`/`1`).
5. Trả về tuple `(features, target)`.

**Ví dụ thực tế trên `data/train.csv`:**

Dòng đầu tiên trong `data/train.csv`:
```csv
PassengerId,Survived,Pclass,Name,Sex,Age,SibSp,Parch,Ticket,Fare,Cabin,Embarked
1,0,3,"Braund, Mr. Owen Harris",male,22,1,0,A/5 21171,7.25,,S
```

Khi gọi `load_train_data()`:
```python
from titanic.data import load_train_data

x_train, y_train = load_train_data("data")
print(x_train.shape)  # (891, 10)
print(y_train.shape)  # (891,)
print(list(x_train.columns))
# ['Pclass', 'Name', 'Sex', 'Age', 'SibSp', 'Parch', 'Ticket', 'Fare', 'Cabin', 'Embarked']
print(y_train.iloc[0])  # 0
```
Cột `PassengerId` và `Survived` đã được tách khỏi `x_train`.

---

### 4.3. `load_test_data(data_dir=DEFAULT_DATA_DIR) -> tuple[pd.DataFrame, pd.Series]`

**Mục đích:** Đọc tập kiểm tra (`test.csv`), tách phần đặc trưng `X_test` để mô hình dự đoán và giữ riêng chuỗi `PassengerId` để tạo file nộp bài (`submission.csv`).

**Tham số:**
- `data_dir: str | Path = Path("data")`: Thư mục chứa file `test.csv`.

**Thuật toán từng bước:**
1. Ghép đường dẫn `test_path = Path(data_dir) / "test.csv"`.
2. Gọi `load_dataset(test_path, required_columns=(ID_COLUMN, *REQUIRED_FEATURE_COLUMNS))`:
   - Bắt buộc phải có `PassengerId` và đủ 10 cột đặc trưng (vì thiếu `PassengerId` thì không thể xuất file submission hợp lệ).
   - Không yêu cầu cột `Survived` (tập test của Kaggle không có nhãn).
3. Trích `passenger_ids = df[ID_COLUMN].astype(int)`.
4. Bỏ `PassengerId` để lấy `features = df.drop(columns=[ID_COLUMN])`.
5. Trả về tuple `(features, passenger_ids)`.

**Ví dụ thực tế trên `data/test.csv`:**

Dòng đầu tiên trong `data/test.csv`:
```csv
PassengerId,Pclass,Name,Sex,Age,SibSp,Parch,Ticket,Fare,Cabin,Embarked
892,3,"Kelly, Mr. James",male,34.5,0,0,330911,7.8292,,Q
```

Khi gọi `load_test_data()`:
```python
from titanic.data import load_test_data

x_test, passenger_ids = load_test_data("data")
print(x_test.shape)         # (418, 10)
print(passenger_ids.shape)  # (418,)
print(passenger_ids.iloc[0])  # 892
```

---

## 5. Tổng kết nhanh

- Dùng `load_train_data()` khi huấn luyện hoặc đánh giá cross-validation: nhận `(X_train, y_train)` với `X_train` gồm đúng 10 cột đặc trưng thô.
- Dùng `load_test_data()` khi dự đoán cuối cùng: nhận `(X_test, passenger_ids)` với `X_test` cùng 10 cột đặc trưng và `passenger_ids` khớp 418 hành khách để ghi `submission.csv`.
- Dùng `load_dataset()` khi cần đọc một file CSV tùy ý có kiểm tra danh sách cột bắt buộc.
