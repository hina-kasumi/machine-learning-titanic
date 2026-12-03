# Titanic — Dự đoán khả năng sống sót

Dự án Machine Learning dự đoán khả năng sống sót của hành khách trên tàu Titanic (bài toán phân loại nhị phân với biến mục tiêu `Survived`: `0` = tử vong, `1` = sống sót), sử dụng bộ dữ liệu từ cuộc thi Kaggle **"Titanic - Machine Learning from Disaster"**.

> **Hiện trạng dự án:** Đã hoàn thiện pipeline **Decision Tree (ID3 thuần: Entropy, Information Gain, chia đa nhánh)** tự cài đặt từ đầu (`src/titanic/id3.py`), kèm tiền xử lý & rời rạc hóa chống data leakage (`src/titanic/features.py`), đánh giá chéo 5-fold `StratifiedKFold` đối chiếu với `DummyClassifier` (`src/titanic/evaluate.py`), tinh chỉnh siêu tham số (`src/titanic/train.py`), tạo file submission (`src/titanic/predict.py`) và bộ unit test (`tests/`). Ba thuật toán còn lại (Logistic Regression, SVM, Naive Bayes) chưa triển khai.

## Mục tiêu & Mô hình

- **Mục tiêu:** Tiền xử lý dữ liệu, feature engineering, huấn luyện, đánh giá và so sánh mô hình trên tập dữ liệu Titanic.
- **Chỉ số đánh giá:** Accuracy là chỉ số chính (theo dõi thêm Precision, Recall, F1, ROC-AUC) qua 5-fold `StratifiedKFold` (`shuffle=True, random_state=42`).
- **Các thuật toán theo quy ước dự án:**
  1. Logistic Regression *(chưa triển khai)*
  2. **Decision Tree (ID3 thuần)** *(đã triển khai)*
  3. SVM *(chưa triển khai)*
  4. Naive Bayes (`GaussianNB` mặc định) *(chưa triển khai)*
  - Baseline tham chiếu: `DummyClassifier(strategy="most_frequent")` *(đã triển khai)*

## Kết quả Cross-Validation (ID3 vs Baseline)

Kết quả chạy thực tế trên `data/train.csv` (891 mẫu, 5-fold `StratifiedKFold`, `random_state=42`) với siêu tham số tốt nhất từ `GridSearchCV` (`max_depth=5`, `min_samples_split=10`, `min_info_gain=0.0`, `age_bins=4`, `fare_bins=4`):

| Mô hình | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Decision Tree (ID3)** | **0.8305 ± 0.0040** | 0.8285 ± 0.0084 | 0.7046 ± 0.0224 | 0.7612 ± 0.0104 | 0.8424 ± 0.0328 |
| Dummy (`most_frequent`) | 0.6162 ± 0.0023 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 |

- Mô hình tốt nhất lưu tại `models/decision_tree.joblib` (độ sâu cây: `5`, số lá: `118`).
- Chi tiết chỉ số từng fold lưu tại `reports/decision_tree_metrics.json`.
- File dự đoán trên `data/test.csv` lưu tại `reports/submission_decision_tree.csv` (418 dòng, 2 cột `PassengerId`, `Survived`, 148 dự đoán sống sót, khớp định dạng `data/gender_submission.csv`).

## Yêu cầu môi trường

- Python `>= 3.13` (`.python-version`: `3.13`)
- [uv](https://docs.astral.sh/uv/) để quản lý môi trường và dependency (`pyproject.toml`, `uv.lock`)
- Thư viện chính: `pandas`, `scikit-learn`, `joblib`, `kagglehub` (dev: `pytest`, `ruff`)

## Cài đặt

```bash
uv sync
```

Lệnh trên tạo môi trường `.venv` và cài đặt gói `titanic` cùng các thư viện phụ thuộc.

## Dữ liệu

Dữ liệu được lưu tại thư mục `data/` (được bỏ qua trong `.gitignore`, không sửa các file gốc):

- `data/train.csv`: 891 dòng dữ liệu huấn luyện (có nhãn `Survived`)
- `data/test.csv`: 418 dòng dữ liệu kiểm tra (không có `Survived`)
- `data/gender_submission.csv`: 418 dòng mẫu định dạng file nộp bài (`PassengerId`, `Survived`)

<details>
<summary>Mô tả các cột dữ liệu</summary>

| Cột | Ý nghĩa |
| --- | --- |
| `PassengerId` | Mã hành khách (không dùng làm feature) |
| `Survived` | Nhãn: `0` = tử vong, `1` = sống sót (chỉ có trong `train.csv`) |
| `Pclass` | Hạng vé (`1`, `2`, `3`) |
| `Name` | Tên hành khách |
| `Sex` | Giới tính |
| `Age` | Tuổi (có giá trị thiếu) |
| `SibSp` | Số anh chị em / vợ chồng đi cùng |
| `Parch` | Số cha mẹ / con đi cùng |
| `Ticket` | Số vé |
| `Fare` | Giá vé |
| `Cabin` | Số cabin (thiếu nhiều) |
| `Embarked` | Cảng lên tàu (`C`, `Q`, `S`; có giá trị thiếu) |

</details>

## Cấu trúc thư mục hiện tại

```text
.
├── .agents/                         # Quy tắc và plan làm việc của agent
├── data/                            # Dữ liệu gốc (train.csv, test.csv, gender_submission.csv)
├── docs/                            # Tài liệu giải thích chi tiết các module
├── models/
│   └── decision_tree.joblib         # Pipeline ID3 đã huấn luyện tốt nhất
├── reports/
│   ├── decision_tree_metrics.json   # Báo cáo chỉ số 5-fold CV (ID3 vs Dummy)
│   └── submission_decision_tree.csv # File dự đoán trên test.csv (418 dòng)
├── src/
│   └── titanic/
│       ├── __init__.py              # Entry point `main` cho script `titanic`
│       ├── __main__.py              # Cho phép chạy `python -m titanic`
│       ├── data.py                  # Đọc và kiểm tra hợp lệ train.csv / test.csv
│       ├── dataset.py               # Hàm & CLI tải dữ liệu competition qua kagglehub
│       ├── evaluate.py              # Đánh giá 5-fold StratifiedKFold + Dummy baseline
│       ├── features.py              # Feature engineering & rời rạc hóa chống data leakage
│       ├── id3.py                   # Thuật toán ID3 thuần (Entropy, Information Gain)
│       ├── predict.py               # Nạp model, dự đoán test.csv và kiểm tra submission
│       └── train.py                 # GridSearchCV chọn siêu tham số và lưu model/metrics
├── tests/
│   ├── test_data.py
│   ├── test_dataset.py
│   ├── test_features.py
│   ├── test_id3.py
│   ├── test_predict.py
│   └── test_train_evaluate.py
├── pyproject.toml                   # Cấu hình project và dependency
├── uv.lock                          # Khóa phiên bản package
├── .python-version                  # Phiên bản Python (3.13)
├── .gitignore
└── README.md
```

## Cách chạy dự án

### 1. Huấn luyện, đánh giá và tạo submission (ID3)

```bash
# Đánh giá Pipeline ID3 mặc định & DummyClassifier bằng 5-fold StratifiedKFold
uv run python -m titanic.evaluate

# Tinh chỉnh siêu tham số bằng GridSearchCV, lưu model và cập nhật báo cáo JSON
uv run python -m titanic.train

# Dự đoán data/test.csv và xuất reports/submission_decision_tree.csv
uv run python -m titanic.predict
```

> Nếu chạy trực tiếp trong môi trường ảo mà không qua `uv`, thay `uv run python` bằng `.venv/bin/python`.

### 2. Tải dữ liệu từ Kaggle (khi cần tải lại)

Dữ liệu đã có sẵn trong `data/`. Nếu cần tải lại, hãy cấu hình xác thực Kaggle (`KAGGLE_API_TOKEN`, `KAGGLE_USERNAME`/`KAGGLE_KEY` hoặc `~/.kaggle/kaggle.json`) và chấp nhận luật competition trên Kaggle, sau đó chạy:

```bash
uv run titanic -o data -f
```

### 3. Kiểm thử và kiểm tra chất lượng code

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```
