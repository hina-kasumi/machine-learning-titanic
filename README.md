# Titanic — Dự đoán khả năng sống sót

Dự án Machine Learning dự đoán khả năng sống sót của hành khách trên tàu Titanic (bài toán phân loại nhị phân với biến mục tiêu `Survived`: `0` = tử vong, `1` = sống sót), sử dụng bộ dữ liệu từ cuộc thi Kaggle **"Titanic - Machine Learning from Disaster"**.

> **Hiện trạng dự án:** Đã hoàn thiện cả 2 pipeline tự cài đặt từ đầu: **Decision Tree (ID3 thuần)** (`src/titanic/id3.py`) và **Categorical Naive Bayes** (`src/titanic/naive_bayes.py`), kèm tiền xử lý & rời rạc hóa chống data leakage (`src/titanic/features.py`), đánh giá chéo 5-fold `StratifiedKFold` đối chiếu với `DummyClassifier` (`src/titanic/evaluate.py`), tinh chỉnh siêu tham số (`src/titanic/train.py`), tạo file submission (`src/titanic/predict.py`) và bộ unit test (`tests/`).

## Mục tiêu & Mô hình

- **Mục tiêu:** Tiền xử lý dữ liệu, feature engineering, huấn luyện, đánh giá và so sánh mô hình trên tập dữ liệu Titanic.
- **Chỉ số đánh giá:** Accuracy là chỉ số chính (theo dõi thêm Precision, Recall, F1, ROC-AUC) qua 5-fold `StratifiedKFold` (`shuffle=True, random_state=42`).
- **Các thuật toán đã triển khai:**
  1. **Decision Tree (ID3 thuần)** (`src/titanic/id3.py` — Entropy, Information Gain, chia đa nhánh)
  2. **Categorical Naive Bayes thuần** (`src/titanic/naive_bayes.py` — làm mịn Laplace/Lidstone, log-sum-exp)
  - Baseline tham chiếu: `DummyClassifier(strategy="most_frequent")`

## Kết quả Cross-Validation (ID3 vs Categorical Naive Bayes vs Baseline)

Kết quả chạy thực tế trên `data/train.csv` (891 mẫu, 5-fold `StratifiedKFold`, `random_state=42`) sau tinh chỉnh siêu tham số bằng `GridSearchCV`:

| Mô hình | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Decision Tree (ID3)** | **0.8305 ± 0.0040** | 0.8285 ± 0.0084 | 0.7046 ± 0.0224 | 0.7612 ± 0.0104 | 0.8424 ± 0.0328 |
| **Categorical Naive Bayes** | 0.7890 ± 0.0142 | 0.6981 ± 0.0280 | **0.7981 ± 0.0224** | 0.7441 ± 0.0112 | **0.8438 ± 0.0211** |
| Dummy (`most_frequent`) | 0.6162 ± 0.0023 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 |

- **Decision Tree (ID3):** siêu tham số tốt nhất `max_depth=5`, `min_samples_split=10`, `min_info_gain=0.0`, `age_bins=4`, `fare_bins=4`; lưu tại `models/decision_tree.joblib` (độ sâu cây: `5`, số lá: `118`), báo cáo tại `reports/decision_tree_metrics.json`, dự đoán `data/test.csv` tại `reports/submission_decision_tree.csv` (418 dòng, 148 dự đoán sống sót).
- **Categorical Naive Bayes:** siêu tham số tốt nhất `alpha=5.0`, `fit_prior=False`, `age_bins=5`, `fare_bins=5`; lưu tại `models/naive_bayes.joblib`, báo cáo so sánh tại `reports/naive_bayes_metrics.json`, dự đoán `data/test.csv` tại `reports/submission_naive_bayes.csv` (418 dòng, 186 dự đoán sống sót, khớp định dạng `data/gender_submission.csv`).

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
│   ├── decision_tree.joblib         # Pipeline ID3 đã huấn luyện tốt nhất
│   └── naive_bayes.joblib           # Pipeline Categorical Naive Bayes tốt nhất
├── reports/
│   ├── decision_tree_metrics.json   # Báo cáo chỉ số 5-fold CV (ID3 vs Dummy)
│   ├── naive_bayes_metrics.json     # Báo cáo chỉ số 5-fold CV (NB vs ID3 vs Dummy)
│   ├── submission_decision_tree.csv # File dự đoán ID3 trên test.csv (418 dòng)
│   └── submission_naive_bayes.csv   # File dự đoán Naive Bayes trên test.csv (418 dòng)
├── src/
│   └── titanic/
│       ├── __init__.py              # Entry point `main` cho script `titanic`
│       ├── __main__.py              # Cho phép chạy `python -m titanic`
│       ├── _discrete.py             # Helper nội bộ chuẩn hóa/kiểm tra dữ liệu rời rạc
│       ├── data.py                  # Đọc và kiểm tra hợp lệ train.csv / test.csv
│       ├── dataset.py               # Hàm & CLI tải dữ liệu competition qua kagglehub
│       ├── evaluate.py              # Đánh giá 5-fold StratifiedKFold (ID3, NB, Dummy)
│       ├── features.py              # Feature engineering & rời rạc hóa chống data leakage
│       ├── id3.py                   # Thuật toán ID3 thuần (Entropy, Information Gain)
│       ├── naive_bayes.py           # Thuật toán Categorical Naive Bayes thuần (Laplace)
│       ├── pipelines.py             # Cấu hình ModelSpec và hàm dựng Pipeline theo mô hình
│       ├── predict.py               # Nạp model, dự đoán test.csv và kiểm tra submission
│       └── train.py                 # GridSearchCV chọn siêu tham số và lưu model/metrics
├── tests/
│   ├── test_data.py
│   ├── test_dataset.py
│   ├── test_features.py
│   ├── test_id3.py
│   ├── test_naive_bayes.py
│   ├── test_predict.py
│   └── test_train_evaluate.py
├── pyproject.toml                   # Cấu hình project và dependency
├── uv.lock                          # Khóa phiên bản package
├── .python-version                  # Phiên bản Python (3.13)
├── .gitignore
└── README.md
```

## Cách chạy dự án

### 1. Huấn luyện, đánh giá và tạo submission

```bash
# Đánh giá 5-fold StratifiedKFold mặc định cho ID3, Categorical NB & DummyClassifier
uv run python -m titanic.evaluate --model all

# Tinh chỉnh siêu tham số (ID3) bằng GridSearchCV, lưu model và cập nhật báo cáo JSON
uv run python -m titanic.train --model id3

# Tinh chỉnh siêu tham số (Categorical Naive Bayes) và xuất báo cáo so sánh
uv run python -m titanic.train --model naive_bayes

# Dự đoán data/test.csv cho ID3 hoặc Categorical Naive Bayes
uv run python -m titanic.predict --model id3
uv run python -m titanic.predict --model naive_bayes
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
