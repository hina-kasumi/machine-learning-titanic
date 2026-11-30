# Titanic — Dự đoán khả năng sống sót

Dự án Machine Learning dự đoán khả năng sống sót của hành khách trên tàu Titanic (bài toán phân loại nhị phân với biến mục tiêu `Survived`: `0` = tử vong, `1` = sống sót), sử dụng bộ dữ liệu từ cuộc thi Kaggle **"Titanic - Machine Learning from Disaster"**.

> **Hiện trạng dự án:** Repo hiện đã có phần tải dữ liệu Kaggle qua `kagglehub` (`src/titanic/dataset.py`), bộ dữ liệu trong `data/` và unit test (`tests/test_dataset.py`). Các bước pipeline ML (`data.py`, `features.py`, `train.py`, `evaluate.py`, `predict.py`), `notebooks/`, `models/` và `reports/` là cấu trúc dự kiến theo quy ước dự án và chưa được triển khai.

## Mục tiêu & Mô hình

- **Mục tiêu:** Tiền xử lý dữ liệu, feature engineering, huấn luyện, đánh giá và so sánh mô hình trên tập dữ liệu Titanic.
- **Chỉ số đánh giá:** Accuracy là chỉ số chính (theo dõi thêm Precision, Recall, F1, ROC-AUC) qua cross-validation.
- **Các thuật toán sử dụng (theo quy ước dự án):**
  1. Logistic Regression
  2. Decision Tree
  3. SVM
  4. Naive Bayes (`GaussianNB` mặc định)

## Yêu cầu môi trường

- Python `>= 3.13` (`.python-version`: `3.13`)
- [uv](https://docs.astral.sh/uv/) để quản lý môi trường và dependency (`pyproject.toml`, `uv.lock`)
- Thư viện đã khai báo hiện tại: `kagglehub>=1.0.3`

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
├── .agents/                 # Quy tắc và plan làm việc của agent
├── data/                    # Dữ liệu gốc (train.csv, test.csv, gender_submission.csv)
├── src/
│   └── titanic/
│       ├── __init__.py      # Entry point `main` cho script `titanic`
│       ├── __main__.py      # Cho phép chạy `python -m titanic`
│       └── dataset.py       # Hàm & CLI tải dữ liệu competition qua kagglehub
├── tests/
│   └── test_dataset.py      # Unit test cho module tải dữ liệu
├── pyproject.toml           # Cấu hình project và dependency
├── uv.lock                  # Khóa phiên bản package
├── .python-version          # Phiên bản Python (3.13)
├── .gitignore
└── README.md
```

## Cách chạy dự án

### 1. Tải dữ liệu từ Kaggle

Dữ liệu đã có sẵn trong `data/`. Nếu cần tải lại, hãy cấu hình xác thực Kaggle (`KAGGLE_API_TOKEN`, `KAGGLE_USERNAME`/`KAGGLE_KEY` hoặc `~/.kaggle/kaggle.json`) và chấp nhận luật competition trên Kaggle, sau đó chạy:

```bash
# Tải mặc định competition 'titanic' vào thư mục data/
uv run titanic

# Hoặc chạy qua module
uv run python -m titanic
uv run python -m titanic.dataset

# Tùy chỉnh thư mục lưu (-o/--output-dir) hoặc buộc tải lại (-f/--force)
uv run titanic -o data -f
```

> Nếu chạy trực tiếp trong môi trường ảo mà không qua `uv`, dùng `.venv/bin/titanic` hoặc `.venv/bin/python -m titanic`.

Gọi trực tiếp trong Python:

```python
from titanic.dataset import download_data

path = download_data("titanic", output_dir="data", force_download=True)
```

### 2. Chạy kiểm thử

Chạy bộ unit test hiện có bằng `unittest`:

```bash
uv run python -m unittest discover -s tests -v
# Hoặc trực tiếp:
.venv/bin/python -m unittest discover -s tests -v
```

> Lưu ý: `pytest` và `ruff` (`uv run pytest`, `uv run ruff check .`, `uv run ruff format .`) thuộc quy ước dev của dự án trong `.agents/AGENTS.md`, nhưng hiện chưa được thêm vào `pyproject.toml`.
