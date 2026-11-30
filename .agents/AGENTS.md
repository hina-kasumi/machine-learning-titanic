# AGENTS.md

## Tổng quan dự án

Dự án xây dựng mô hình Machine Learning dự đoán khả năng sống sót của hành khách trên tàu Titanic (bài toán phân loại nhị phân, biến mục tiêu `Survived`: 0 = tử vong, 1 = sống sót).

- Mục tiêu: tiền xử lý dữ liệu, feature engineering, huấn luyện, đánh giá và so sánh các mô hình
- Chỉ số đánh giá chính: Accuracy (ngoài ra theo dõi Precision, Recall, F1, ROC-AUC)

## Môi trường và công cụ

- Ngôn ngữ: Python 3.13
- Trình quản lý package/môi trường: **uv** (không dùng pip, poetry hay conda)
- Khai báo dependency trong `pyproject.toml`, khóa phiên bản trong `uv.lock`

### Lệnh thường dùng

```bash
uv sync                      # cài đặt môi trường từ pyproject.toml / uv.lock
uv add <package>             # thêm thư viện mới
uv add --dev <package>       # thêm thư viện cho dev (pytest, ruff, ...)
uv remove <package>          # gỡ thư viện
uv run python <file>.py      # chạy script trong môi trường dự án
uv run pytest                # chạy test
uv run ruff check .          # lint
uv run ruff format .         # format
uv run jupyter lab           # mở notebook (nếu có cài jupyter)
```

Luôn chạy code qua `uv run ...`, không gọi `python` hay `pip` trực tiếp.

## Dữ liệu

- Nguồn: cuộc thi Kaggle **"Titanic - Machine Learning from Disaster"** (https://www.kaggle.com/competitions/titanic)
- Dữ liệu **đã được tải sẵn** trong thư mục `data/`. Không cần và không được tải lại từ Kaggle
- Các file:
  - `data/train.csv`: 891 dòng, có cột `Survived` (nhãn)
  - `data/test.csv`: 418 dòng, **không có** cột `Survived`
  - `data/gender_submission.csv`: file nộp bài mẫu (chỉ để tham chiếu định dạng)
- Các file gốc trong `data/` là read-only: không sửa, không ghi đè, không xóa
- Dữ liệu đã xử lý hoặc file trung gian lưu ở `data/processed/` (tạo nếu chưa có)
- `data/` nằm trong `.gitignore`, không commit dữ liệu lên git
- Không tìm cách lấy nhãn thật của `test.csv` từ nguồn bên ngoài
- Khi cần thống kê từ `test.csv` (ví dụ giá trị để điền thiếu), phải nêu rõ trong code để tránh data leakage

### Mô tả các cột

| Cột | Ý nghĩa |
|---|---|
| `PassengerId` | Mã hành khách (không dùng làm feature) |
| `Survived` | Nhãn: 0 = tử vong, 1 = sống sót (chỉ có trong train) |
| `Pclass` | Hạng vé (1, 2, 3) |
| `Name` | Tên (có thể trích danh xưng `Title`) |
| `Sex` | Giới tính |
| `Age` | Tuổi (có giá trị thiếu) |
| `SibSp` | Số anh chị em/vợ chồng đi cùng |
| `Parch` | Số cha mẹ/con đi cùng |
| `Ticket` | Số vé |
| `Fare` | Giá vé |
| `Cabin` | Số cabin (thiếu rất nhiều) |
| `Embarked` | Cảng lên tàu (C, Q, S; có giá trị thiếu) |

## Cấu trúc thư mục

> Điều chỉnh cho khớp với cấu trúc thực tế của dự án.

```
.
├── AGENTS.md
├── pyproject.toml
├── uv.lock
├── .python-version
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── gender_submission.csv
│   └── processed/           # dữ liệu đã xử lý
├── notebooks/               # EDA và thử nghiệm
├── src/
│   └── titanic/
│       ├── data.py          # đọc và làm sạch dữ liệu
│       ├── features.py      # feature engineering
│       ├── train.py         # huấn luyện mô hình
│       ├── evaluate.py      # đánh giá mô hình
│       └── predict.py       # dự đoán và tạo file submission
├── models/                  # mô hình đã lưu (.joblib, ...)
├── reports/                 # biểu đồ, kết quả
└── tests/
```

## Quy ước code

- Tuân thủ PEP 8, dùng type hints cho hàm công khai
- Đặt tên biến, hàm bằng `snake_case`; class bằng `PascalCase`
- Docstring ngắn gọn cho hàm quan trọng
- Format và lint bằng `ruff`
- Dùng `pathlib.Path` thay cho nối chuỗi đường dẫn
- Không hard-code đường dẫn tuyệt đối

## Quy ước Machine Learning

- Luôn cố định `random_state` (ví dụ `42`) để kết quả tái lập được
- Tách train/validation trước khi fit bất kỳ bước tiền xử lý nào, **tránh data leakage**
- Dùng `sklearn.pipeline.Pipeline` / `ColumnTransformer` để gộp tiền xử lý và mô hình
- Đánh giá bằng cross-validation (ví dụ `StratifiedKFold`), không chỉ dựa vào một lần chia
- Không dùng `test.csv` để huấn luyện hoặc chọn mô hình
- Chọn mô hình dựa trên điểm cross-validation trên `train.csv`

### Gợi ý feature engineering

- `Title` trích từ `Name` (Mr, Mrs, Miss, Master, ...), gộp các danh xưng hiếm
- `FamilySize = SibSp + Parch + 1`, `IsAlone`
- Điền giá trị thiếu: `Age` (theo `Title`/`Pclass`), `Embarked` (mode), `Fare` (median)
- `HasCabin` hoặc `Deck` lấy từ ký tự đầu của `Cabin`

## Thuật toán sử dụng

Chỉ dùng 4 thuật toán sau (không tự thêm thuật toán khác khi chưa được yêu cầu):

1. Logistic Regression
2. Decision Tree
3. SVM
4. Naive Bayes

- Mỗi mô hình nằm trong một `Pipeline` riêng (preprocessor + model)
- Logistic Regression và SVM cần scale đặc trưng số; Decision Tree không bắt buộc
- Naive Bayes mặc định dùng `GaussianNB`; nếu thử biến thể khác (`BernoulliNB`, `CategoricalNB`) phải ghi rõ trong plan
- Tất cả được so sánh bằng cùng một quy trình cross-validation và cùng tập đặc trưng
- Có thể dùng `DummyClassifier` làm mốc tham chiếu (baseline), không tính là thuật toán chính

## Định dạng đầu ra

File dự đoán (`submission.csv`) gồm đúng 2 cột `PassengerId`, `Survived` (giá trị 0 hoặc 1) và đủ 418 dòng, theo định dạng của `data/gender_submission.csv`.

## Quy tắc làm việc cho agent

1. Đọc file này và `pyproject.toml` trước khi thay đổi bất kỳ thứ gì
2. Không chỉnh sửa hay xóa các file gốc trong `data/`
3. Không commit dữ liệu, mô hình nặng hoặc thông tin bí mật (API key, token, `kaggle.json`)
4. Thêm thư viện bằng `uv add`, không sửa tay `uv.lock`
5. Khi thêm tính năng mới (mức 3), viết hoặc cập nhật test tương ứng trong `tests/`
6. Giữ thay đổi nhỏ, tập trung, và giải thích ngắn gọn lý do khi sửa code
7. Trước khi kết thúc, chạy `uv run ruff check .` và test liên quan để đảm bảo không lỗi
8. Nếu yêu cầu chưa rõ (ví dụ chọn mô hình, chỉ số đánh giá), hỏi lại thay vì tự giả định
9. Chỉ nộp bài lên Kaggle khi người dùng yêu cầu rõ ràng

## Quy trình làm việc: Plan → Duyệt → Thực thi

Plan và trạng thái làm việc lưu trong `.agents/state/`.

### Khi nào cần plan

Có 3 mức, xác định theo quy mô và rủi ro của việc:

**Mức 1: Hỏi đáp, không sửa gì.** Giải thích code/khái niệm, review, so sánh phương án, tra cứu. Trả lời trực tiếp, không tạo file, không sửa gì. Nếu cuộc hỏi đáp dẫn đến việc cần sửa, hỏi người dùng có muốn làm không, đừng tự làm.

**Mức 2: Việc nhỏ, làm luôn, không cần plan.** Thay đổi nhỏ, rõ ràng, dễ kiểm tra và dễ quay lui. Ví dụ:
- Sửa vài dòng trong một hàm hoặc một file
- Đổi tên biến/hàm trong phạm vi một file
- Sửa lỗi chính tả, typo, comment, docstring, type hint
- Sửa lỗi cú pháp hoặc lỗi lint đơn giản
- Điều chỉnh một tham số, một giá trị cấu hình
- Thêm một hàm nhỏ độc lập, không ảnh hưởng chỗ khác

Với mức 2: làm ngay, sau đó báo ngắn gọn đã sửa gì ở file nào. Vẫn chạy `uv run ruff check .` và test liên quan nếu có.

**Mức 3: Việc lớn, phải lập plan trước.** Chỉ cần một trong các dấu hiệu sau:
- Đụng đến từ 3 file trở lên, hoặc tạo mới nhiều file
- Thay đổi cấu trúc, kiến trúc, đổi tên/di chuyển/xóa file hoặc thư mục
- Thêm/gỡ/nâng cấp thư viện (`uv add`/`uv remove`)
- Thay đổi hành vi hoặc giao diện (tham số, giá trị trả về) của hàm đang được nhiều nơi dùng
- Huấn luyện mô hình, tạo/ghi đè dữ liệu hoặc file kết quả
- Việc nhiều bước, hoặc yêu cầu còn mơ hồ cần làm rõ
- Bất kỳ thay đổi nào khó quay lui

**Luôn hỏi trước, dù việc nhỏ:** xóa file/dữ liệu, ghi đè dữ liệu trong `data/`, chạy lệnh có tác dụng ngoài dự án (nộp bài Kaggle, push git, gọi dịch vụ bên ngoài).

**Khi không chắc việc thuộc mức 2 hay 3, chọn mức 3.** Người dùng có thể ép một việc lên mức 3 ("lập plan cho việc này") hoặc hạ xuống mức 2 ("làm luôn không cần plan").

### Quy tắc bắt buộc

1. **Chưa có plan được duyệt thì không sửa gì ngoài `.agents/state/`.** Trước khi lập plan chỉ được đọc file, chạy lệnh chỉ đọc để tìm hiểu
2. Tạo plan tại `.agents/state/plan.md` dựa trên `.agents/state/templates/PLAN_TEMPLATE.md`. Chỉ có một file plan (xem "Quy tắc file plan")
3. Quy mô plan tương ứng với độ lớn của việc: việc nhỏ thì plan ngắn (1-2 nhóm), việc lớn thì chia nhiều nhóm. Không chia nhỏ quá mức cần thiết
4. Các bước được gom nhóm với mã cố định: nhóm `A, B, C...`, bước con `A1, A2, B1...`, mỗi bước có checkbox `- [ ]`. Không đổi mã bước sau khi plan đã duyệt (bước thêm sau dùng mã mới, ví dụ `C4`, hoặc nhóm mới)
5. Viết plan xong thì **dừng lại**, báo người dùng đọc và chờ xác nhận
6. Chỉ coi là đã duyệt khi người dùng nói rõ ("duyệt", "approve", "làm bước A, B"). Im lặng hoặc câu trả lời mơ hồ không phải là duyệt
7. Phần "Giả định và câu hỏi" trong plan phải được người dùng trả lời hoặc chấp nhận trước khi làm các bước liên quan

### Quy tắc file plan

- Chỉ dùng **một file plan duy nhất**: `.agents/state/plan.md` (dựa trên `.agents/state/templates/PLAN_TEMPLATE.md`). Không tạo file kiểu `plan-<slug>.md`
- **Chưa có `plan.md`:** tạo mới
- **Đã có `plan.md` và có yêu cầu lớn mới (mức 3):** đọc trạng thái plan cũ rồi **hỏi người dùng chọn**, không tự quyết:

  | Trạng thái plan cũ | Lựa chọn đưa ra |
  |---|---|
  | `DONE` hoặc `CANCELLED` | Tạo plan mới (lưu bản cũ vào `.agents/state/archive/` rồi ghi `plan.md` mới), hoặc để người dùng nói rõ ý khác |
  | `DRAFT`, `APPROVED`, `IN_PROGRESS` (chưa xong) | (1) **Ghi đè**: bỏ plan cũ, lưu bản cũ vào `archive/` rồi tạo plan mới; (2) **Giữ plan cũ**: làm xong plan cũ trước, yêu cầu mới để sau; (3) **Gộp**: thêm yêu cầu mới thành các nhóm bước mới (mã tiếp theo) vào plan hiện tại |

- Khi ghi đè hoặc tạo plan mới, **luôn lưu bản cũ** vào `.agents/state/archive/plan-YYYYMMDD-HHMM.md` trước, không xóa hẳn. Với plan chưa xong, ghi thêm dòng `Trạng thái: CANCELLED (bị thay thế)` ở bản lưu
- Hỏi ngắn gọn, nêu rõ plan cũ đang làm gì và đã xong bao nhiêu bước (ví dụ "Plan hiện tại: *Titanic ML*, IN_PROGRESS, xong 8/30 bước"), rồi chờ người dùng chọn
- Mỗi lúc chỉ có một plan đang hoạt động; không làm song song hai plan

### Vòng đời plan (trường `Trạng thái`)

`DRAFT` → `APPROVED` → `IN_PROGRESS` → `DONE` (hoặc `CANCELLED`)

### Khi thực thi

- Chỉ làm đúng các bước người dùng chỉ định ("làm bước C", "làm B2", "làm từ A đến C"). "Làm hết" nghĩa là làm tuần tự từ A đến cuối
- Sau mỗi bước hoàn thành:
  1. Đổi `- [ ]` thành `- [x]`
  2. Ghi một dòng vào **Nhật ký tiến độ** và cập nhật trường **Tiến độ** và **Cập nhật lần cuối** ở đầu file
  3. Chạy kiểm tra liên quan (`uv run ruff check .`, test liên quan nếu có)
  4. Báo cáo ngắn: đã làm gì, file nào thay đổi, kết quả chính. Sau đó dừng, chờ lệnh tiếp
- Nếu bước được yêu cầu phụ thuộc vào bước chưa xong, báo lại và hỏi, không tự làm bước thiếu
- Nếu phát sinh việc ngoài plan, ghi vào **Thay đổi so với plan** và xin duyệt trước khi làm
- Nếu gặp lỗi, ghi vào nhật ký, không tick checkbox, báo người dùng cách xử lý đề xuất
- Khi mọi bước xong và đạt **Tiêu chí hoàn thành**, đổi trạng thái thành `DONE`

### Gợi ý chia nhóm theo loại việc

| Loại việc | Khung nhóm gợi ý |
|---|---|
| Sửa lỗi | A. Tái hiện lỗi → B. Tìm nguyên nhân → C. Sửa → D. Kiểm thử/hồi quy |
| Thêm tính năng | A. Tìm hiểu & thiết kế → B. Cài đặt → C. Test → D. Tài liệu |
| Refactor | A. Đánh giá hiện trạng & test bảo vệ → B. Refactor từng phần → C. Kiểm tra không đổi hành vi |
| Viết tài liệu/báo cáo | A. Thu thập nội dung → B. Dàn ý → C. Viết → D. Rà soát |
| Phân tích/thí nghiệm dữ liệu | A. Chuẩn bị → B. Thực hiện → C. Đánh giá → D. Tổng kết |

Đây chỉ là gợi ý, chia nhóm theo thực tế công việc.