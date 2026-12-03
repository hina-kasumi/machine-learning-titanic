---
name: explain-code-docs
description: >-
  Viết tài liệu Markdown vào thư mục docs/ để giải thích ý tưởng, thuật toán và
  logic từng đoạn code của file, class, hàm hoặc đoạn mã từ khái quát đến chi tiết,
  kèm ví dụ Input/Output mẫu. Sử dụng skill này khi người dùng yêu cầu giải thích
  file, class, hàm hoặc đoạn code ra docs/ để đọc hiểu mã nguồn.
---

# Giải thích mã nguồn ra `docs/*.md`

Skill này hướng dẫn cách viết tài liệu đọc hiểu code vào thư mục `docs/` dưới dạng file Markdown, giúp người đọc nắm được từ bức tranh tổng quan (ý tưởng, vai trò, thuật toán) xuống tới logic chi tiết của từng đoạn code và thấy ngay ví dụ Input/Output mẫu.

## Nguyên tắc cốt lõi

1. **Từ khái quát đến chi tiết — ưu tiên rõ mục đích, rõ luồng, lý do đặt tại chỗ:**
   - **Mở đầu bằng mục đích & luồng tổng quan:**
     - Nêu rõ ngay từ đầu: file/class/hàm này **giải quyết bài toán gì**, nhận đầu vào nào, trả ra kết quả gì và đứng ở đâu trong toàn bộ hệ thống.
     - Vẽ **sơ đồ luồng xử lý tổng quát** (ASCII flow hoặc Mermaid `flowchart`) kèm mô tả ngắn từng chặng để người đọc thấy ngay hàm nào gọi hàm nào và dữ liệu biến đổi ra sao qua từng bước, trước khi đọc chi tiết từng dòng code.
   - **Từng hàm/phương thức cũng phải rõ luồng trước khi mổ xẻ chi tiết:**
     - Với hàm dài hoặc nhiều nhánh, tóm tắt ngắn **luồng chính** (ví dụ: *Kiểm tra đầu vào → Tính toán → Fallback → Trả kết quả*) rồi mới giải thích từng đoạn code theo đúng thứ tự thực thi.
     - Chia hàm thành các khối logic rõ ràng để giải thích *đoạn này đang làm gì, biến đổi dữ liệu ra sao*.
   - **Giải thích lý do thiết kế ngay tại đoạn code/hàm liên quan** (ví dụ đặt ngay câu *"Tại sao dùng `-inf` và `+inf` ở hai đầu?"* trong hàm chia bin, hay *"Lý do: giá vé hạng 1, 2, 3 chênh lệch rất lớn"* ngay tại bước tính `fare_medians_`), **không dồn toàn bộ phần "tại sao" vào một mục riêng tách rời**.
   - **Tránh lan man vào cú pháp cơ bản:** Không giải thích các chi tiết hiển nhiên như khai báo kiểu (`x: int`, `-> pd.DataFrame`), câu lệnh `import` thông thường, hay khởi tạo biến đơn giản, trừ khi nó quyết định hành vi quan trọng (ví dụ: kế thừa `BaseEstimator` để dùng trong `Pipeline`).

2. **Quy tắc mở rộng theo phạm vi (Scope Cascading):**
   - **Giải thích đoạn code:** Giải thích ngữ cảnh, mục đích, từng bước/dòng xử lý trong đoạn đó + Input/Output mẫu đặt ngay tại đó.
   - **Giải thích hàm / phương thức:** Giải thích mục đích, tham số chính, từng đoạn code bên trong hàm + ví dụ Input/Output mẫu đặt ngay tại phần giải thích hàm/đoạn đó.
   - **Giải thích class:** Giải thích ý tưởng, vai trò, luồng phối hợp giữa các phương thức, thuộc tính trạng thái của class **VÀ bắt buộc giải thích đầy đủ toàn bộ các phương thức (`__init__`, public, private/helper) cùng các đoạn code bên trong từng phương thức**, kèm ví dụ đặt ngay tại từng phương thức/đoạn code tương ứng.
   - **Giải thích file / module:** Giải thích tổng quan file, hằng số/biến cấp module, sơ đồ luồng dữ liệu **VÀ bắt buộc giải thích đầy đủ mọi class, mọi hàm (kể cả helper) cùng các đoạn code bên trong chúng**.

3. **Ví dụ Input & Output mẫu đặt ngay tại chỗ, khớp code hiện tại và trình bày dễ nhìn:**
   - **Giải thích cái nào thì viết luôn ví dụ ngay ở đoạn giải thích đó** (đặt ngay sau giải thích của đoạn code, hàm hoặc phương thức tương ứng; không dồn hết xuống cuối file).
   - **Trình bày thoáng, dễ quét mắt (bảng & xuống dòng hợp lý):**
     - **Ưu tiên dùng bảng Markdown** khi ví dụ có nhiều trường hợp (nhiều case bình thường/biên/lỗi), nhiều bước biến đổi trung gian (`Input` | `Bước trung gian` | `Output`), hoặc dữ liệu dạng nhiều cột/nhiều dòng (DataFrame).
     - **Khi ví dụ là snippet/dict/object phức tạp:** tách rõ các phần bằng **xuống dòng và dòng trống** (`Input:`, `Trung gian (nếu cần):`, `Output:`), thụt lề và ngắt dòng các key/giá trị dài thay vì dồn nhiều thông tin lên một dòng.
     - **Giữ bố cục tài liệu thoáng mắt:** luôn có dòng trống trước/sau bảng, danh sách, khối code; dùng dấu `---` ngăn cách giữa các hàm/mục lớn; mỗi bullet chỉ diễn đạt 1 ý ngắn gọn, tránh viết thành đoạn văn dài đặc chữ.
   - Mọi hàm, phương thức hoặc đoạn xử lý quan trọng đều phải có ví dụ chỉ rõ **Input mẫu** → **trung gian (nếu cần)** → **Output mẫu** (bao gồm cả trường hợp biên/lỗi nếu code có xử lý).
   - Ví dụ phải **khớp 100% với code hiện tại** (đúng tên hàm, chữ ký tham số, kiểu dữ liệu, giá trị trả về). Khi chạy code thật của dự án để lấy ví dụ, dùng `uv run python ...` và chỉ ghi đúng kết quả quan sát được; nếu là ví dụ giả lập minh họa, ghi rõ là ví dụ minh họa.

4. **Không bịa — Trung thực tuyệt đối với bằng chứng trong code/test:**
   - **Chỉ mô tả hành vi thực sự thấy được** trong mã nguồn, unit test liên quan, hoặc kết quả khi chạy thử trực tiếp. Không tự điền thêm chi tiết từ suy đoán hay trí nhớ.
   - **Mọi phần suy đoán (ví dụ suy luận ý đồ thiết kế không được ghi rõ trong comment/docstring/test) phải đánh dấu rõ là suy đoán** (ví dụ: `*(Suy đoán: ...)*`).
   - **Nếu có chỗ không suy ra được ý đồ** (ví dụ một ngưỡng cố định, một nhánh xử lý lạ hoặc thứ tự ưu tiên chưa rõ nguyên nhân), **thêm mục `## Điểm chưa rõ` ở cuối tài liệu** liệt kê các điểm đó để người viết code xác nhận.
   - Viết bằng tiếng Việt dễ hiểu, giữ nguyên tên file, class, hàm, hằng số, tham số đúng chính xác như trong mã nguồn.

---

## Quy trình thực hiện

### Bước 1: Đọc mã nguồn, test và lập danh sách đầy đủ thành phần
1. Đọc toàn bộ file/class/hàm mục tiêu, unit test tương ứng (nếu có trong `tests/`) và các file liên quan trực tiếp để nắm bằng chứng thực tế về hành vi, edge cases và ý đồ thiết kế.
2. Liệt kê tất cả thành phần thuộc phạm vi yêu cầu để đảm bảo không bỏ sót:
   - Hằng số, kiểu dữ liệu / cấu trúc phụ trợ.
   - Các hàm helper và hàm public.
   - Các class, thuộc tính của class và toàn bộ phương thức bên trong.
   - Các khối logic chính (nhánh `if/else`, vòng lặp, regex, biến đổi dữ liệu, xử lý ngoại lệ) trong từng hàm.
3. Ghi chú riêng những chỗ chưa rõ ý đồ (nếu có) để đưa vào mục `## Điểm chưa rõ` ở cuối tài liệu thay vì tự bịa lý do.

### Bước 2: Xác định đường dẫn file đầu ra trong `docs/`
- Quy ước mặc định:
  - Giải thích file `src/<pkg>/<ten>.py` → ghi ra `docs/<ten>.md` (hoặc `docs/<ten>_<class>.md` nếu người dùng chỉ hỏi riêng một class/hàm và muốn tách riêng).
  - Nếu người dùng chỉ định tên file cụ thể trong `docs/`, dùng đúng tên đó.
  - Đọc kiểm tra nếu file đích trong `docs/` đã tồn tại để quyết định cập nhật hay viết mới cho nhất quán.

### Bước 3: Soạn thảo tài liệu theo cấu trúc chuẩn

Tùy phạm vi (file, class, hàm hay đoạn code) mà giữ hoặc rút gọn các mục tương ứng. Luôn chừa **dòng trống** giữa các khối (tiêu đề, đoạn mô tả, sơ đồ, bảng, khối code), dùng `---` tách giữa các hàm/mục lớn, và đặt **lý do thiết kế** cùng **ví dụ Input/Output** ngay tại đoạn giải thích liên quan:

````markdown
# Tài liệu giải thích `<đường dẫn hoặc tên đối tượng>`

Mô tả ngắn gọn (1–2 câu) đối tượng này giải quyết việc gì, kèm link tương đối tới file nguồn (ví dụ: [`src/...`](../src/...)).

---

## 1. Mục đích tổng quan & Luồng xử lý

- **Bài toán & mục đích:** Đầu vào là gì → xử lý gì → trả ra kết quả gì, dùng ở bước nào trong dự án.
- **Luồng xử lý tổng quát:** Vẽ sơ đồ ASCII hoặc Mermaid để người đọc nhìn thấy ngay thứ tự gọi hàm và biến đổi dữ liệu:

```text
Đầu vào thô ──▶ hàm_A() ──▶ hàm_B() ──▶ Đầu ra cuối
                   │
                   └──▶ helper_C() (xử lý phụ / fallback)
```

- **Tóm tắt từng chặng:**
  1. **Chặng 1:** ...
  2. **Chặng 2:** ...

*(Các lý do thiết kế chi tiết cho từng quyết định cài đặt đặt ngay tại mục 3 ở chỗ liên quan, không dồn hết vào đây.)*

---

## 2. Hằng số / Cấu trúc dữ liệu chính (nếu có)

| Tên | Giá trị | Ý nghĩa |
|---|---|---|
| `...` | `...` | ... |

---

## 3. Chi tiết từng thành phần (Class / Hàm / Đoạn code)

### 3.1. `<tên hàm hoặc class>`

- **Mục đích:** Nhận gì → làm gì → trả ra gì.
- **Luồng đi trong hàm:** `Bước 1 (...) → Bước 2 (...) → Bước 3 (...)`.
- **Tham số / Thuộc tính chính:**
  - `param_1`: ...
  - `param_2`: ...

**Giải thích từng đoạn code & lý do thiết kế tại chỗ:**

1. **Đoạn 1 — `<tên công việc của đoạn>`:**
   - Giải thích đoạn này đang làm gì và biến đổi dữ liệu ra sao.
   - *Lý do thiết kế (nếu có):* Giải thích ngay tại đây (ví dụ: *"Tại sao dùng `-inf`/`+inf` ở hai đầu?"*). Nếu là suy luận từ code chứ không thấy ghi rõ trong comment/test, ghi rõ `*(Suy đoán: ...)*`.

2. **Đoạn 2 — `<tên công việc của đoạn>`:**
   - ...

**Lưu ý / Trường hợp biên (quan sát từ code/test):**
- Ngoại lệ, fallback, giá trị thiếu...

**Ví dụ Input → Output mẫu (ngay tại hàm/đoạn này):**

- *Cách 1 — Dùng bảng (ưu tiên khi có nhiều trường hợp, nhiều bước biến đổi hoặc dữ liệu nhiều cột):*

| Trường hợp | Input mẫu | Trung gian (nếu cần) | Output mẫu |
|---|---|---|---|
| Chuẩn | `...` | `...` | `...` |
| Biên / thiếu giá trị | `...` | `...` | `...` |

- *Cách 2 — Dùng khối code tách dòng (khi dữ liệu là dict/object/chuỗi dài hoặc cần xem cấu trúc rõ ràng):*

```python
# Input
x = ...

# Kết quả gọi hàm -> Output
y = ten_ham(x)
# Output:
# {
#     "key_1": ...,
#     "key_2": ...,
# }
```

*(Nếu là class, có mục con riêng cho từng phương thức `__init__`, `fit`, `transform`, helper...; ngăn cách bằng `---`, mỗi phương thức có đầy đủ **Mục đích**, **Luồng đi**, giải thích từng đoạn code, lý do tại chỗ và ví dụ Input/Output đặt ngay trong mục con đó.)*

---

## 4. Ví dụ tổng hợp đầu vào → đầu ra (End-to-End, nếu cần cho file/class)

Minh họa luồng phối hợp giữa các hàm/phương thức từ đầu vào gốc đến đầu ra cuối bằng **bảng dữ liệu Đầu vào → Đầu ra** hoặc từng bước tách dòng rõ ràng (dùng kết quả chạy thật hoặc ghi rõ ví dụ minh họa, khớp code hiện tại).

## Điểm chưa rõ *(chỉ thêm mục này khi có chỗ chưa suy ra được ý đồ từ code/test)*

- Liệt kê cụ thể từng điểm (tên hàm/dòng/hằng số) chưa rõ mục đích hoặc lý do lựa chọn để người viết code xác nhận.
````

### Bước 4: Tự kiểm tra trước khi hoàn tất
Đối chiếu lại file vừa tạo trong `docs/` theo checklist:
- [ ] Người đọc mới nhìn vào có nắm ngay **mục đích** và **luồng xử lý** (qua sơ đồ + tóm tắt luồng ở tổng quan và ở từng hàm) không?
- [ ] Các ví dụ đã **dễ nhìn** (dùng bảng cho nhiều case/nhiều cột, xuống dòng & cách dòng thoáng cho Input/Trung gian/Output) chưa?
- [ ] Bố cục Markdown có thoáng mắt (có dòng trống trước/sau bảng, list, code block; tách mục bằng `---`; không viết đoạn văn dài đặc chữ)?
- [ ] Mọi hành vi, nhánh xử lý, ví dụ có **100% bằng chứng từ code/test hoặc lần chạy thử** (không bịa)?
- [ ] Mọi phần suy đoán đã được **ghi rõ là suy đoán** chưa? Những chỗ không suy ra được ý đồ đã đưa vào mục `## Điểm chưa rõ` ở cuối chưa?
- [ ] Lý do thiết kế đã được đặt **ngay tại đoạn/hàm liên quan** thay vì dồn hết vào một mục riêng chưa?
- [ ] Ví dụ Input/Output đã được đặt **ngay ở đoạn giải thích tương ứng** và **khớp với code hiện tại** chưa?
- [ ] Nếu phạm vi là **file** hoặc **class**, đã giải thích **đầy đủ tất cả hàm/phương thức và các đoạn code bên trong** chưa?
- [ ] Đã tránh lan man vào giải thích khai báo kiểu/cú pháp thừa chưa?
- [ ] Không sửa nhầm mã nguồn, `data/`, hay tạo file ngoài `docs/` (trừ khi người dùng yêu cầu khác)?
