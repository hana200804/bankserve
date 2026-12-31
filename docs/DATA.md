# Dữ liệu và giấy phép (`docs/DATA.md`)

## 1. Nguồn dữ liệu và giấy phép

- **Nguồn:** [GreenNode/banking77-vn](https://huggingface.co/datasets/GreenNode/banking77-vn) trên Hugging Face.
- **Revision cố định:** `42541b07c25a49604be129fba6d70b752be229c1`.
- **Giấy phép:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (Ghi công – Phi thương mại – Chia sẻ tương tự). Dự án chỉ dùng dữ liệu cho mục đích học tập và nghiên cứu phi thương mại.
- **Lưu ý đại diện:** đây là tập dữ liệu công khai được dịch sang tiếng Việt từ BANKING77, **không đại diện cho dữ liệu hay khách hàng của bất kỳ ngân hàng nào**.

## 2. Tệp gốc, mã băm SHA-256 và số lượng dòng

Hai tệp parquet gốc được tải từ nhánh `data/` tại đúng revision ở trên và kiểm SHA-256 trước khi sử dụng (`src/bankserve/contracts.py`, `src/bankserve/data/prepare.py`):

| Tập gốc | Đường dẫn tại máy | Số dòng gốc | Số nhãn | SHA-256 |
|---|---|---:|---:|---|
| `train` | `data/raw/train.parquet` | `10.003` | `77` (`0..76`) | `d2e520244a745bb2dd21602f6a708fe4548e2b6b7cd6abb335d9b18c9de8f71a` |
| `test` | `data/raw/test.parquet` | `2.378` | `77` (`0..76`) | `45cfec35a0e3566a33051cbebcb9182d309112d7027837f81b89feedcc08f50b` |

Mã chuẩn bị kiểm tra ánh xạ 1-1 giữa `label` (`0..76`) và `label_text`, đồng thời giữ nguyên chính tả `label_text` từ tập nguồn (gồm cả `Refund_not_showing_up` và `reverted_card_payment?`).

## 3. Các thay đổi đã thực hiện so với tập gốc

Theo yêu cầu ghi nhận thay đổi của giấy phép CC BY-NC-SA 4.0, quy trình `prepare` thực hiện các bước sau:

1. **Gán định danh ổn định (`sample_id`):** đặt theo dạng `<8 ký tự đầu revision>:<split>:<chỉ số dòng gốc>` (ví dụ `42541b07:train:0`) trước khi lọc, theo đúng thứ tự dòng của tệp parquet gốc.
2. **Chuẩn hóa văn bản (`nfc-lower-ws-v1`):** tạo trường `text` bằng `" ".join(unicodedata.normalize("NFC", s).lower().split())` để dùng cho TF-IDF và student MLP.
3. **Giữ bản chữ gốc cho teacher (`raw_text`):** chuẩn hóa Unicode NFC nhưng giữ nguyên chữ hoa/thường.
4. **Dùng cột `og_text` (tiếng Anh) chỉ để chống trùng lặp:** cột `og_text` được chuẩn hóa tương tự làm khóa kiểm trùng, **không ghi ra các tệp đã xử lý** và **tuyệt đối không đưa vào mô hình**.
5. **Giữ nguyên tập `test`:** không xóa hay sửa dòng nào trong `2.378` dòng `test` gốc; chỉ dùng khóa văn bản của `test` để loại rò rỉ khỏi `train`.

## 4. Quy tắc loại trùng (`374 / 29 / 407`)

Mục tiêu là tránh rò rỉ dữ liệu từ `test` sang `train`/`dev` và loại các dòng trùng lặp hoặc mâu thuẫn nhãn trong `train` gốc (`split_rows` trong `src/bankserve/data/prepare.py`):

1. Tạo tập khóa `test_vi` và `test_en` từ toàn bộ `2.378` dòng `test` gốc.
2. Gom tập nhãn theo từng khóa `vi` trên `train` gốc để xác định các khóa `vi` bị gán nhiều hơn 1 nhãn.
3. Sắp xếp `10.003` dòng `train` gốc theo bộ khóa `(vi, en, label)` tăng dần (sắp xếp ổn định theo thứ tự dòng gốc khi khóa bằng nhau).
4. Duyệt từng dòng theo thứ tự đã sắp và loại theo đúng 3 bước ưu tiên:

| Thứ tự | Lý do loại (khóa trong `manifest.json`) | Quy tắc | Số dòng bị loại |
|---:|---|---|---:|
| 1 | `test_overlap` | Khóa `vi` **hoặc** `en` xuất hiện trong `test` gốc | `374` |
| 2 | `label_conflict` | Khóa `vi` có từ 2 nhãn khác nhau trở lên trên `train` gốc | `29` |
| 3 | `duplicate` | Khóa `vi` **hoặc** `en` trùng với một dòng đã được giữ trước đó | `407` |
| – | **Tổng loại** | – | **`810`** |

Số dòng `train` còn lại sau lọc: `10.003 - 810 = 9.193` dòng.

## 5. Kết quả tách split (`7.814 / 1.379 / 2.378`)

`9.193` dòng giữ lại được tách thành `train` và `dev` bằng `train_test_split(test_size=0.15, stratify=y, random_state=42)`:

| Split | Tệp tại máy | Số dòng | Số lớp | Min–Max dòng/lớp | Ghi chú |
|---|---|---:|---:|---:|---|
| `train` | `data/processed/train.jsonl` | `7.814` | `77` | `29–153` | Fit TF-IDF và huấn luyện mô hình |
| `dev` | `data/processed/dev.jsonl` | `1.379` | `77` | `5–27` | Chọn checkpoint, chọn ngưỡng, so sánh biến thể |
| `test` | `data/processed/test.jsonl` | `2.378` | `77` | – | Chấm đúng một lần ngày 31/12/2026, xem [RESULTS.md](RESULTS.md) |

- **Giao nhau giữa các split:** `0` dòng trùng nhau theo cả khóa VI và khóa EN (`docs/STATUS.md`).
- **Mã băm split (`split_sha256` trong `data/processed/manifest.json`):** `8a5fdcc018e868276827710a5f7dea09d86457a140d57e610829a09f6934d296`.

## 6. Những gì KHÔNG nằm trong Git

Repo Git **không chứa** dữ liệu thật hay tệp phái sinh trực tiếp từ dữ liệu. Các mục sau bị loại trừ trong `.gitignore`:

- `/data/` và `*.parquet`: dữ liệu parquet gốc, các tệp `train/dev/test.jsonl` và `manifest.json`.
- `*.jsonl` (ngoại trừ `benchmarks/probe_vi.jsonl` gồm 40 câu và `benchmarks/hard_cases_vi.jsonl` gồm 60 câu, đều tự viết. Hai vế ngắn trong câu `TWO14` trùng với câu có trong tập test).
- `/artifacts/`, `vocab.json`, `*.npy`, `*.npz`, `*.pt`, `*.onnx`, `*.onnx.data`: từ vựng, trọng số IDF, checkpoint, trọng số ONNX, logits và báo cáo chạy cục bộ.
- `/releases/`, `mlruns/`, `*.db`, `*.db-*`: MLflow SQLite cục bộ và các bản phát hành đã materialize.
- `/private/`, `.env*`, `*.pem`, `*.key`: gói teacher bundle từ Colab và thông tin nhạy cảm nếu có.

## 7. Tái tạo dữ liệu tại máy

```powershell
$env:PYTHONUTF8 = "1"
uv run --no-sync python -m bankserve prepare
```

Lệnh tự tải hai tệp parquet nếu chưa có trong `data/raw/`, kiểm tra SHA-256, đọc bằng DuckDB (do PyArrow bị Smart App Control chặn DLL trên Windows), loại trùng, tách split và ghi `data/processed/manifest.json`.
