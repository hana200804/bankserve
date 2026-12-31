# BankServe: phục vụ và tối ưu model AI trên CPU

[![ci](https://github.com/hana200804/bankserve/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hana200804/bankserve/actions/workflows/ci.yml)

Hệ thống đọc câu hỏi tiếng Việt của khách hàng ngân hàng, nhận ra khách cần gì trong **77 loại yêu cầu**, rồi gợi ý tuyến hỗ trợ. Câu nào không chắc thì chuyển cho nhân viên.

Dự án trả lời một câu hỏi: **cấu hình nào giữ được chất lượng, chạy nhanh trên CPU và quay lui được khi bản mới bị lỗi?**

| Bản được chọn: mạng 96 neuron, INT8, ONNX Runtime | Kết quả |
|---|---|
| Chất lượng trên 2.378 câu test | Macro-F1 **0,8994**, bản đối chứng 0,8997 |
| Khi hệ thống đưa ra gợi ý (83,6% số câu) | Đúng **95,98%** |
| Độ trễ ở 50 yêu cầu/giây | p95 **6,2 ms**, mục tiêu 50 ms |
| Tốc độ với 32 yêu cầu đồng thời | **1.438 phản hồi/giây** |
| Kích thước gói model | **1,01 MB**, bản đối chứng 4,45 MB |
| Chạy liên tục 20 phút | **60.000/60.000** yêu cầu thành công |

> **Chưa dùng để trả lời khách tự động.** Trong 14 câu khó bắt buộc chuyển nhân viên, hệ thống chỉ chuyển đúng 8. Vì vậy bước kiểm tra phát hành báo `FAIL` và chỉ cho phép gợi ý để nhân viên xem lại.

## Kiến trúc

![Kiến trúc: huấn luyện, xuất ONNX, MLflow, phát hành, rồi phục vụ qua FastAPI bằng ONNX Runtime hoặc Triton](docs/images/architecture.png)

- **Tối ưu:** INT8, cắt tỉa, chưng cất từ XLM-R và TF-IDF viết lại bằng NumPy, nhanh hơn scikit-learn khoảng 12 lần. Mỗi cách đều có bản đối chứng.
- **Phục vụ:** FastAPI gọi ONNX Runtime trực tiếp, hoặc gọi Triton qua gRPC có ghép batch.
- **Phát hành:** kiểm SHA-256, chạy thử ở cổng riêng rồi mới đổi bản. Bản mới lỗi thì bản cũ vẫn chạy.
- **Theo dõi:** Prometheus và Grafana. Nội dung câu hỏi không được ghi vào log.

## Chạy thử

Cần [uv](https://docs.astral.sh/uv/), Python 3.12 và mạng để tải dữ liệu ở lần đầu. Không cần GPU hay Docker. Lệnh dành cho Windows PowerShell.

```powershell
$env:PYTHONUTF8 = "1"
uv sync --frozen
uv run --no-sync python -m bankserve demo --backend ort
```

Lệnh `demo` tự tải dữ liệu, huấn luyện, xuất ONNX và mở API. Lần đầu mất từ nửa phút tới hai phút, chưa tính thời gian cài thư viện. Các cảnh báo về `torchvision`, lượng tử hóa và `pip` là vô hại.

Khi xong, mở <http://127.0.0.1:8088/docs> để thử, hoặc gửi một câu hỏi:

```powershell
$body = [System.Text.Encoding]::UTF8.GetBytes('{"text":"Tôi muốn đặt lệnh nạp tự động mỗi khi số dư xuống dưới một trăm nghìn, chỉnh ở đâu?","top_k":3}')
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8088/v1/predict" -ContentType "application/json; charset=utf-8" -Body $body | ConvertTo-Json -Depth 4
```

API trả về ba nhãn gần nhất kèm điểm, phiên bản model và `route`. Giá trị `suggest` là gợi ý, `human_review` là chuyển nhân viên. Với câu trên, nhãn đầu là `automatic_top_up`, tuyến là `suggest`.

Dừng API và chạy kiểm thử:

```powershell
uv run --no-sync python -m bankserve stop
uv run --no-sync python -m ruff check .
uv run --no-sync python -m pytest -q
```

`demo` phục vụ bản đối chứng `ce` FP32 để chạy được nhanh trên máy mới. Cách phát hành bản được chọn nằm trong [kịch bản demo](docs/DEMO.md). Cách chạy bằng Docker, Triton và từng lệnh riêng nằm trong [hướng dẫn vận hành](docs/RUNNING.md).

## Kết quả đo

Đo qua HTTP trên laptop i5-11400H. Mỗi số là trung vị của ba lượt 60 giây, không có yêu cầu nào lỗi.

| Model | Cách phục vụ | Phản hồi/giây, 32 yêu cầu đồng thời | p95 ở mức đó | p95 ở 50 yêu cầu/giây | RAM | Gói model |
|---|---|---:|---:|---:|---:|---:|
| `ce`, 128 neuron | ORT, FP32 | 1.277 | 30,6 ms | 6,6 ms | 75 MB | 4,45 MB |
| `ce` | ORT, INT8 | 1.417 | 27,8 ms | 6,1 ms | 63 MB | 1,28 MB |
| `ce` | Triton, FP32, không ghép batch | 1.165 | 36,7 ms | 4,9 ms | 113 MB | 4,45 MB |
| `ce` | Triton, FP32, ghép batch | 1.266 | 33,7 ms | 6,9 ms | 113 MB | 4,45 MB |
| `small96`, 96 neuron | ORT, FP32 | 1.310 | 29,7 ms | 6,5 ms | 71 MB | 3,39 MB |
| **`small96`** | **ORT, INT8** | **1.438** | **27,5 ms** | **6,2 ms** | **63 MB** | **1,01 MB** |

![p95 theo số phản hồi mỗi giây của ce](docs/images/p95_ce.png)

Tập test chỉ được chấm một lần, sau khi đã khóa model và ngưỡng:

| Model | Macro-F1 | Accuracy | Top-3 | Tỷ lệ câu được gợi ý | Gợi ý đúng |
|---|---:|---:|---:|---:|---:|
| `LinearSVC` | 0,9012 | 0,9071 | 0,9647 | – | – |
| `ce` FP32 | 0,8997 | 0,9045 | 0,9786 | 83,3% | 1.908/1.981 = 96,31% |
| **`small96` INT8** | 0,8994 | 0,9054 | 0,9773 | 83,6% | 1.909/1.989 = 95,98% |

Báo cáo đầy đủ, gồm khoảng dao động, tải đột biến và cách đo, nằm trong [RESULTS.md](docs/RESULTS.md).

## Quyết định và bài học

- **Chọn `small96` INT8 vì gói nhỏ nhất mà chất lượng ngang bản đối chứng.** Tốc độ của nó và `ce` INT8 coi như bằng nhau, vì các khoảng đo chồng lên nhau.
- **Không chọn Triton.** Ghép batch chạy thật, trung bình 6,2 câu mỗi lần ở 32 yêu cầu đồng thời. Nhưng ở mức đó, với cùng model, Triton chỉ ngang ONNX Runtime và tốn thêm CPU, RAM. Ở tải thấp, Triton không ghép batch có p95 thấp hơn, 4,9 so với 6,6 ms.
- **Cắt tỉa và chưng cất không thắng ổn định.** Kết quả này vẫn được ghi lại trong báo cáo.
- **Model đơn giản không thua.** `LinearSVC` có macro-F1 trên tập test nhỉnh hơn cả hai mạng nơ-ron. Dự án dùng mạng nơ-ron để có điểm softmax cho việc chuyển nhân viên và để thử các cách tối ưu.

## Giới hạn

- Dữ liệu là bản dịch từ tiếng Anh, không đại diện cho khách hàng của ngân hàng nào.
- Hệ thống yếu với câu phủ định, câu có hai yêu cầu và tiếng Việt không dấu. Luật chuyển nhân viên chỉ bắt được một phần.
- Điểm trả về chưa được hiệu chỉnh, không phải xác suất đúng.
- API chỉ mở trên máy cục bộ, chưa có đăng nhập và HTTPS.
- Đo trên một laptop với ba mức tải, chưa tìm mức chịu tải tối đa.

## Tài liệu

| Muốn xem | Đọc |
|---|---|
| Toàn bộ số đo và kết quả âm | [RESULTS.md](docs/RESULTS.md) |
| Cách chạy từng bước, Docker, Triton, cấu trúc thư mục | [RUNNING.md](docs/RUNNING.md) |
| Demo trong ba phút | [DEMO.md](docs/DEMO.md) |
| Model dùng để làm gì, yếu ở đâu | [MODEL_CARD.md](docs/MODEL_CARD.md) |
| Nguồn dữ liệu, cách loại câu trùng, giấy phép | [DATA.md](docs/DATA.md) |
| Phát hành và quay lui | [ROLLBACK.md](docs/ROLLBACK.md) |
| Prometheus và Grafana | [MONITORING.md](docs/MONITORING.md) |
| Giao diện giữa các phần của mã | [CONTRACTS.md](docs/CONTRACTS.md) |
| Nhật ký triển khai và bằng chứng | [STATUS.md](docs/STATUS.md) |

## Dữ liệu và giấy phép

Dữ liệu là [GreenNode/banking77-vn](https://huggingface.co/datasets/GreenNode/banking77-vn), giấy phép [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), chỉ dùng cho mục đích phi thương mại. Repo không chứa dữ liệu, từ vựng hay trọng số model.
