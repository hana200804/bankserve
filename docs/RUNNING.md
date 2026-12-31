# Vận hành và chạy từng bước

Phần này dành cho người muốn chạy riêng từng bước, chạy bằng Docker hoặc sửa mã. Muốn chạy thử nhanh thì xem [README](../README.md). Mọi lệnh chạy trong PowerShell tại thư mục gốc của repo, sau khi đã đặt `$env:PYTHONUTF8 = "1"` và chạy `uv sync --frozen`.

## Các lệnh riêng lẻ

```powershell
uv run --no-sync python -m bankserve prepare
uv run --no-sync python -m bankserve baseline
uv run --no-sync python -m bankserve train --variant ce --seed 42
uv run --no-sync python -m bankserve export --variant ce --seed 42 --format fp32
uv run --no-sync python -m bankserve export --variant ce --seed 42 --format int8
uv run --no-sync python -m bankserve promote --alias candidate
uv run --no-sync python -m bankserve rollback

# Đo hiệu năng trên Docker: dựng ảnh trước, dừng mọi stack bankserve khác
docker compose --profile ort build
uv run --no-sync python -m bankserve bench --suite explore
```

## Cách dừng service

- **Dừng API cục bộ (khởi động bằng `demo` hoặc `promote`):**

```powershell
uv run --no-sync python -m bankserve stop
```

- **Dừng các container chạy bằng Docker Compose:**

```powershell
docker compose --profile ort down
docker compose --profile triton down
```

## Chạy bằng Docker (`compose.yaml`)

`compose.yaml` có ba profile: `ort`, `triton` để phục vụ và `monitoring` để xem biểu đồ. Docker cần được cấp ít nhất 3 CPU. Chỉ chạy **một trong hai profile phục vụ** mỗi lần vì cả hai đều gắn vào `127.0.0.1:8088`. Dừng API cục bộ bằng `bankserve stop` trước. Cần chạy `bankserve demo` (hoặc `promote`) trước để thư mục `releases/` có `current.json` và `<version>/bundle/`.

### Profile `ort` (API + ONNX Runtime CPU trong container)

```powershell
uv run --no-sync python -m bankserve stop
docker compose --profile ort build
docker compose --profile ort up -d --wait
uv run --no-sync python -m bankserve smoke --backend ort
docker compose --profile ort down
```

### Profile `triton` (API + Triton Inference Server CPU cục bộ)

Ảnh Triton (`bankserve-triton:26.12-cpu`, 335 MB) được dựng cục bộ từ `infra/triton/Dockerfile` và **không được đẩy lên registry công khai** do điều khoản NVIDIA Deep Learning Container License.

```powershell
# 1. Tạo model repository cho đúng version trong releases/current.json (ví dụ version 1, tắt batching)
uv run --no-sync python infra/triton/model_repository.py --bundle releases/1/bundle --version 1 --batching off --out artifacts/triton/off

# 2. Dựng ảnh Triton cục bộ (chỉ cần lần đầu) rồi khởi động stack
docker compose --profile triton build triton
$env:BANKSERVE_TRITON_MODELS = "./artifacts/triton/off"
docker compose --profile triton up -d --wait

# 3. Kiểm tra end-to-end rồi dừng
uv run --no-sync python -m bankserve smoke --backend triton
docker compose --profile triton down
```

Các cổng Docker đều chỉ bind trên `127.0.0.1`: API `8088`, Triton HTTP `8001`, gRPC `8002`, Prometheus metrics `8003`.

## Cấu trúc thư mục

```text
.
├── compose.yaml                # Chạy Docker với profile ort, triton và monitoring
├── pyproject.toml              # Khai báo phụ thuộc tách nhóm serve / train / dev
├── src/bankserve/
│   ├── cli.py                  # Entry point `python -m bankserve`
│   ├── contracts.py            # Schema, chuẩn hóa, quyết định tuyến, kiểm bundle
│   ├── data/                   # Tải, kiểm SHA-256, chống trùng, split, TF-IDF, LinearSVC
│   ├── train/                  # Student MLP, metrics, chọn ngưỡng, teacher/KD/pruning
│   ├── runtime/                # Export ONNX FP32/INT8, parity, OrtBackend, TritonBackend
│   ├── api/                    # FastAPI (/v1/predict, /health/*, /metrics)
│   └── release/                # Đóng gói bundle, MLflow registry, cổng phát hành, promote/rollback cục bộ
├── infra/
│   ├── images/api.Dockerfile   # Ảnh API chỉ cài phụ thuộc serving
│   ├── monitoring/             # Cấu hình Prometheus và dashboard Grafana
│   └── triton/                 # Dockerfile Triton CPU cục bộ và tạo model repository
├── benchmarks/
│   ├── bench.py                # Đo từng stack Compose, gọi qua `bankserve bench`
│   ├── load.py                 # Bộ tạo tải HTTP và gRPC, chạy trong container riêng
│   ├── micro.py                # Đo riêng model và tiền xử lý, không qua mạng
│   ├── stress.py               # Phân tích tải đột biến và chạy dài
│   ├── environment.py          # Ghi phần cứng, phiên bản và độ bận của máy
│   ├── final_test.py           # Chấm split test đúng một lần
│   ├── probe.py                # Chấm hai bộ câu tự viết
│   ├── probe_vi.jsonl          # 40 câu tự viết (không chứa dữ liệu từ dataset)
│   └── hard_cases_vi.jsonl     # 60 câu khó tự viết, khóa trước khi viết luật
├── notebooks/
│   └── 01_teacher_colab.ipynb  # Huấn luyện teacher XLM-R trên GPU Colab
├── tests/                      # Kiểm thử offline và integration
└── docs/                       # Tài liệu kỹ thuật và vận hành
```

Các thư mục sinh ra tại máy và **nằm ngoài Git** (`.gitignore`): `data/`, `artifacts/`, `releases/`, `private/`.

## Sơ đồ chi tiết

### Luồng xử lý yêu cầu suy luận

```mermaid
flowchart LR
    C["Client"] -->|"POST /v1/predict"| API["FastAPI (127.0.0.1:8088)"]
    API --> N["Normalize (nfc-lower-ws-v1)"]
    N --> G{"Câu phủ định hoặc hai yêu cầu?"}
    G -.->|"Có: vẫn tính điểm"| HR2
    N --> TF["TF-IDF NumPy (8192 chiều)"]
    TF --> Z{"Vector toàn 0?"}
    Z -->|"Có"| HR["route = human_review, predictions = []"]
    Z -->|"Không"| B{"Backend"}
    B -->|"ort"| ORT["ONNX Runtime CPU"]
    B -->|"triton"| TR["gRPC -> Triton ORT CPU (127.0.0.1:8002)"]
    ORT --> SM["Softmax (chưa hiệu chỉnh)"]
    TR --> SM
    SM --> R{"top_score >= threshold?"}
    R -->|"Có"| SG["route = suggest"]
    R -->|"Không"| HR2["route = human_review"]
```

### Luồng phát hành và quay lui cục bộ (ORT)

```mermaid
flowchart LR
    ML["MLflow SQLite (bank-intent)"] -->|"materialize(version)"| V["Kiểm SHA-256 manifest & tệp"]
    V --> ST["Instance tạm (:8089) + Warm-up & Smoke"]
    ST -->|"Lỗi"| KEEP["Giữ nguyên bản cũ (:8088)"]
    ST -->|"Đạt"| SW["Cập nhật releases/current.json & khởi động lại (:8088)"]
    SW -->|"Lỗi"| RB["Tự khôi phục current.json, server cũ & alias"]
    SW -->|"Đạt"| AL["Cập nhật alias champion / previous"]
```

