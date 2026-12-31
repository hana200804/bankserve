# Giám sát cục bộ với Prometheus và Grafana (`docs/MONITORING.md`)

Tài liệu này hướng dẫn bật, kiểm tra và tắt lớp giám sát cục bộ (profile `monitoring` trong `compose.yaml`). Lớp này chỉ dùng để quan sát khi phát triển hoặc demo, **không bắt buộc để phục vụ request** và không làm thay đổi giới hạn CPU/RAM của `api-ort`, `api-triton` hay `triton`.

## 1. Thành phần và cấu hình mặc định

| Dịch vụ | Image (ghim theo digest trong `compose.yaml`) | Cổng cục bộ | Giới hạn tài nguyên | Ghi chú |
|---|---|---|---|---|
| `prometheus` | `prom/prometheus:v3.2.1@sha256:6927e091...` | `127.0.0.1:9090` | `0.5` CPU, `256m` RAM | TSDB lưu trong `tmpfs` (`/tmp/prometheus`), giữ dữ liệu ngắn hạn (`2h`, tối đa `48MB`) |
| `grafana` | `grafana/grafana:11.6.0@sha256:62d2b9d2...` | `127.0.0.1:3000` | `0.5` CPU, `256m` RAM | Dữ liệu tạm trong `tmpfs` (`/tmp`), nạp sẵn datasource và dashboard chỉ đọc |

Cả hai container đều áp dụng cứng `read_only: true`, `cap_drop: [ALL]`, `security_opt: ["no-new-privileges:true"]` và chỉ gắn cổng lên `127.0.0.1`.

### Không lưu thông tin đăng nhập trong Git

Grafana chạy ở chế độ **xem ẩn danh trên localhost** (`GF_AUTH_ANONYMOUS_ENABLED=true`, quyền `Viewer`), không có mật khẩu hay secret nào trong kho mã:
- Tắt form đăng nhập, tắt Basic Auth và tắt khởi tạo tài khoản admin mặc định (`GF_AUTH_DISABLE_LOGIN_FORM=true`, `GF_AUTH_BASIC_ENABLED=false`, `GF_SECURITY_DISABLE_INITIAL_ADMIN_CREATION=true`).
- Tắt gửi dữ liệu phân tích và kiểm tra bản cập nhật (`GF_ANALYTICS_REPORTING_ENABLED=false`, `GF_ANALYTICS_CHECK_FOR_UPDATES=false`, `GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES=false`, `GF_NEWS_NEWS_FEED_ENABLED=false`).

## 2. Khởi chạy và dừng

Luôn chạy tối đa **một** stack Compose mỗi lần (đảm bảo `docker ps` không còn container `bankserve-*` nào khác trước khi bật).

### Chạy kèm backend ORT

```powershell
docker compose --profile ort --profile monitoring up -d --wait
```

### Chạy kèm backend Triton

```powershell
docker compose --profile triton --profile monitoring up -d --wait
```

Truy cập trên máy cục bộ:
- Grafana (tự mở dashboard chính): `http://127.0.0.1:3000/`
- Prometheus UI / API: `http://127.0.0.1:9090/`

### Dừng sạch toàn bộ stack

```powershell
docker compose --profile ort --profile triton --profile monitoring down
```

## 3. Thu thập metric (`infra/monitoring/prometheus/prometheus.yml`)

Prometheus quét mỗi `5s` theo hai job dùng Docker DNS service discovery (`dns_sd_configs`):
- `bankserve-api`: phân giải `api-ort` và `api-triton` trên cổng `8088`, đường dẫn `/metrics`. Profile nào đang bật thì đúng container đó xuất hiện làm target.
- `triton`: phân giải `triton` trên cổng `8003`, đường dẫn `/metrics`.

Khi chạy profile `ort`, container `triton` không tồn tại. Do dùng DNS service discovery (và không cấu hình rule cảnh báo cho target thiếu), Prometheus xem kết quả NXDOMAIN là `0` target thay vì tạo lỗi quét liên tục hay bão cảnh báo.

## 4. Dashboard được cấp phát sẵn (`BankServe Serving Overview`)

Nguồn: `infra/monitoring/grafana/dashboards/bankserve.json` (tự động nạp qua `infra/monitoring/grafana/provisioning/`).

![Dashboard khi chạy Triton với tải nhẹ](images/dashboard.png)

Ảnh chụp với tải nhẹ khoảng 200 req/s từ 8 luồng gửi, chỉ để minh họa giao diện, không phải số đo hiệu năng.

| Panel | Metric sử dụng | Ý nghĩa |
|---|---|---|
| Active Model (Version & Bundle Hash) | `bankserve_model_info` | Phiên bản model, backend (`ort`/`triton`) và `bundle_sha256` đang phục vụ |
| In-Flight Requests | `bankserve_inflight` | Số request đang được API xử lý đồng thời |
| Request Rate by Status | `bankserve_requests_total` | Lưu lượng request/giây theo mã HTTP (`200`, `422`, `429`, `503`, `504`, ...) |
| Errors by Code | `bankserve_errors_total` | Tốc độ lỗi/giây theo mã lỗi trong hợp đồng (`invalid_request`, `overloaded`, `timeout`, ...) |
| Total Request Latency (`50 ms` target) | `bankserve_step_seconds_bucket{step="total"}` | Độ trễ đầu-cuối p50 / p95 / p99 tính bằng ms, có **đường mốc đỏ tại `50 ms`** |
| Step Latency: Preprocess & Inference | `bankserve_step_seconds_bucket{step=~"preprocess|inference"}` | Độ trễ từng bước tiền xử lý và suy luận (p50 / p95 / p99), kèm đường mốc `50 ms` |
| Route Share | `bankserve_routes_total` | Tỷ lệ phân tuyến giữa `suggest` và `human_review` |
| Triton Batch Size | `nv_inference_count`, `nv_inference_exec_count` | Kích thước batch trung bình trên Triton (trống khi chạy profile `ort`). Bỏ qua một phút đầu sau khi Triton khởi động lại, vì hai bộ đếm có thể bị tính lệch |
| Triton Queue Time | `nv_inference_queue_duration_us`, `nv_inference_count` | Thời gian chờ trung bình cho mỗi câu ở hàng đợi dynamic batching (trống khi chạy `ort`). Client gRPC gửi nhiều câu một lần thì số này thấp hơn thời gian chờ của cả yêu cầu |
| Top Score and Review Rules | `bankserve_top_score_bucket`, `bankserve_guard_hits_total` | Điểm cao nhất (trung vị và nhóm 10% thấp nhất), tỷ lệ câu bị luật chuyển cho nhân viên |
| API CPU, API Memory | `process_cpu_seconds_total`, `process_resident_memory_bytes` | Số nhân CPU và RAM tiến trình API đang dùng, chỉ có khi chạy trên Linux |

## 5. Kiểm thử

### Kiểm thử ngoại tuyến (không cần Docker)

Kiểm tra cú pháp YAML/JSON, ghim digest, cổng localhost, cấu hình hardening, giới hạn RAM, không chứa secret, và xác minh mọi metric trong dashboard đều khớp với `/metrics` thật của API hoặc danh sách metric Triton:

```powershell
$env:PYTHONUTF8 = "1"
uv run --no-sync python -m pytest tests/e2e/test_monitoring.py -v -p no:cacheprovider
```

### Kiểm thử tích hợp thực tế (bằng chứng JSON từ Prometheus API)

Yêu cầu Docker đang chạy, đã có sẵn hai image cục bộ `bankserve-api:dev` và `bankserve-triton:26.12-cpu`, và không có container `bankserve-*` nào khác đang chạy:

```powershell
$env:PYTHONUTF8 = "1"
$env:BANKSERVE_MONITORING_LIVE = "1"
$env:BANKSERVE_MONITORING_EVIDENCE = "artifacts/monitoring-evidence.json"
uv run --no-sync python -m pytest tests/e2e/test_monitoring.py -v -s -p no:cacheprovider -o faulthandler_timeout=300
```

Bài kiểm thử dựng một release tổng hợp trong thư mục tạm, chạy đủ cả `triton + monitoring` (xác nhận 2 target đều `up`, mọi truy vấn dashboard trả về dữ liệu thật, Grafana xem ẩn danh hoạt động và chặn đăng nhập admin) rồi chạy `ort + monitoring` (xác nhận chỉ có `api-ort` ở trạng thái `up`, không sinh target lỗi khi thiếu Triton) và thu dọn container sau khi xong.
