# Hợp đồng giao diện

Nguồn chuẩn là `src/bankserve/contracts.py`. Chỉ Lead sửa file đó, `pyproject.toml`, `uv.lock`, `cli.py`, `tests/conftest.py`.
Mọi hằng số và các hàm `normalize`, `softmax`, `decide`, `needs_person`, `load_bundle`, `write_manifest` lấy từ đó.

## Quy ước chung

- Chạy lệnh bằng dạng module: `uv run python -m pytest`, `uv run python -m bankserve`. Smart App Control trên máy này chặn các `.exe` không chữ ký do uv sinh ra. Không tắt hay tìm cách vượt qua chính sách đó.
- Mã trong `api/`, `runtime/ort_backend.py`, `runtime/triton_backend.py`, `data/tfidf.py` phải chạy được khi chỉ cài `[project.dependencies]`. Import `torch`, `onnx`, `sklearn`, `duckdb`, `mlflow`, `pandas` bên trong hàm hoặc ở module chỉ dùng lúc train.
- Test chạy offline với fixture giả trong `tests/conftest.py` (`make_bundle`, `bundle`, `synthetic_rows`). Test cần dữ liệu thật gắn marker `real_data` và tự skip khi thiếu file. PyArrow không dùng được trên máy này.
- Đường dẫn là `pathlib.Path`, chịu được khoảng trắng, `&`, Unicode. Subprocess nhận list đối số, không `shell=True`.
- Không ghi text người dùng, dữ liệu thật hoặc secret ra log, lỗi, metric, Git.

## Thư mục sinh ra, đều nằm ngoài Git

```text
data/raw/{train,test}.parquet
data/processed/manifest.json            không chứa text
data/processed/{train,dev,test}.jsonl   {"sample_id","text","label"}, text đã normalize; thêm "raw_text" (NFC, giữ hoa thường) cho teacher
artifacts/runs/<variant>-s<seed>/       checkpoint.pt, vocab.json, idf.npy, labels.json, metrics.json, config.json, dev_logits.npy
artifacts/bundles/<variant>-s<seed>-<fp32|int8>/   bundle theo BUNDLE_FILES + manifest.json
artifacts/mlflow/{mlflow.db,artifacts/}
releases/<version>/bundle/              bản đã materialize, bất biến
releases/current.json                   {"version": "3", "bundle_sha256": "...", "previous": "2" | null}
```

## Hàm công khai giữa các gói

| Gói | Chữ ký |
|---|---|
| data | `prepare.prepare(raw_dir, out_dir) -> dict` tải nếu thiếu, kiểm SHA-256, tách, ghi manifest, trả báo cáo số lượng |
| data | `prepare.split_rows(train_rows, test_rows) -> SplitResult` hàm thuần, để test bằng dữ liệu giả |
| data | `prepare.load_split(processed_dir, name) -> Split(sample_ids: list[str], texts: list[str], raw_texts: list[str], labels: int64[N])`, kiểm hash theo manifest |
| data | `tfidf.fit_tfidf(texts) -> (vocab: dict[str,int], idf: float32[8192])` sklearn, fit trên train, đệm cột khi từ vựng nhỏ |
| data | `tfidf.Tfidf(vocab, idf).transform_one(normalized) -> float32[1,F]`, `.transform(list) -> float32[B,F]`, với `F = len(idf)`, chỉ dùng numpy |
| data | `baseline.train_linear_svc(processed_dir) -> dict` metrics dev |
| train | `mlp.train(variant, seed, processed_dir, runs_dir, ...) -> Path` thư mục run; variant `ce`, `kd`, `pruned`, `ce-continued`, `small96` |
| train | `metrics.evaluate(logits, labels) -> dict`, `metrics.select_threshold(logits, labels, min_accuracy=0.95) -> dict` |
| runtime | `export.export_fp32(run_dir, out_path) -> dict`, `export.quantize_int8(fp32_path, out_path) -> dict`, `export.check_parity(...) -> dict` |
| runtime | `ort_backend.OrtBackend(model_path, model_version, threads=1, workers=1)`, `triton_backend.TritonBackend(address, model_version, bundle_sha256)`, đều theo `contracts.Backend`. Khi phục vụ, API truyền `n_features` và `n_labels` lấy từ bundle vào backend. Triton chỉ nhận B ≤ `max_batch_size` của cấu hình (1 khi tắt batching, 8 khi bật), lớn hơn là `BackendError`. REST luôn gửi B=1 |
| api | `app.create_app(bundle, backend, settings) -> FastAPI`, `settings.Settings.from_env()`, `server.py` dựng app từ `releases/current.json` |
| release | `bundle.build_bundle(run_dir, model_format, out_dir) -> Bundle` |
| release | `registry.register(bundle, run_dir) -> str` version, `registry.materialize(version, releases_dir) -> Path`, `registry.set_alias/get_alias` |
| release | `deploy.promote(alias, ...)`, `deploy.rollback(...)` |

## Kích thước mô hình

`load_bundle` lấy số đặc trưng `F` từ độ dài của `idf.npy` và số nhãn `L` từ số phần tử trong `labels.json`.
Bundle phải có ít nhất một đặc trưng và một nhãn. IDF là véc-tơ `float32` hữu hạn, chỉ số từ vựng nằm trong `0..F-1`, và tên nhãn không trùng nhau.
ONNX phải có đúng đầu vào `features: float32[B,F]` và đầu ra `logits: float32[B,L]`, với trục batch động. Bundle bị từ chối ngay khi nạp nếu dtype hay kích thước sai.
Chữ ký MLflow và cấu hình Triton lấy cùng kích thước từ bundle. Banking77 dùng `F=8192`, `L=77`. Định dạng bundle và cách tính hash giữ nguyên.

## HTTP

`POST /v1/predict`, `GET /health/live`, `GET /health/ready`, `GET /metrics`. Cổng API 8088, instance tạm 8089, Triton HTTP 8001, gRPC 8002, metrics 8003 (Triton không cho chung cổng), bind `127.0.0.1`. Không dùng 8080 và 9000.
Lỗi có dạng `{"error": {"code": "...", "request_id": "..."}}`, không chứa input. Mã: 422 `invalid_request`, 429 `overloaded`, 503 `unavailable`, 504 `timeout`, 500 `internal`, 404 `not_found`, 405 `method_not_allowed`. Body quá 16 KiB hoặc sai content-type cũng là 422.
`/health/ready` khi 200 trả `model_version`, `backend`, `bundle_sha256`. Khi 503 chỉ trả thân lỗi chuẩn. `Backend.ready()` phải trả `False` nếu version đang nạp khác `model_version`.
Cấu hình qua `BANKSERVE_{BACKEND,RELEASES_DIR,TRITON_ADDRESS,TIMEOUT_S,MAX_INFLIGHT,ORT_THREADS,POOL_WORKERS}`. Server tạm: `python -m bankserve.api.server --port 8089 --release <v> --bundle-sha256 <sha>`.
Vector đặc trưng toàn 0 trả `human_review` và `predictions: []`, không gọi backend.
`needs_person` kiểm tra câu đã chuẩn hóa. Các mẫu phủ định rõ một sự việc, hai câu hỏi riêng hoặc hai yêu cầu nối với nhau chuyển sang `human_review` dù điểm cao. Từ `không` hoặc `chưa` ở cuối câu hỏi có–không tự nó không đổi tuyến. Khi có điểm, API và bộ probe vẫn giữ dự đoán để người xử lý tham khảo.
`top_k` nhận số nguyên từ 1 đến 5 và mặc định là 3. Khi có dự đoán, API trả `min(top_k, L)` nhãn.

`bankserve_guard_hits_total` đếm số yêu cầu xử lý thành công khớp quy tắc, kể cả khi điểm dưới ngưỡng hoặc véc-tơ đặc trưng toàn 0. `bankserve_top_score` ghi điểm softmax cao nhất sau mỗi lần suy luận hợp lệ, với 10 mốc từ 0,1 đến 1,0. Hai chỉ số này không gắn nhãn. Trên Linux, `/metrics` còn trả các chỉ số tiến trình `process_*`.
